from dataclasses import dataclass
from typing import Dict, Optional, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from open_source.graph_physics.graph.graph_data import GraphData


@dataclass
class SoftGraphPredictorConfig:
    vocab_size: int
    embed_dim: int = 96
    gnn_layers: int = 3
    cond_dim: int = 3
    hidden_dim: int = 192
    use_layernorm: bool = True
    attention_mode: str = "dual"
    attention_alpha: float = 0.3
    attention_sigma: float = 1.0
    struct_dim: int = 512
    struct_path_depth: int = 4
    struct_subtree_depth: int = 0
    output_dim: int = 2
    cond_layers: int = 2
    head_layers: int = 1
    dropout: float = 0.0


class SoftGraphPredictor(nn.Module):
    def __init__(self, config: SoftGraphPredictorConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Parameter(torch.randn(config.vocab_size, config.embed_dim) * 0.1)
        self.self_layers = nn.ParameterList()
        self.nei_layers = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.norms = nn.ModuleList()
        for _ in range(int(config.gnn_layers)):
            self.self_layers.append(nn.Parameter(torch.randn(config.embed_dim, config.embed_dim) * 0.08))
            self.nei_layers.append(nn.Parameter(torch.randn(config.embed_dim, config.embed_dim) * 0.08))
            self.biases.append(nn.Parameter(torch.zeros(config.embed_dim)))
            if bool(config.use_layernorm):
                self.norms.append(nn.LayerNorm(config.embed_dim))
        self.wn = nn.Parameter(torch.randn(config.embed_dim) * 0.05)
        self.wt = nn.Parameter(torch.randn(config.embed_dim) * 0.05)
        self.cond_mlp = self._make_mlp(
            int(config.cond_dim),
            int(config.hidden_dim),
            int(config.hidden_dim),
            max(1, int(getattr(config, "cond_layers", 2))),
            float(getattr(config, "dropout", 0.0)),
        )
        self.head = self._make_mlp(
            int(config.hidden_dim) + int(config.embed_dim),
            int(config.hidden_dim),
            int(config.output_dim),
            max(0, int(getattr(config, "head_layers", 1))),
            float(getattr(config, "dropout", 0.0)),
        )

    @staticmethod
    def _make_mlp(
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        hidden_layers: int,
        dropout: float,
    ) -> nn.Sequential:
        layers = []
        last_dim = int(in_dim)
        for _ in range(max(0, int(hidden_layers))):
            layers.append(nn.Linear(last_dim, int(hidden_dim)))
            layers.append(nn.ReLU())
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            last_dim = int(hidden_dim)
        layers.append(nn.Linear(last_dim, int(out_dim)))
        return nn.Sequential(*layers)

    def apply_kernel_attention(
        self,
        embeddings: torch.Tensor,
        params_scaled: Optional[torch.Tensor] = None,
        struct_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if embeddings.numel() == 0:
            return embeddings
        mode = str(getattr(self.config, "attention_mode", "none") or "none").lower()
        alpha = float(getattr(self.config, "attention_alpha", 0.0))
        if mode not in {"struct", "param", "dual"} or alpha == 0.0:
            return embeddings

        out = embeddings
        sigma = float(getattr(self.config, "attention_sigma", 1.0))
        if sigma <= 0.0:
            sigma = 1.0

        if mode in {"struct", "dual"} and struct_features is not None and struct_features.numel() > 0:
            feats = struct_features.to(device=embeddings.device, dtype=embeddings.dtype)
            feats = feats / (torch.norm(feats, dim=1, keepdim=True) + 1.0e-12)
            sim = feats @ feats.T
            sim = sim / sigma
            sim = sim - torch.max(sim, dim=1, keepdim=True).values
            w_struct = torch.softmax(sim, dim=1)
            out = out + alpha * (w_struct @ out)

        if mode in {"param", "dual"} and params_scaled is not None and params_scaled.numel() > 0:
            params = params_scaled.to(device=embeddings.device, dtype=embeddings.dtype)
            if params.dim() == 1:
                params = params.view(1, -1)
            diff = params.unsqueeze(1) - params.unsqueeze(0)
            d2 = torch.sum(diff * diff, dim=2)
            w_param = torch.exp(-0.5 * d2 / (sigma * sigma))
            w_param = w_param / (w_param.sum(dim=1, keepdim=True) + 1.0e-12)
            out = out + alpha * (w_param @ out)

        return out

    def predict_from_embeddings(self, graph_emb: torch.Tensor, cond_scaled: torch.Tensor) -> torch.Tensor:
        if graph_emb.dim() == 1:
            graph_emb = graph_emb.view(1, -1)
        if cond_scaled.dim() == 1:
            cond_scaled = cond_scaled.view(1, -1)
        cond_emb = self.cond_mlp(cond_scaled)
        return self.head(torch.cat([graph_emb, cond_emb], dim=1))

    def forward_batch(
        self,
        graphs: Sequence[GraphData],
        node_probs_list: Sequence[torch.Tensor],
        cond_scaled: torch.Tensor,
        params_scaled: torch.Tensor,
        struct_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        graph_emb = torch.stack(
            [
                self.encode_graph(graph, node_probs=node_probs, params_scaled=params)
                for graph, node_probs, params in zip(graphs, node_probs_list, params_scaled)
            ],
            dim=0,
        )
        graph_emb = self.apply_kernel_attention(
            graph_emb,
            params_scaled=params_scaled,
            struct_features=struct_features,
        )
        return self.predict_from_embeddings(graph_emb, cond_scaled)

    def encode_graph(
        self,
        graph: GraphData,
        node_probs: torch.Tensor,
        params_scaled: torch.Tensor,
    ) -> torch.Tensor:
        h = node_probs @ self.token_emb
        phys_nodes = graph.phys_nodes or {}
        if "N" in phys_nodes:
            h[int(phys_nodes["N"])] = h[int(phys_nodes["N"])] + params_scaled[0] * self.wn
        if "T" in phys_nodes:
            h[int(phys_nodes["T"])] = h[int(phys_nodes["T"])] + params_scaled[1] * self.wt
        for layer in range(int(self.config.gnn_layers)):
            prev = h
            nei = torch.zeros_like(h)
            neighbor_tensors = getattr(graph, "neighbor_index_tensors", None)
            for node_id, nbrs in enumerate(graph.neighbors):
                if not nbrs:
                    continue
                if neighbor_tensors is None:
                    nbr_idx = torch.tensor(nbrs, dtype=torch.long, device=h.device)
                else:
                    nbr_idx = neighbor_tensors[node_id]
                nei[node_id] = h.index_select(0, nbr_idx).mean(dim=0)
            h = F.relu(h @ self.self_layers[layer] + nei @ self.nei_layers[layer] + self.biases[layer])
            h = h + prev
            if bool(self.config.use_layernorm):
                h = self.norms[layer](h)
        return h.mean(dim=0)

    def forward(
        self,
        graph: GraphData,
        node_probs: torch.Tensor,
        cond_scaled: torch.Tensor,
        params_scaled: torch.Tensor,
        struct_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        graph_emb = self.encode_graph(graph, node_probs=node_probs, params_scaled=params_scaled)
        params_batch = params_scaled.view(1, -1)
        graph_emb = self.apply_kernel_attention(
            graph_emb.view(1, -1),
            params_scaled=params_batch,
            struct_features=struct_features,
        )
        return self.predict_from_embeddings(graph_emb, cond_scaled).view(-1)


def node_probs_from_labels(labels: Sequence[str], vocab_index: Dict[str, int], device: torch.device) -> torch.Tensor:
    probs = torch.zeros((len(labels), len(vocab_index)), dtype=torch.float32, device=device)
    unk_idx = int(vocab_index.get("UNK", 0))
    for idx, label in enumerate(labels):
        probs[idx, int(vocab_index.get(str(label), unk_idx))] = 1.0
    return probs
