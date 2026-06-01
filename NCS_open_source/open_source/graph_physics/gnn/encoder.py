from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from graph_physics.graph.graph_data import GraphData


@dataclass
class GraphEncoderConfig:
    embed_dim: int = 32
    num_layers: int = 2
    feat_dim: int = 2
    unordered_attention: bool = True
    unordered_alpha: float = 1.0
    use_residual: bool = True
    use_layernorm: bool = True
    use_nt_injection: bool = True


class GraphEncoder(nn.Module):
    def __init__(self, vocab_size: int, config: GraphEncoderConfig, seed: int = 0) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = int(vocab_size)
        torch.manual_seed(int(seed))

        self.embeddings = nn.Embedding(self.vocab_size, config.embed_dim)
        nn.init.normal_(self.embeddings.weight, mean=0.0, std=0.1)

        feat_dim = int(config.feat_dim)
        if feat_dim > 0:
            self.feat_proj = nn.Parameter(torch.randn(feat_dim, config.embed_dim) * 0.1)
        else:
            self.feat_proj = None

        self.weights_self = nn.ParameterList()
        self.weights_nei = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.attn_vectors = nn.ParameterList()
        self.layer_norms = nn.ModuleList()
        for _ in range(config.num_layers):
            dim = config.embed_dim
            limit = (6.0 / (dim + dim)) ** 0.5
            w_self = nn.Parameter(torch.empty(dim, dim))
            w_nei = nn.Parameter(torch.empty(dim, dim))
            b = nn.Parameter(torch.zeros(dim))
            nn.init.uniform_(w_self, -limit, limit)
            nn.init.uniform_(w_nei, -limit, limit)
            self.weights_self.append(w_self)
            self.weights_nei.append(w_nei)
            self.biases.append(b)
            self.attn_vectors.append(nn.Parameter(torch.randn(dim) * 0.1))
            if config.use_layernorm:
                self.layer_norms.append(nn.LayerNorm(dim))

        if config.use_nt_injection:
            self.wn = nn.Parameter(torch.randn(config.embed_dim) * 0.1)
            self.wt = nn.Parameter(torch.randn(config.embed_dim) * 0.1)
        else:
            self.wn = None
            self.wt = None

    def forward(
        self,
        graph: GraphData,
        node_features: torch.Tensor = None,
        phys_params: torch.Tensor = None,
    ) -> torch.Tensor:
        h = self.forward_nodes(graph, node_features=node_features, phys_params=phys_params)
        if h.numel() == 0:
            return torch.zeros(self.config.embed_dim, device=self.embeddings.weight.device)
        return h.mean(dim=0)

    def forward_nodes(
        self,
        graph: GraphData,
        node_features: torch.Tensor = None,
        phys_params: torch.Tensor = None,
    ) -> torch.Tensor:
        node_idx = graph.node_idx
        device = self.embeddings.weight.device
        if len(node_idx) == 0:
            return torch.zeros((0, self.config.embed_dim), device=device)
        idx = torch.as_tensor(node_idx, device=device, dtype=torch.long)
        h = self.embeddings(idx)
        if self.config.feat_dim > 0:
            if node_features is None:
                node_features = torch.zeros((len(node_idx), self.config.feat_dim), device=device)
            h = h + node_features @ self.feat_proj

        if self.config.use_nt_injection and phys_params is not None:
            phys = graph.phys_nodes or {}
            if "N" in phys:
                h[int(phys["N"])] = h[int(phys["N"])] + phys_params[0] * self.wn
            if "T" in phys:
                h[int(phys["T"])] = h[int(phys["T"])] + phys_params[1] * self.wt

        op_mask = getattr(graph, "op_mask", None)
        if op_mask is None:
            op_mask = torch.zeros(len(node_idx), dtype=torch.bool, device=device)
        else:
            op_mask = torch.as_tensor(op_mask, dtype=torch.bool, device=device)

        for layer in range(self.config.num_layers):
            h_prev = h
            nei_agg = torch.zeros_like(h)
            for i, nbrs in enumerate(graph.neighbors):
                if not nbrs:
                    continue
                nidx = torch.as_tensor(nbrs, device=device, dtype=torch.long)
                h_nei = h.index_select(0, nidx)
                mean = h_nei.mean(dim=0)
                if self.config.unordered_attention and bool(op_mask[i]):
                    scores = (h_nei @ self.attn_vectors[layer]).view(-1)
                    scores = scores - torch.max(scores)
                    w = torch.softmax(scores, dim=0)
                    attn = (w.unsqueeze(1) * h_nei).sum(dim=0)
                    nei_agg[i] = mean + float(self.config.unordered_alpha) * attn
                else:
                    nei_agg[i] = mean

            pre = h @ self.weights_self[layer] + nei_agg @ self.weights_nei[layer] + self.biases[layer]
            h = F.relu(pre)
            if self.config.use_residual:
                h = h + h_prev
            if self.config.use_layernorm:
                h = self.layer_norms[layer](h)
        return h

    def forward_numpy(
        self,
        graph: GraphData,
        node_features: np.ndarray = None,
        phys_params: np.ndarray = None,
    ) -> np.ndarray:
        device = self.embeddings.weight.device
        if node_features is not None:
            feat_t = torch.tensor(node_features, dtype=torch.float32, device=device)
        else:
            feat_t = None
        if phys_params is not None:
            phys_t = torch.tensor(phys_params, dtype=torch.float32, device=device)
        else:
            phys_t = None
        with torch.no_grad():
            emb = self.forward(graph, node_features=feat_t, phys_params=phys_t)
        return emb.detach().cpu().numpy()

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": {
                "embed_dim": self.config.embed_dim,
                "num_layers": self.config.num_layers,
                "feat_dim": self.config.feat_dim,
                "unordered_attention": self.config.unordered_attention,
                "unordered_alpha": self.config.unordered_alpha,
                "use_residual": self.config.use_residual,
                "use_layernorm": self.config.use_layernorm,
                "use_nt_injection": self.config.use_nt_injection,
            },
            "embeddings": self.embeddings.weight.detach().cpu().tolist(),
            "feat_proj": None if self.feat_proj is None else self.feat_proj.detach().cpu().tolist(),
            "weights_self": [w.detach().cpu().tolist() for w in self.weights_self],
            "weights_nei": [w.detach().cpu().tolist() for w in self.weights_nei],
            "biases": [b.detach().cpu().tolist() for b in self.biases],
            "attn_vectors": [a.detach().cpu().tolist() for a in self.attn_vectors],
            "wn": [] if self.wn is None else self.wn.detach().cpu().tolist(),
            "wt": [] if self.wt is None else self.wt.detach().cpu().tolist(),
            "layer_norms": [
                {"weight": ln.weight.detach().cpu().tolist(), "bias": ln.bias.detach().cpu().tolist()}
                for ln in self.layer_norms
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "GraphEncoder":
        cfg = data.get("config", {})
        config = GraphEncoderConfig(
            embed_dim=int(cfg.get("embed_dim", 32)),
            num_layers=int(cfg.get("num_layers", 2)),
            feat_dim=int(cfg.get("feat_dim", 2)),
            unordered_attention=bool(cfg.get("unordered_attention", True)),
            unordered_alpha=float(cfg.get("unordered_alpha", 1.0)),
            use_residual=bool(cfg.get("use_residual", False)),
            use_layernorm=bool(cfg.get("use_layernorm", False)),
            use_nt_injection=bool(cfg.get("use_nt_injection", False)),
        )
        embeddings = data.get("embeddings", [])
        vocab_size = len(embeddings)
        model = cls(vocab_size=vocab_size, config=config)
        if embeddings:
            model.embeddings.weight.data = torch.tensor(embeddings, dtype=torch.float32)
        feat_proj = data.get("feat_proj")
        if feat_proj is not None and model.feat_proj is not None:
            model.feat_proj.data = torch.tensor(feat_proj, dtype=torch.float32)
        weights_self = data.get("weights_self", [])
        weights_nei = data.get("weights_nei", [])
        biases = data.get("biases", [])
        attn_vecs = data.get("attn_vectors", [])
        layer_norms = data.get("layer_norms", [])
        for i in range(min(len(weights_self), len(model.weights_self))):
            model.weights_self[i].data = torch.tensor(weights_self[i], dtype=torch.float32)
        for i in range(min(len(weights_nei), len(model.weights_nei))):
            model.weights_nei[i].data = torch.tensor(weights_nei[i], dtype=torch.float32)
        for i in range(min(len(biases), len(model.biases))):
            model.biases[i].data = torch.tensor(biases[i], dtype=torch.float32)
        for i in range(min(len(attn_vecs), len(model.attn_vectors))):
            model.attn_vectors[i].data = torch.tensor(attn_vecs[i], dtype=torch.float32)
        wn = data.get("wn", [])
        wt = data.get("wt", [])
        if model.wn is not None and wn:
            model.wn.data = torch.tensor(wn, dtype=torch.float32)
        if model.wt is not None and wt:
            model.wt.data = torch.tensor(wt, dtype=torch.float32)
        for i in range(min(len(layer_norms), len(model.layer_norms))):
            ln = layer_norms[i]
            model.layer_norms[i].weight.data = torch.tensor(ln.get("weight", []), dtype=torch.float32)
            model.layer_norms[i].bias.data = torch.tensor(ln.get("bias", []), dtype=torch.float32)
        return model
