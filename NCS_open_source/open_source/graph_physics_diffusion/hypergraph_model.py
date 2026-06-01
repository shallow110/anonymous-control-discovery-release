from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from graph_physics.gnn.encoder import GraphEncoder, GraphEncoderConfig
from graph_physics.graph.graph_data import GraphData


@dataclass
class HypergraphDenoiserConfig:
    embed_dim: int = 256
    gnn_layers: int = 6
    cond_dim: int = 3
    time_dim: int = 64
    hidden_dim: int = 256
    seed: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "HypergraphDenoiserConfig":
        return cls(
            embed_dim=int(data.get("embed_dim", 256)),
            gnn_layers=int(data.get("gnn_layers", 6)),
            cond_dim=int(data.get("cond_dim", 3)),
            time_dim=int(data.get("time_dim", 64)),
            hidden_dim=int(data.get("hidden_dim", 256)),
            seed=int(data.get("seed", 0)),
        )


def _time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    t = t.view(-1)
    half = dim // 2
    freqs = torch.exp(-np.log(10000.0) * torch.arange(half, device=t.device) / max(1, half))
    angles = t.unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((emb.size(0), 1), device=t.device)], dim=1)
    return emb


def _state_dict_to_lists(module: nn.Module) -> Dict[str, object]:
    return {k: v.detach().cpu().tolist() for k, v in module.state_dict().items()}


def _load_list_state(module: nn.Module, payload: Dict[str, object]) -> None:
    state_dict = module.state_dict()
    loaded = {}
    for name, tensor in state_dict.items():
        raw = payload.get(name)
        if raw is None:
            loaded[name] = tensor
            continue
        loaded[name] = torch.tensor(raw, dtype=tensor.dtype)
    module.load_state_dict(loaded, strict=False)


class HypergraphDenoiserTorch(nn.Module):
    def __init__(self, vocab_size: int, config: HypergraphDenoiserConfig) -> None:
        super().__init__()
        torch.manual_seed(int(config.seed))
        self.config = config
        self.vocab_size = int(vocab_size)

        gcfg = GraphEncoderConfig(
            embed_dim=int(config.embed_dim),
            num_layers=int(config.gnn_layers),
            feat_dim=0,
            unordered_attention=True,
            unordered_alpha=1.0,
            use_residual=True,
            use_layernorm=True,
            use_nt_injection=True,
        )
        self.gnn = GraphEncoder(vocab_size=self.vocab_size, config=gcfg, seed=int(config.seed))
        self.cond_mlp = nn.Sequential(
            nn.Linear(int(config.cond_dim), int(config.embed_dim)),
            nn.ReLU(),
            nn.Linear(int(config.embed_dim), int(config.embed_dim)),
        )
        self.param_mlp = nn.Linear(2, int(config.embed_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(int(config.time_dim), int(config.embed_dim)),
            nn.ReLU(),
            nn.Linear(int(config.embed_dim), int(config.embed_dim)),
        )
        self.action_head = nn.Sequential(
            nn.Linear(int(config.embed_dim), int(config.hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(config.hidden_dim), self.vocab_size),
        )
        self.eps_mlp = nn.Sequential(
            nn.Linear(int(config.embed_dim) * 3, int(config.hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(config.hidden_dim), int(config.hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(config.hidden_dim), 2),
        )

    def forward(
        self,
        graph: GraphData,
        cond: torch.Tensor,
        zt: torch.Tensor,
        t_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = cond.device
        node_states = self.gnn.forward_nodes(graph, phys_params=zt)
        if node_states.numel() == 0:
            logits = torch.zeros((0, self.vocab_size), device=device)
            eps = torch.zeros((2,), device=device)
            return logits, eps

        cond_emb = self.cond_mlp(cond.view(1, -1))
        param_emb = self.param_mlp(zt.view(1, -1))
        time_emb = self.time_mlp(_time_embedding(t_norm, int(self.config.time_dim)))

        node_ctx = node_states + cond_emb + param_emb + time_emb
        logits = self.action_head(node_ctx)

        pooled = node_ctx.mean(dim=0, keepdim=True)
        eps_in = torch.cat([pooled, cond_emb, time_emb], dim=1)
        eps = self.eps_mlp(eps_in).view(-1)
        return logits, eps

    def to_payload(self) -> Dict[str, object]:
        return {
            "config": self.config.__dict__,
            "gnn": self.gnn.to_dict(),
            "cond_mlp": _state_dict_to_lists(self.cond_mlp),
            "param_mlp": _state_dict_to_lists(self.param_mlp),
            "time_mlp": _state_dict_to_lists(self.time_mlp),
            "action_head": _state_dict_to_lists(self.action_head),
            "eps_mlp": _state_dict_to_lists(self.eps_mlp),
        }

    @classmethod
    def from_payload(cls, payload: Dict[str, object], vocab_size: int) -> "HypergraphDenoiserTorch":
        config = HypergraphDenoiserConfig.from_dict(payload.get("config", {}))
        model = cls(vocab_size=vocab_size, config=config)
        gnn_data = payload.get("gnn", {})
        model.gnn = GraphEncoder.from_dict(gnn_data)
        _load_list_state(model.cond_mlp, payload.get("cond_mlp", {}))
        _load_list_state(model.param_mlp, payload.get("param_mlp", {}))
        _load_list_state(model.time_mlp, payload.get("time_mlp", {}))
        _load_list_state(model.action_head, payload.get("action_head", {}))
        _load_list_state(model.eps_mlp, payload.get("eps_mlp", {}))
        return model
