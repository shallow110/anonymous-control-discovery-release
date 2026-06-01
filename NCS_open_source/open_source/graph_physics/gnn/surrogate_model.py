from dataclasses import dataclass
from typing import Dict, List

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from common.models.scaler import StandardScaler
from graph_physics.gnn.encoder import GraphEncoder


@dataclass
class SurrogateHeadConfig:
    cond_dim: int = 3
    cond_embed_dim: int = 128
    head_hidden: int = 256
    out_dim: int = 1


class ConditionEmbed(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        return self.fc2(h)


class HeadMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class SurrogatePredictor(nn.Module):
    def __init__(self, gnn: GraphEncoder, config: SurrogateHeadConfig) -> None:
        super().__init__()
        self.gnn = gnn
        self.config = config
        self.cond_embed = ConditionEmbed(config.cond_dim, config.cond_embed_dim)
        self.head = HeadMLP(config.cond_embed_dim + gnn.config.embed_dim, config.head_hidden, config.out_dim)

    def forward(self, graph_emb: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cond_emb = self.cond_embed(cond)
        x = torch.cat([graph_emb, cond_emb], dim=1)
        return self.head(x)


class SurrogateModel:
    def __init__(
        self,
        gnn: GraphEncoder,
        head: SurrogatePredictor,
        cond_scaler: StandardScaler,
        param_scaler: StandardScaler,
        target_scaler: StandardScaler,
        target_log: bool,
        target_names: List[str],
        vocab: List[str],
        attention_mode: str = "param",
        attention_alpha: float = 0.0,
        attention_sigma: float = 1.0,
        struct_dim: int = 0,
        struct_path_depth: int = 0,
        struct_subtree_depth: int = 0,
    ) -> None:
        self.gnn = gnn
        self.head = head
        self.cond_scaler = cond_scaler
        self.param_scaler = param_scaler
        self.target_scaler = target_scaler
        self.target_log = bool(target_log)
        self.target_names = target_names
        self.vocab = vocab
        self.graph_type = "pb"
        self.attention_mode = attention_mode
        self.attention_alpha = float(attention_alpha)
        self.attention_sigma = float(attention_sigma)
        self.struct_dim = int(struct_dim)
        self.struct_path_depth = int(struct_path_depth)
        self.struct_subtree_depth = int(struct_subtree_depth)

    def predict(self, cond_features: np.ndarray, graph_embeddings: np.ndarray) -> np.ndarray:
        cond_scaled = self.cond_scaler.transform(cond_features)
        cond_t = torch.tensor(cond_scaled, dtype=torch.float32)
        emb_t = torch.tensor(graph_embeddings, dtype=torch.float32)
        self.head.eval()
        with torch.no_grad():
            pred_scaled = self.head(emb_t, cond_t).detach().cpu().numpy()
        pred = self.target_scaler.inverse_transform(pred_scaled)
        if self.target_log:
            pred = np.expm1(pred)
        return pred

    def to_dict(self) -> Dict[str, object]:
        return {
            "arch": "surrogate",
            "graph_type": self.graph_type,
            "gnn": self.gnn.to_dict(),
            "head": {
                "config": {
                    "cond_dim": self.head.config.cond_dim,
                    "cond_embed_dim": self.head.config.cond_embed_dim,
                    "head_hidden": self.head.config.head_hidden,
                    "out_dim": self.head.config.out_dim,
                },
                "cond_embed": {
                    "fc1_w": self.head.cond_embed.fc1.weight.detach().cpu().tolist(),
                    "fc1_b": self.head.cond_embed.fc1.bias.detach().cpu().tolist(),
                    "fc2_w": self.head.cond_embed.fc2.weight.detach().cpu().tolist(),
                    "fc2_b": self.head.cond_embed.fc2.bias.detach().cpu().tolist(),
                },
                "head": {
                    "fc1_w": self.head.head.fc1.weight.detach().cpu().tolist(),
                    "fc1_b": self.head.head.fc1.bias.detach().cpu().tolist(),
                    "fc2_w": self.head.head.fc2.weight.detach().cpu().tolist(),
                    "fc2_b": self.head.head.fc2.bias.detach().cpu().tolist(),
                },
            },
            "cond_scaler": self.cond_scaler.to_dict(),
            "param_scaler": self.param_scaler.to_dict(),
            "target_scaler": self.target_scaler.to_dict(),
            "target_log": self.target_log,
            "target_names": self.target_names,
            "vocab": self.vocab,
            "attention_mode": self.attention_mode,
            "attention": {
                "alpha": self.attention_alpha,
                "sigma": self.attention_sigma,
            },
            "struct_dim": self.struct_dim,
            "struct_path_depth": self.struct_path_depth,
            "struct_subtree_depth": self.struct_subtree_depth,
        }

    def save(self, path: str) -> None:
        import json

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str) -> "SurrogateModel":
        import json

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "SurrogateModel":
        gnn = GraphEncoder.from_dict(data.get("gnn", {}))
        head_data = data.get("head", {})
        cfg = head_data.get("config", {})
        head_cfg = SurrogateHeadConfig(
            cond_dim=int(cfg.get("cond_dim", 3)),
            cond_embed_dim=int(cfg.get("cond_embed_dim", 128)),
            head_hidden=int(cfg.get("head_hidden", 256)),
            out_dim=int(cfg.get("out_dim", 1)),
        )
        head = SurrogatePredictor(gnn, head_cfg)
        ce = head_data.get("cond_embed", {})
        hd = head_data.get("head", {})
        head.cond_embed.fc1.weight.data = torch.tensor(ce.get("fc1_w", []), dtype=torch.float32)
        head.cond_embed.fc1.bias.data = torch.tensor(ce.get("fc1_b", []), dtype=torch.float32)
        head.cond_embed.fc2.weight.data = torch.tensor(ce.get("fc2_w", []), dtype=torch.float32)
        head.cond_embed.fc2.bias.data = torch.tensor(ce.get("fc2_b", []), dtype=torch.float32)
        head.head.fc1.weight.data = torch.tensor(hd.get("fc1_w", []), dtype=torch.float32)
        head.head.fc1.bias.data = torch.tensor(hd.get("fc1_b", []), dtype=torch.float32)
        head.head.fc2.weight.data = torch.tensor(hd.get("fc2_w", []), dtype=torch.float32)
        head.head.fc2.bias.data = torch.tensor(hd.get("fc2_b", []), dtype=torch.float32)

        cond_scaler = StandardScaler.from_dict(data.get("cond_scaler", {"mean": [], "std": []}))
        param_scaler = StandardScaler.from_dict(data.get("param_scaler", {"mean": [], "std": []}))
        target_scaler = StandardScaler.from_dict(data.get("target_scaler", {"mean": [], "std": []}))
        target_log = bool(data.get("target_log", False))
        target_names = list(data.get("target_names", []))
        vocab = list(data.get("vocab", []))
        attention_mode = str(data.get("attention_mode", "param"))
        att = data.get("attention", {})
        attention_alpha = float(att.get("alpha", 0.0))
        attention_sigma = float(att.get("sigma", 1.0))
        struct_dim = int(data.get("struct_dim", 0) or 0)
        struct_path_depth = int(data.get("struct_path_depth", 0) or 0)
        struct_subtree_depth = int(data.get("struct_subtree_depth", 0) or 0)
        return cls(
            gnn=gnn,
            head=head,
            cond_scaler=cond_scaler,
            param_scaler=param_scaler,
            target_scaler=target_scaler,
            target_log=target_log,
            target_names=target_names,
            vocab=vocab,
            attention_mode=attention_mode,
            attention_alpha=attention_alpha,
            attention_sigma=attention_sigma,
            struct_dim=struct_dim,
            struct_path_depth=struct_path_depth,
            struct_subtree_depth=struct_subtree_depth,
        )
