from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    import torch
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc


@dataclass
class ParamAttentionConfig:
    alpha: float = 0.3
    sigma: float = 1.0


@dataclass
class StructuralAttentionConfig:
    alpha: float = 0.3
    temperature: float = 1.0


class ParamAttention:
    def __init__(self, config: ParamAttentionConfig) -> None:
        self.config = config

    def apply(self, embeddings: np.ndarray, params: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        emb_t = torch.tensor(embeddings, dtype=torch.float32)
        params_t = torch.tensor(params, dtype=torch.float32)
        out_t, w_t = self.apply_torch(emb_t, params_t)
        return out_t.detach().cpu().numpy(), w_t.detach().cpu().numpy()

    def apply_torch(self, embeddings: torch.Tensor, params: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if embeddings.numel() == 0:
            w = torch.zeros((0, 0), device=embeddings.device)
            return embeddings, w
        if float(self.config.alpha) == 0.0 or params.numel() == 0:
            w = torch.zeros((0, 0), device=embeddings.device)
            return embeddings, w
        diff = params.unsqueeze(1) - params.unsqueeze(0)
        d2 = torch.sum(diff * diff, dim=2)
        sigma = float(self.config.sigma)
        if sigma <= 0:
            sigma = 1.0
        w = torch.exp(-0.5 * d2 / (sigma * sigma))
        w = w / (w.sum(dim=1, keepdim=True) + 1e-12)
        emb_out = embeddings + float(self.config.alpha) * (w @ embeddings)
        return emb_out, w


class StructuralAttention:
    def __init__(self, config: StructuralAttentionConfig) -> None:
        self.config = config

    def apply(self, embeddings: np.ndarray, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        emb_t = torch.tensor(embeddings, dtype=torch.float32)
        feat_t = torch.tensor(features, dtype=torch.float32)
        out_t, w_t = self.apply_torch(emb_t, feat_t)
        return out_t.detach().cpu().numpy(), w_t.detach().cpu().numpy()

    def apply_torch(self, embeddings: torch.Tensor, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if embeddings.numel() == 0:
            w = torch.zeros((0, 0), device=embeddings.device)
            return embeddings, w
        if float(self.config.alpha) == 0.0 or features.numel() == 0:
            w = torch.zeros((0, 0), device=embeddings.device)
            return embeddings, w
        feats = features
        norms = torch.norm(feats, dim=1, keepdim=True) + 1e-12
        feats = feats / norms
        sim = feats @ feats.T
        temp = float(self.config.temperature)
        if temp <= 0:
            temp = 1.0
        sim = sim / temp
        sim = sim - torch.max(sim, dim=1, keepdim=True).values
        w = torch.softmax(sim, dim=1)
        emb_out = embeddings + float(self.config.alpha) * (w @ embeddings)
        return emb_out, w
