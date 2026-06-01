from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from graph_physics.graph.graph_data import GraphData


@dataclass
class GraphEncoderConfig:
    embed_dim: int = 32
    num_layers: int = 2
    feat_dim: int = 2
    unordered_attention: bool = True
    unordered_alpha: float = 1.0


def _neighbor_mean(states: np.ndarray, neighbors: List[List[int]]) -> np.ndarray:
    num_nodes, dim = states.shape
    out = np.zeros((num_nodes, dim), dtype=states.dtype)
    for i, nbrs in enumerate(neighbors):
        if not nbrs:
            continue
        out[i] = np.mean(states[nbrs], axis=0)
    return out


class GraphEncoder:
    def __init__(self, vocab_size: int, config: GraphEncoderConfig, seed: int = 0) -> None:
        self.config = config
        self.vocab_size = int(vocab_size)
        rng = np.random.default_rng(seed)
        self.embeddings = rng.normal(0.0, 0.1, (self.vocab_size, config.embed_dim))

        feat_dim = int(config.feat_dim)
        self.feat_proj = rng.normal(0.0, 0.1, (feat_dim, config.embed_dim)) if feat_dim > 0 else None

        self.weights_self: List[np.ndarray] = []
        self.weights_nei: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        self.attn_vectors: List[np.ndarray] = []
        for _ in range(config.num_layers):
            dim = config.embed_dim
            limit = np.sqrt(6 / (dim + dim))
            self.weights_self.append(rng.uniform(-limit, limit, (dim, dim)))
            self.weights_nei.append(rng.uniform(-limit, limit, (dim, dim)))
            self.biases.append(np.zeros(dim))
            self.attn_vectors.append(rng.normal(0.0, 0.1, dim))

    def forward(self, graph: GraphData, node_features: np.ndarray = None) -> Tuple[np.ndarray, Dict[str, object]]:
        node_idx = graph.node_idx
        if len(node_idx) == 0:
            return np.zeros(self.config.embed_dim, dtype=float), {"layers": [], "node_features": None}
        h = self.embeddings[node_idx]
        feat = node_features
        if self.config.feat_dim > 0:
            if feat is None:
                feat = np.zeros((len(node_idx), self.config.feat_dim), dtype=float)
            h = h + feat @ self.feat_proj
        layers: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for layer in range(self.config.num_layers):
            nei_agg = _aggregate_neighbors(
                h,
                graph.neighbors,
                getattr(graph, "op_mask", None),
                self.attn_vectors[layer],
                bool(self.config.unordered_attention),
                float(self.config.unordered_alpha),
            )
            pre = h @ self.weights_self[layer] + nei_agg @ self.weights_nei[layer] + self.biases[layer]
            layers.append((h, nei_agg, pre))
            h = np.maximum(0.0, pre)
        graph_emb = np.mean(h, axis=0)
        return graph_emb, {"layers": layers, "node_features": feat}

    def init_grads(self) -> Dict[str, object]:
        return {
            "embeddings": np.zeros_like(self.embeddings),
            "feat_proj": np.zeros_like(self.feat_proj) if self.feat_proj is not None else None,
            "weights_self": [np.zeros_like(w) for w in self.weights_self],
            "weights_nei": [np.zeros_like(w) for w in self.weights_nei],
            "biases": [np.zeros_like(b) for b in self.biases],
            "attn_vectors": [np.zeros_like(a) for a in self.attn_vectors],
        }

    def add_grads(self, accum: Dict[str, object], grads: Dict[str, object]) -> None:
        accum["embeddings"] += grads["embeddings"]
        if accum["feat_proj"] is not None and grads["feat_proj"] is not None:
            accum["feat_proj"] += grads["feat_proj"]
        for i, g in enumerate(grads["weights_self"]):
            accum["weights_self"][i] += g
        for i, g in enumerate(grads["weights_nei"]):
            accum["weights_nei"][i] += g
        for i, g in enumerate(grads["biases"]):
            accum["biases"][i] += g
        for i, g in enumerate(grads["attn_vectors"]):
            accum["attn_vectors"][i] += g

    def backward(self, graph: GraphData, cache: Dict[str, object], grad_graph: np.ndarray) -> Dict[str, object]:
        grads = self.init_grads()
        node_idx = graph.node_idx
        num_nodes = len(node_idx)
        if num_nodes == 0:
            return grads

        grad_nodes = np.tile(grad_graph, (num_nodes, 1)) / max(1, num_nodes)
        layers = cache.get("layers", [])
        for layer in reversed(range(self.config.num_layers)):
            h_prev, nei_agg, pre = layers[layer]
            grad_pre = grad_nodes * (pre > 0)
            grads["weights_self"][layer] += h_prev.T @ grad_pre
            grads["weights_nei"][layer] += nei_agg.T @ grad_pre
            grads["biases"][layer] += np.sum(grad_pre, axis=0)

            grad_h_prev = grad_pre @ self.weights_self[layer].T
            grad_nei = grad_pre @ self.weights_nei[layer].T
            grad_nodes = grad_h_prev
            op_mask = getattr(graph, "op_mask", None)
            for i, nbrs in enumerate(graph.neighbors):
                if not nbrs:
                    continue
                share = grad_nei[i] / len(nbrs)
                for j in nbrs:
                    grad_nodes[j] += share
                if op_mask is not None and op_mask[i] and self.config.unordered_attention:
                    g = grad_nei[i] * float(self.config.unordered_alpha)
                    h_nei = h_prev[nbrs]
                    scores = h_nei @ self.attn_vectors[layer]
                    scores = scores - np.max(scores)
                    w = np.exp(scores)
                    w = w / (np.sum(w) + 1e-12)
                    c = h_nei @ g
                    lval = float(np.sum(w * c))
                    for idx, j in enumerate(nbrs):
                        grad_nodes[j] += w[idx] * g + w[idx] * (c[idx] - lval) * self.attn_vectors[layer]
                    grads["attn_vectors"][layer] += np.sum((w * (c - lval))[:, None] * h_nei, axis=0)

        for idx, token in enumerate(node_idx):
            grads["embeddings"][int(token)] += grad_nodes[idx]

        if self.feat_proj is not None:
            node_features = cache.get("node_features")
            if node_features is None:
                node_features = np.zeros((num_nodes, self.config.feat_dim), dtype=float)
            grads["feat_proj"] += node_features.T @ grad_nodes

        return grads

    def apply_gradients(
        self,
        grads: Dict[str, object],
        lr: float,
        weight_decay: float,
        grad_clip: float,
    ) -> None:
        total = float(np.sum(grads["embeddings"] ** 2))
        if grads["feat_proj"] is not None:
            total += float(np.sum(grads["feat_proj"] ** 2))
        for g in grads["weights_self"]:
            total += float(np.sum(g * g))
        for g in grads["weights_nei"]:
            total += float(np.sum(g * g))
        for g in grads["biases"]:
            total += float(np.sum(g * g))
        for g in grads["attn_vectors"]:
            total += float(np.sum(g * g))
        total_norm = float(np.sqrt(total))
        if grad_clip > 0 and total_norm > grad_clip:
            scale = grad_clip / (total_norm + 1e-12)
            grads["embeddings"] *= scale
            if grads["feat_proj"] is not None:
                grads["feat_proj"] *= scale
            for i in range(len(grads["weights_self"])):
                grads["weights_self"][i] *= scale
                grads["weights_nei"][i] *= scale
                grads["biases"][i] *= scale
                grads["attn_vectors"][i] *= scale

        self.embeddings -= lr * (grads["embeddings"] + weight_decay * self.embeddings)
        if self.feat_proj is not None and grads["feat_proj"] is not None:
            self.feat_proj -= lr * (grads["feat_proj"] + weight_decay * self.feat_proj)
        for i in range(len(self.weights_self)):
            self.weights_self[i] -= lr * (grads["weights_self"][i] + weight_decay * self.weights_self[i])
            self.weights_nei[i] -= lr * (grads["weights_nei"][i] + weight_decay * self.weights_nei[i])
            self.biases[i] -= lr * grads["biases"][i]
            self.attn_vectors[i] -= lr * (grads["attn_vectors"][i] + weight_decay * self.attn_vectors[i])

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": {
                "embed_dim": self.config.embed_dim,
                "num_layers": self.config.num_layers,
                "feat_dim": self.config.feat_dim,
                "unordered_attention": self.config.unordered_attention,
                "unordered_alpha": self.config.unordered_alpha,
            },
            "embeddings": self.embeddings.tolist(),
            "feat_proj": self.feat_proj.tolist() if self.feat_proj is not None else None,
            "weights_self": [w.tolist() for w in self.weights_self],
            "weights_nei": [w.tolist() for w in self.weights_nei],
            "biases": [b.tolist() for b in self.biases],
            "attn_vectors": [a.tolist() for a in self.attn_vectors],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "GraphEncoder":
        cfg = GraphEncoderConfig(**data.get("config", {}))
        embeddings = np.array(data.get("embeddings", []), dtype=float)
        model = cls(vocab_size=embeddings.shape[0], config=cfg)
        model.embeddings = embeddings
        feat_proj = data.get("feat_proj")
        model.feat_proj = np.array(feat_proj, dtype=float) if feat_proj is not None else None
        model.weights_self = [np.array(w, dtype=float) for w in data.get("weights_self", [])]
        model.weights_nei = [np.array(w, dtype=float) for w in data.get("weights_nei", [])]
        model.biases = [np.array(b, dtype=float) for b in data.get("biases", [])]
        attn_vecs = data.get("attn_vectors")
        if attn_vecs is not None:
            model.attn_vectors = [np.array(a, dtype=float) for a in attn_vecs]
        return model


def _aggregate_neighbors(
    states: np.ndarray,
    neighbors: List[List[int]],
    op_mask: np.ndarray,
    attn_vec: np.ndarray,
    use_attention: bool,
    attn_alpha: float,
) -> np.ndarray:
    num_nodes, dim = states.shape
    out = np.zeros((num_nodes, dim), dtype=states.dtype)
    if op_mask is None:
        op_mask = np.zeros(num_nodes, dtype=bool)
    for i, nbrs in enumerate(neighbors):
        if not nbrs:
            continue
        h_nei = states[nbrs]
        mean = np.mean(h_nei, axis=0)
        if use_attention and op_mask[i]:
            scores = h_nei @ attn_vec
            scores = scores - np.max(scores)
            w = np.exp(scores)
            w = w / (np.sum(w) + 1e-12)
            attn = np.sum(w[:, None] * h_nei, axis=0)
            out[i] = mean + attn_alpha * attn
        else:
            out[i] = mean
    return out
