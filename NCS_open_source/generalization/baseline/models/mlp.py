import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def identity(x: np.ndarray) -> np.ndarray:
    return x


ACTS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {"relu": relu, "tanh": tanh, "linear": identity}


@dataclass
class MLPConfig:
    hidden_sizes: Tuple[int, ...] = (128, 128)
    activation: str = "relu"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 60
    batch_size: int = 512
    seed: int = 0
    output_activation: str = "linear"
    grad_clip: float = 5.0


class MLPRegressor:
    def __init__(self, input_dim: int, output_dim: int, config: MLPConfig):
        self.cfg = config
        self.act = ACTS.get(config.activation, relu)
        self.out_act = ACTS.get(config.output_activation, identity)
        rng = np.random.default_rng(config.seed)

        layer_sizes = [input_dim] + list(config.hidden_sizes) + [output_dim]
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            limit = np.sqrt(6 / (fan_in + fan_out))
            self.weights.append(rng.uniform(-limit, limit, (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))

    def _forward(self, x: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        pre_acts: List[np.ndarray] = []
        acts: List[np.ndarray] = [x]
        for i in range(len(self.weights)):
            pre = acts[-1] @ self.weights[i] + self.biases[i]
            pre_acts.append(pre)
            if i == len(self.weights) - 1:
                acts.append(self.out_act(pre))
            else:
                acts.append(self.act(pre))
        return pre_acts, acts

    def predict(self, x: np.ndarray) -> np.ndarray:
        _, acts = self._forward(x)
        return acts[-1]

    def fit(self, x: np.ndarray, y: np.ndarray, val_split: float = 0.2) -> None:
        n = x.shape[0]
        idx = np.arange(n)
        rng = np.random.default_rng(self.cfg.seed)
        rng.shuffle(idx)
        split = int(n * (1 - val_split))
        train_idx, val_idx = idx[:split], idx[split:]
        xt, yt = x[train_idx], y[train_idx]
        xv, yv = x[val_idx], y[val_idx]

        lr = self.cfg.learning_rate
        wd = self.cfg.weight_decay
        bs = max(1, self.cfg.batch_size)

        def mse(pred: np.ndarray, target: np.ndarray) -> float:
            return float(np.mean((pred - target) ** 2))

        best_val = np.inf
        patience = 200
        wait = 0
        best_state = None

        for epoch in range(self.cfg.epochs):
            perm = rng.permutation(len(xt))
            loss_sum = 0.0
            loss_count = 0
            for start in range(0, len(xt), bs):
                batch_idx = perm[start : start + bs]
                xb = xt[batch_idx]
                yb = yt[batch_idx]

                pre_acts, acts = self._forward(xb)
                pred = acts[-1]
                batch_loss = mse(pred, yb)
                loss_sum += batch_loss * len(xb)
                loss_count += len(xb)
                loss_grad = 2 * (pred - yb) / len(xb)

                grads_w: List[np.ndarray] = [None] * len(self.weights)  # type: ignore
                grads_b: List[np.ndarray] = [None] * len(self.biases)  # type: ignore
                grad_out = loss_grad
                for i in reversed(range(len(self.weights))):
                    if i == len(self.weights) - 1:
                        delta = grad_out
                    else:
                        if self.cfg.activation == "relu":
                            delta = grad_out * (pre_acts[i] > 0)
                        else:
                            delta = grad_out * (1 - np.tanh(pre_acts[i]) ** 2)
                    a_prev = acts[i]
                    grads_w[i] = a_prev.T @ delta + wd * self.weights[i]
                    grads_b[i] = np.sum(delta, axis=0)
                    if i > 0:
                        grad_out = delta @ self.weights[i].T
                grad_clip = float(self.cfg.grad_clip)
                if grad_clip > 0:
                    total = 0.0
                    for g in grads_w:
                        total += float(np.sum(g * g))
                    for g in grads_b:
                        total += float(np.sum(g * g))
                    total_norm = float(np.sqrt(total))
                    if total_norm > grad_clip:
                        scale = grad_clip / (total_norm + 1e-12)
                        for i in range(len(grads_w)):
                            grads_w[i] *= scale
                            grads_b[i] *= scale
                for i in range(len(self.weights)):
                    self.weights[i] -= lr * grads_w[i]
                    self.biases[i] -= lr * grads_b[i]

            val_pred = self.predict(xv)
            val_loss = mse(val_pred, yv)
            train_loss = loss_sum / max(1, loss_count)
            print(
                f"Epoch {epoch+1}/{self.cfg.epochs} | "
                f"train_mse={train_loss:.6g} | val_mse={val_loss:.6g}"
            )
            if val_loss < best_val:
                best_val = val_loss
                best_state = ([w.copy() for w in self.weights], [b.copy() for b in self.biases])
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print("Early stopping.")
                    break

        if best_state is not None:
            self.weights, self.biases = best_state

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": self.cfg.__dict__,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "MLPRegressor":
        cfg = MLPConfig(**data["config"])
        weights = [np.array(w) for w in data["weights"]]
        biases = [np.array(b) for b in data["biases"]]
        model = cls(input_dim=weights[0].shape[0], output_dim=weights[-1].shape[1], config=cfg)
        model.weights = weights
        model.biases = biases
        return model

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)
