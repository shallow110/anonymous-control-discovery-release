from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def identity(x: np.ndarray) -> np.ndarray:
    return x


def _relu_deriv(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


def _tanh_deriv(x: np.ndarray) -> np.ndarray:
    return 1.0 - np.tanh(x) ** 2


def _linear_deriv(x: np.ndarray) -> np.ndarray:
    return np.ones_like(x)


ACTS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {"relu": relu, "tanh": tanh, "linear": identity}
ACTS_DERIV: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "relu": _relu_deriv,
    "tanh": _tanh_deriv,
    "linear": _linear_deriv,
}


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
    def __init__(self, input_dim: int, output_dim: int, config: MLPConfig) -> None:
        self.cfg = config
        self.act = ACTS.get(config.activation, relu)
        self.act_deriv = ACTS_DERIV.get(config.activation, _relu_deriv)
        self.out_act = ACTS.get(config.output_activation, identity)
        self.out_act_deriv = ACTS_DERIV.get(config.output_activation, _linear_deriv)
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

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[List[np.ndarray], List[np.ndarray]]]:
        pre_acts: List[np.ndarray] = []
        acts: List[np.ndarray] = [x]
        for i in range(len(self.weights)):
            pre = acts[-1] @ self.weights[i] + self.biases[i]
            pre_acts.append(pre)
            if i == len(self.weights) - 1:
                acts.append(self.out_act(pre))
            else:
                acts.append(self.act(pre))
        return acts[-1], (pre_acts, acts)

    def predict(self, x: np.ndarray) -> np.ndarray:
        pred, _ = self.forward(x)
        return pred

    def backward(
        self,
        grad_out: np.ndarray,
        cache: Tuple[List[np.ndarray], List[np.ndarray]],
    ) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        pre_acts, acts = cache
        grads_w: List[np.ndarray] = [None] * len(self.weights)  # type: ignore
        grads_b: List[np.ndarray] = [None] * len(self.biases)  # type: ignore

        grad = grad_out
        for i in reversed(range(len(self.weights))):
            pre = pre_acts[i]
            if i == len(self.weights) - 1:
                grad_pre = grad * self.out_act_deriv(pre)
            else:
                grad_pre = grad * self.act_deriv(pre)
            a_prev = acts[i]
            grads_w[i] = a_prev.T @ grad_pre + self.cfg.weight_decay * self.weights[i]
            grads_b[i] = np.sum(grad_pre, axis=0)
            grad = grad_pre @ self.weights[i].T

        return grad, grads_w, grads_b

    def step(self, grads_w: List[np.ndarray], grads_b: List[np.ndarray]) -> None:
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

        lr = float(self.cfg.learning_rate)
        for i in range(len(self.weights)):
            self.weights[i] -= lr * grads_w[i]
            self.biases[i] -= lr * grads_b[i]

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": self.cfg.__dict__,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "MLPRegressor":
        cfg = MLPConfig(**data["config"])
        weights = [np.array(w, dtype=float) for w in data["weights"]]
        biases = [np.array(b, dtype=float) for b in data["biases"]]
        model = cls(input_dim=weights[0].shape[0], output_dim=weights[-1].shape[1], config=cfg)
        model.weights = weights
        model.biases = biases
        return model
