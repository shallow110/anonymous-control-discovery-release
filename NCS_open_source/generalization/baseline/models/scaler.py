from typing import Dict

import numpy as np


class StandardScaler:
    def __init__(self) -> None:
        self.mean_: np.ndarray = np.array([])
        self.std_: np.ndarray = np.array([])

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean_ = np.mean(x, axis=0)
        self.std_ = np.std(x, axis=0)
        self.std_ = np.where(self.std_ < 1e-12, 1.0, self.std_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std_ + self.mean_

    def to_dict(self) -> Dict[str, list]:
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}

    @classmethod
    def from_dict(cls, data: Dict[str, list]) -> "StandardScaler":
        scaler = cls()
        scaler.mean_ = np.array(data.get("mean", []), dtype=float)
        scaler.std_ = np.array(data.get("std", []), dtype=float)
        return scaler
