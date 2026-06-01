from typing import Dict, List, Tuple

import numpy as np


NUMERIC_FEATURES: Tuple[str, ...] = (
    "speed",
    "pitch_deg",
    "noise_level",
    "coeff",
    "lookahead",
)

CONDITION_FEATURES: Tuple[str, ...] = (
    "speed",
    "pitch_deg",
    "noise_level",
)


def build_numeric_matrix(data: Dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([data[name] for name in NUMERIC_FEATURES], axis=1)


def build_condition_matrix(data: Dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([data[name] for name in CONDITION_FEATURES], axis=1)


def build_numeric_matrix_for_candidates(
    speed: float,
    pitch_deg: float,
    noise_level: float,
    candidates: List[Dict[str, object]],
) -> np.ndarray:
    n = len(candidates)
    num = np.zeros((n, len(NUMERIC_FEATURES)), dtype=float)
    num[:, 0] = float(speed)
    num[:, 1] = float(pitch_deg)
    num[:, 2] = float(noise_level)
    num[:, 3] = np.array([float(c.get("coeff", 0.0) or 0.0) for c in candidates], dtype=float)
    num[:, 4] = np.array([float(c.get("lookahead", 0.0) or 0.0) for c in candidates], dtype=float)
    return num


def build_condition_matrix_for_candidates(
    speed: float,
    pitch_deg: float,
    noise_level: float,
    candidates: List[Dict[str, object]],
) -> np.ndarray:
    n = len(candidates)
    num = np.zeros((n, len(CONDITION_FEATURES)), dtype=float)
    num[:, 0] = float(speed)
    num[:, 1] = float(pitch_deg)
    num[:, 2] = float(noise_level)
    return num


def build_param_matrix(data: Dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([data["coeff"], data["lookahead"]], axis=1)


def build_param_matrix_for_candidates(candidates: List[Dict[str, object]]) -> np.ndarray:
    n = len(candidates)
    out = np.zeros((n, 2), dtype=float)
    out[:, 0] = np.array([float(c.get("coeff", 0.0) or 0.0) for c in candidates], dtype=float)
    out[:, 1] = np.array([float(c.get("lookahead", 0.0) or 0.0) for c in candidates], dtype=float)
    return out
