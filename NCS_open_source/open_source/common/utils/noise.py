import numpy as np


NOISE_VEL_SCALE = 0.1
NOISE_ATT_SCALE_DEG = 0.02


def infer_noise_level(noise_pos: float, noise_vel: float, noise_att_rad: float) -> float:
    candidates = []
    if np.isfinite(noise_pos):
        candidates.append(float(noise_pos))
    if np.isfinite(noise_vel) and NOISE_VEL_SCALE > 0:
        candidates.append(float(noise_vel) / NOISE_VEL_SCALE)
    if np.isfinite(noise_att_rad) and NOISE_ATT_SCALE_DEG > 0:
        candidates.append(float(np.rad2deg(noise_att_rad)) / NOISE_ATT_SCALE_DEG)
    if not candidates:
        return 0.0
    return float(np.median(candidates))


def infer_noise_level_array(
    noise_pos: np.ndarray,
    noise_vel: np.ndarray,
    noise_att_rad: np.ndarray,
) -> np.ndarray:
    pos = np.asarray(noise_pos, dtype=float)
    vel = np.asarray(noise_vel, dtype=float)
    att = np.asarray(noise_att_rad, dtype=float)

    c1 = pos
    c2 = vel / NOISE_VEL_SCALE if NOISE_VEL_SCALE > 0 else np.full_like(vel, np.nan)
    c3 = np.rad2deg(att) / NOISE_ATT_SCALE_DEG if NOISE_ATT_SCALE_DEG > 0 else np.full_like(att, np.nan)
    stacked = np.vstack([c1, c2, c3])
    return np.nanmedian(stacked, axis=0)
