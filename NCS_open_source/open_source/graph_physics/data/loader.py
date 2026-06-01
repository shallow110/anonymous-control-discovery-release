import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from common.utils.noise import infer_noise_level


N_SEGMENTS = 20
MAX_DISTANCE_LIKE = 1.0e4
MAX_CONTROL_EFFORT = 100.0
MAX_FLIGHT_TIME = 1.0e3
MAX_CORR_MAG = 1.0e4
MAX_ACCEL_MAG = 1.0e4

OBJECTIVE_FIELDS: Tuple[str, ...] = (
    "impact_err",
    "mean_same_time",
    "mean_same_alt",
    "control_effort",
)

AUX_FIELDS: Tuple[str, ...] = (
    "actuator_saturation",
    "flight_time",
)

SEG_SAME_TIME_FIELDS: Tuple[str, ...] = tuple(f"seg_{i:02d}_same_time" for i in range(N_SEGMENTS))
SEG_SAME_ALT_FIELDS: Tuple[str, ...] = tuple(f"seg_{i:02d}_same_alt" for i in range(N_SEGMENTS))
SEG_CORR_TIME_FIELDS: Tuple[str, ...] = tuple(f"seg_{i:02d}_corr_same_time" for i in range(N_SEGMENTS))
SEG_CORR_ALT_FIELDS: Tuple[str, ...] = tuple(f"seg_{i:02d}_corr_same_alt" for i in range(N_SEGMENTS))
SEG_ACCEL_X_FIELDS: Tuple[str, ...] = tuple(f"seg_{i:02d}_accel_x" for i in range(N_SEGMENTS))
SEG_ACCEL_Y_FIELDS: Tuple[str, ...] = tuple(f"seg_{i:02d}_accel_y" for i in range(N_SEGMENTS))
SEG_ACCEL_Z_FIELDS: Tuple[str, ...] = tuple(f"seg_{i:02d}_accel_z" for i in range(N_SEGMENTS))

SEGMENT_FIELDS: Tuple[str, ...] = SEG_SAME_TIME_FIELDS + SEG_SAME_ALT_FIELDS
CORR_FIELDS: Tuple[str, ...] = SEG_CORR_TIME_FIELDS + SEG_CORR_ALT_FIELDS
ACCEL_FIELDS: Tuple[str, ...] = SEG_ACCEL_X_FIELDS + SEG_ACCEL_Y_FIELDS + SEG_ACCEL_Z_FIELDS

TARGET_FIELDS: Tuple[str, ...] = OBJECTIVE_FIELDS + AUX_FIELDS + SEGMENT_FIELDS + CORR_FIELDS + ACCEL_FIELDS


def load_synthetic_rows(path: str, max_rows: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Missing file: {src}")
    with src.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if max_rows and idx >= max_rows:
                break
            rows.append(row)
    return rows


def _as_float(val: Any, default: float = float("nan")) -> float:
    try:
        return float(val)
    except Exception:
        return default


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes", "y"}
    return False


def parse_metric_rows(rows: List[Dict[str, Any]], include_failed: bool = False) -> Dict[str, Any]:
    speed_list: List[float] = []
    pitch_list: List[float] = []
    noise_level_list: List[float] = []
    coeff_list: List[float] = []
    lookahead_list: List[float] = []
    law_id_list: List[str] = []
    target_lists: Dict[str, List[float]] = {name: [] for name in TARGET_FIELDS}

    for row in rows:
        failed = _as_bool(row.get("failed"))
        if failed and not include_failed:
            continue
        speed = _as_float(row.get("speed"))
        pitch = _as_float(row.get("pitch_deg"))
        npos = _as_float(row.get("noise_pos_std"))
        nvel = _as_float(row.get("noise_vel_std"))
        natt = _as_float(row.get("noise_att_std_rad"))
        coeff = _as_float(row.get("coeff"))
        lookahead = _as_float(row.get("lookahead"))
        control_law_id = str(row.get("control_law_id") or row.get("guidance_name") or "").strip()
        targets = {name: _as_float(row.get(name)) for name in TARGET_FIELDS}

        if not np.isfinite(speed) or not np.isfinite(pitch):
            continue
        if not np.isfinite(coeff) or not np.isfinite(lookahead):
            continue
        if not control_law_id:
            continue
        if any(not np.isfinite(val) for val in targets.values()):
            continue

        # Non-negative constraints for distance-like metrics.
        if any(targets[name] < 0 for name in OBJECTIVE_FIELDS):
            continue
        bad_segment = False
        for name in SEGMENT_FIELDS:
            if targets[name] < 0:
                bad_segment = True
                break
        if bad_segment:
            continue
        if targets["impact_err"] > MAX_DISTANCE_LIKE:
            continue
        if targets["mean_same_time"] > MAX_DISTANCE_LIKE:
            continue
        if targets["mean_same_alt"] > MAX_DISTANCE_LIKE:
            continue
        if targets["control_effort"] > MAX_CONTROL_EFFORT:
            continue
        if targets["flight_time"] > MAX_FLIGHT_TIME:
            continue
        if any(targets[name] > MAX_DISTANCE_LIKE for name in SEGMENT_FIELDS):
            continue
        if any(abs(targets[name]) > MAX_CORR_MAG for name in CORR_FIELDS):
            continue
        if any(abs(targets[name]) > MAX_ACCEL_MAG for name in ACCEL_FIELDS):
            continue

        noise_level = infer_noise_level(npos, nvel, natt)

        speed_list.append(speed)
        pitch_list.append(pitch)
        noise_level_list.append(noise_level)
        coeff_list.append(coeff)
        lookahead_list.append(lookahead)
        law_id_list.append(control_law_id)
        for name, val in targets.items():
            target_lists[name].append(val)

    data = {
        "speed": np.array(speed_list, dtype=float),
        "pitch_deg": np.array(pitch_list, dtype=float),
        "noise_level": np.array(noise_level_list, dtype=float),
        "coeff": np.array(coeff_list, dtype=float),
        "lookahead": np.array(lookahead_list, dtype=float),
        "control_law_id": np.array(law_id_list, dtype=object),
    }
    for name in TARGET_FIELDS:
        data[name] = np.array(target_lists[name], dtype=float)
    return data


def parse_training_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return parse_metric_rows(rows, include_failed=False)
