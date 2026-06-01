import csv
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.models.mlp import MLPConfig, MLPRegressor
from baseline.models.scaler import StandardScaler
from generalization_paths import artifact_dir, dataset_dir, output_dir
from graph_baseline.graph.featurizer import build_vocab, featurize_expression


PACKAGE_DIR = Path(__file__).resolve().parent
DATASET_DIR = dataset_dir("uav_terminal")
OUTPUT_DIR = output_dir("uav_terminal")
ARTIFACT_DIR = artifact_dir("uav_terminal")

SURROGATE_RUNS_CSV = DATASET_DIR / "uav_terminal_surrogate_runs.csv"
SURROGATE_SCENARIOS_JSONL = DATASET_DIR / "uav_terminal_scenarios.jsonl"
SURROGATE_CATALOG_JSONL = DATASET_DIR / "uav_terminal_controller_catalog.jsonl"
SURROGATE_DATASET_SUMMARY_JSON = DATASET_DIR / "uav_terminal_dataset_summary.json"
SURROGATE_METRICS_JSON = OUTPUT_DIR / "uav_terminal_surrogate_metrics.json"
SURROGATE_TOPK_CSV = OUTPUT_DIR / "uav_terminal_surrogate_top10.csv"
SURROGATE_TRAINING_SUMMARY_JSON = OUTPUT_DIR / "uav_terminal_surrogate_training_summary.json"
SURROGATE_ID_MODEL = ARTIFACT_DIR / "uav_terminal_surrogate_id_mlp.json"
SURROGATE_AST_MODEL = ARTIFACT_DIR / "uav_terminal_surrogate_ast_mlp.json"
SURROGATE_DELTA_MODEL = ARTIFACT_DIR / "uav_terminal_surrogate_ast_delta_forest.pkl"
SURROGATE_GRAPH_MODEL = ARTIFACT_DIR / "uav_terminal_surrogate_ast_graph_physics.json"
PRED_SCATTER_OBJECTIVE_PNG = OUTPUT_DIR / "uav_terminal_pred_scatter_objective.png"
PER_FAMILY_OBJECTIVE_MAE_PNG = OUTPUT_DIR / "uav_terminal_per_family_objective_mae.png"
SEGMENT_PROFILE_EXAMPLES_PNG = OUTPUT_DIR / "uav_terminal_segment_profile_examples.png"

DT = 0.05
HORIZON = 10.0
OMEGA_CMD_MAX = 1.35
PN_GAIN = 2.6
HEADING_GAIN = 1.05
PREVIEW_GAIN = 0.45
RESIDUAL_SCALE = 0.55
SCENARIO_SPLIT_COUNTS = {"train": 24, "val": 4, "test": 4}
SCENARIO_KINDS = ("tail_chase", "crossing_left", "crossing_right", "evade_turn", "weave")
SEGMENT_COUNT = 10
BASELINE_MONTE_CARLO_ROLLOUTS = 1
FAIL_PENALTY = 1e6
FAILED_TERMINAL_RANGE = 2400.0
FAILED_MEAN_RANGE = 2400.0
FAILED_HEADING_ERR = math.pi
FAILED_CONTROL_EFFORT = HORIZON
FAILED_SEGMENT_RANGE = 2400.0

SURROGATE_NUMERIC_FEATURES: Tuple[str, ...] = (
    "kind_tail_chase",
    "kind_crossing_left",
    "kind_crossing_right",
    "kind_evade_turn",
    "kind_weave",
    "pursuer_speed",
    "target_speed",
    "initial_range",
    "initial_los_deg",
    "initial_heading_deg",
    "target_heading_deg",
    "wind_x",
    "wind_y",
    "noise_range_std",
    "noise_bearing_std",
    "noise_heading_std",
    "noise_target_speed_std",
    "noise_target_heading_std",
    "tau_omega",
    "capture_radius",
    "turn_bias",
    "turn_amp",
    "turn_freq",
    "switch_t",
    "switch_width",
    "coeff",
    "lookahead",
)
GLOBAL_TARGET_FEATURES: Tuple[str, ...] = (
    "terminal_window_range",
    "mean_range",
    "terminal_heading_err",
    "control_effort",
)
SEGMENT_TARGET_FEATURES: Tuple[str, ...] = tuple(f"seg_range_{idx:02d}" for idx in range(SEGMENT_COUNT))
SURROGATE_TARGET_FEATURES: Tuple[str, ...] = GLOBAL_TARGET_FEATURES + SEGMENT_TARGET_FEATURES
OBJECTIVE_WEIGHTS: Dict[str, float] = {
    "terminal_window_range": 0.45,
    "mean_range": 0.20,
    "terminal_heading_err": 0.25,
    "control_effort": 0.10,
}
SURROGATE_NUMERIC_KEYS = set(SURROGATE_NUMERIC_FEATURES) | set(SURROGATE_TARGET_FEATURES) | {"objective", "failed"}


def ensure_surrogate_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path: Union[str, Path], payload: Dict[str, object]) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def write_jsonl(path: Union[str, Path], rows: Sequence[Dict[str, object]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_jsonl(path: Union[str, Path]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rows.append(json.loads(text))
    return rows


def write_csv(path: Union[str, Path], rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_surrogate_rows(path: Union[str, Path]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            row: Dict[str, object] = {}
            for key, value in raw.items():
                if key in SURROGATE_NUMERIC_KEYS:
                    try:
                        row[key] = float(value)
                    except Exception:
                        row[key] = float("nan")
                else:
                    row[key] = value
            rows.append(row)
    return rows


def build_guidance_laws() -> List[Dict[str, object]]:
    return [
        {"guidance_name": "hdg_p", "guidance_family": "heading", "expression": "heading_err"},
        {
            "guidance_name": "hdg_preview",
            "guidance_family": "heading_preview",
            "expression": "(heading_err_preview + 0.5 * heading_err)",
        },
        {"guidance_name": "los_rate", "guidance_family": "los_rate", "expression": "los_rate_norm"},
        {
            "guidance_name": "los_mix",
            "guidance_family": "los_mix",
            "expression": "(los_rate_norm + 0.5 * heading_err)",
        },
        {
            "guidance_name": "pn_blend",
            "guidance_family": "pn_blend",
            "expression": "(pn_base_norm + 0.5 * heading_err_preview)",
        },
        {
            "guidance_name": "zem_like",
            "guidance_family": "zem_like",
            "expression": "(zem_norm + 0.4 * heading_err)",
        },
        {
            "guidance_name": "cross_vel",
            "guidance_family": "cross_vel",
            "expression": "(cross_vel_norm + 0.3 * lead_sin)",
        },
        {
            "guidance_name": "tgo_weighted",
            "guidance_family": "tgo_weighted",
            "expression": "(heading_err * (1.0 + tgo_norm))",
        },
        {
            "guidance_name": "lead_mix",
            "guidance_family": "lead_mix",
            "expression": "(lead_sin + 0.5 * los_rate_norm)",
        },
        {
            "guidance_name": "range_bias",
            "guidance_family": "range_bias",
            "expression": "((0.6 + range_norm) * heading_err_preview)",
        },
    ]


def build_controller_catalog() -> List[Dict[str, object]]:
    coeffs = (0.55, 0.80, 1.05, 1.30, 1.55)
    lookaheads = (0.0, 0.35)
    catalog: List[Dict[str, object]] = []
    idx = 0
    for law in build_guidance_laws():
        for coeff in coeffs:
            for lookahead in lookaheads:
                catalog.append(
                    {
                        "controller_id": f"uav_term_ctrl_{idx:03d}",
                        "guidance_name": str(law["guidance_name"]),
                        "guidance_family": str(law["guidance_family"]),
                        "expression": str(law["expression"]),
                        "coeff": float(coeff),
                        "lookahead": float(lookahead),
                    }
                )
                idx += 1
    if len(catalog) != 100:
        raise RuntimeError(f"Expected 100 controllers, got {len(catalog)}")
    return catalog


def _scenario_split(local_idx: int, split_counts: Optional[Dict[str, int]] = None) -> str:
    counts = dict(split_counts or SCENARIO_SPLIT_COUNTS)
    train_cut = int(counts["train"])
    val_cut = train_cut + int(counts["val"])
    if local_idx < train_cut:
        return "train"
    if local_idx < val_cut:
        return "val"
    return "test"


def make_surrogate_scenario(
    kind: str,
    local_idx: int,
    rng: np.random.Generator,
    split_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "traj_kind": kind,
        "split": _scenario_split(local_idx, split_counts=split_counts),
        "pursuer_speed": float(rng.uniform(155.0, 215.0)),
        "target_speed": float(rng.uniform(75.0, 120.0)),
        "initial_range": float(rng.uniform(760.0, 1220.0)),
        "initial_los_deg": float(rng.uniform(-28.0, 28.0)),
        "initial_heading_deg": float(rng.uniform(-12.0, 12.0)),
        "target_heading_deg": 0.0,
        "wind_x": float(rng.uniform(-10.0, 10.0)),
        "wind_y": float(rng.uniform(-8.0, 8.0)),
        "noise_range_std": float(rng.uniform(0.8, 6.0)),
        "noise_bearing_std": float(rng.uniform(np.deg2rad(0.05), np.deg2rad(0.55))),
        "noise_heading_std": float(rng.uniform(np.deg2rad(0.03), np.deg2rad(0.35))),
        "noise_target_speed_std": float(rng.uniform(0.15, 2.2)),
        "noise_target_heading_std": float(rng.uniform(np.deg2rad(0.04), np.deg2rad(0.45))),
        "tau_omega": float(rng.uniform(0.12, 0.28)),
        "capture_radius": float(rng.uniform(18.0, 40.0)),
        "turn_bias": float(rng.uniform(-0.10, 0.10)),
        "turn_amp": 0.0,
        "turn_freq": 0.0,
        "switch_t": float(rng.uniform(3.0, 6.0)),
        "switch_width": float(rng.uniform(0.5, 1.3)),
    }
    if kind == "tail_chase":
        row["target_heading_deg"] = float(rng.uniform(-12.0, 12.0))
        row["turn_bias"] = 0.4 * float(row["turn_bias"])
    elif kind == "crossing_left":
        row["target_heading_deg"] = float(rng.uniform(60.0, 108.0))
        row["turn_bias"] = 0.6 * float(row["turn_bias"])
    elif kind == "crossing_right":
        row["target_heading_deg"] = float(rng.uniform(-108.0, -60.0))
        row["turn_bias"] = 0.6 * float(row["turn_bias"])
    elif kind == "evade_turn":
        row["target_heading_deg"] = float(rng.uniform(-18.0, 18.0))
        row["turn_amp"] = float(rng.uniform(0.08, 0.20)) * (-1.0 if local_idx % 2 else 1.0)
    elif kind == "weave":
        row["target_heading_deg"] = float(rng.uniform(-15.0, 15.0))
        row["turn_amp"] = float(rng.uniform(0.05, 0.13))
        row["turn_freq"] = float(rng.uniform(0.45, 1.05))
        row["turn_bias"] = 0.35 * float(row["turn_bias"])
    else:
        raise ValueError(f"Unknown terminal-guidance kind: {kind}")
    return row


def build_surrogate_scenarios(seed: int = 0, split_counts: Optional[Dict[str, int]] = None) -> List[Dict[str, object]]:
    counts = dict(split_counts or SCENARIO_SPLIT_COUNTS)
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []
    scenario_index = 0
    for kind in SCENARIO_KINDS:
        for local_idx in range(int(sum(counts.values()))):
            row = make_surrogate_scenario(kind, local_idx, rng, split_counts=counts)
            row["scenario_id"] = f"uav_term_scn_{scenario_index:03d}"
            row["kind_tail_chase"] = 1.0 if kind == "tail_chase" else 0.0
            row["kind_crossing_left"] = 1.0 if kind == "crossing_left" else 0.0
            row["kind_crossing_right"] = 1.0 if kind == "crossing_right" else 0.0
            row["kind_evade_turn"] = 1.0 if kind == "evade_turn" else 0.0
            row["kind_weave"] = 1.0 if kind == "weave" else 0.0
            rows.append(row)
            scenario_index += 1
    return rows


def _wrap_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def _smooth_switch(t: float, t0: float, width: float) -> float:
    return 0.5 * (1.0 + math.tanh((t - t0) / max(width, 1e-6)))


def _deterministic_noise(std: float, t: float, scale: float = 1.0) -> float:
    return float(std) * float(scale) * (
        0.55 * math.sin(0.91 * t + 0.17) + 0.30 * math.cos(1.77 * t - 0.41) + 0.15 * math.sin(2.63 * t + 1.11)
    )


def _target_turn_rate(scenario: Dict[str, object], t: float) -> float:
    kind = str(scenario["traj_kind"])
    turn_bias = float(scenario["turn_bias"])
    turn_amp = float(scenario["turn_amp"])
    if kind == "tail_chase":
        return turn_bias
    if kind.startswith("crossing"):
        return 0.7 * turn_bias
    if kind == "evade_turn":
        return turn_bias + turn_amp * _smooth_switch(float(t), float(scenario["switch_t"]), float(scenario["switch_width"]))
    if kind == "weave":
        return turn_bias + turn_amp * math.sin(float(scenario["turn_freq"]) * float(t) + 0.4)
    raise ValueError(f"Unknown terminal-guidance kind: {kind}")


def evaluate_expression(expression: str, feature_env: Dict[str, float]) -> float:
    safe_globals = {"__builtins__": {}}
    safe_locals = dict(feature_env)
    safe_locals["tanh"] = np.tanh
    safe_locals["abs"] = np.abs
    safe_locals["sin"] = np.sin
    safe_locals["cos"] = np.cos
    return float(eval(expression, safe_globals, safe_locals))


def clip_turn_command(value: float) -> float:
    return float(np.clip(float(value), -OMEGA_CMD_MAX, OMEGA_CMD_MAX))


def terminal_feature_env(
    scenario: Dict[str, object],
    own_x: float,
    own_y: float,
    own_heading_est: float,
    tgt_x_est: float,
    tgt_y_est: float,
    tgt_heading_est: float,
    pursuer_speed: float,
    tgt_speed_est: float,
    wind_x: float,
    wind_y: float,
    lookahead: float,
    t: float,
) -> Dict[str, float]:
    dx = float(tgt_x_est) - float(own_x)
    dy = float(tgt_y_est) - float(own_y)
    range_est = math.sqrt(dx * dx + dy * dy) + 1e-9
    bearing_est = math.atan2(dy, dx)

    own_vx = float(pursuer_speed) * math.cos(float(own_heading_est)) + float(wind_x)
    own_vy = float(pursuer_speed) * math.sin(float(own_heading_est)) + float(wind_y)
    tgt_vx = float(tgt_speed_est) * math.cos(float(tgt_heading_est))
    tgt_vy = float(tgt_speed_est) * math.sin(float(tgt_heading_est))
    rel_vx = tgt_vx - own_vx
    rel_vy = tgt_vy - own_vy

    closing_speed = -(dx * rel_vx + dy * rel_vy) / range_est
    los_rate = (dx * rel_vy - dy * rel_vx) / max(range_est * range_est, 1e-9)
    heading_err = _wrap_angle(bearing_est - float(own_heading_est))
    lead_angle = _wrap_angle(float(tgt_heading_est) - bearing_est)
    cross_vel = -math.sin(bearing_est) * rel_vx + math.cos(bearing_est) * rel_vy
    tgo = range_est / max(closing_speed, 15.0)

    t_future = float(t) + float(lookahead)
    w_future = _target_turn_rate(scenario, t_future)
    tgt_heading_future = float(tgt_heading_est) + float(lookahead) * float(w_future)
    tgt_x_future = float(tgt_x_est) + float(lookahead) * float(tgt_speed_est) * math.cos(float(tgt_heading_est))
    tgt_y_future = float(tgt_y_est) + float(lookahead) * float(tgt_speed_est) * math.sin(float(tgt_heading_est))

    dx_p = tgt_x_future - float(own_x)
    dy_p = tgt_y_future - float(own_y)
    range_p = math.sqrt(dx_p * dx_p + dy_p * dy_p) + 1e-9
    bearing_p = math.atan2(dy_p, dx_p)
    heading_err_preview = _wrap_angle(bearing_p - float(own_heading_est))
    rel_vx_p = float(tgt_speed_est) * math.cos(tgt_heading_future) - own_vx
    rel_vy_p = float(tgt_speed_est) * math.sin(tgt_heading_future) - own_vy
    los_rate_preview = (dx_p * rel_vy_p - dy_p * rel_vx_p) / max(range_p * range_p, 1e-9)

    omega_base = clip_turn_command(
        PN_GAIN * los_rate + HEADING_GAIN * heading_err + PREVIEW_GAIN * heading_err_preview
    )
    return {
        "heading_err": float(heading_err),
        "heading_err_preview": float(heading_err_preview),
        "los_rate_norm": float(los_rate / OMEGA_CMD_MAX),
        "los_rate_preview_norm": float(los_rate_preview / OMEGA_CMD_MAX),
        "pn_base_norm": float(omega_base / OMEGA_CMD_MAX),
        "zem_norm": float(np.clip(cross_vel * tgo / 450.0, -3.0, 3.0)),
        "cross_vel_norm": float(np.clip(cross_vel / 120.0, -3.0, 3.0)),
        "lead_sin": float(math.sin(lead_angle)),
        "tgo_norm": float(np.clip(tgo / 8.0, 0.0, 3.0)),
        "range_norm": float(np.clip(range_est / 1200.0, 0.0, 3.0)),
    }


def compute_objective(metrics: Dict[str, float], failed: bool) -> float:
    if failed:
        return float(FAIL_PENALTY)
    total = 0.0
    for name, weight in OBJECTIVE_WEIGHTS.items():
        total += float(weight) * float(metrics[name])
    return float(total)


def simulate_controller_on_scenario(spec: Dict[str, object], scenario: Dict[str, object], seed: int) -> Dict[str, object]:
    del seed  # Deterministic structured-noise benchmark.

    initial_range = float(scenario["initial_range"])
    initial_los = math.radians(float(scenario["initial_los_deg"]))
    own_x = 0.0
    own_y = 0.0
    own_heading = math.radians(float(scenario["initial_heading_deg"]))
    own_turn_rate = 0.0

    tgt_x = initial_range * math.cos(initial_los)
    tgt_y = initial_range * math.sin(initial_los)
    tgt_heading = math.radians(float(scenario["target_heading_deg"]))
    pursuer_speed = float(scenario["pursuer_speed"])
    tgt_speed = float(scenario["target_speed"])

    range_series: List[float] = []
    heading_series: List[float] = []
    effort_series: List[float] = []
    failed = False

    for t in np.arange(0.0, HORIZON + 1e-9, DT):
        wind_x = float(scenario["wind_x"]) + _deterministic_noise(abs(float(scenario["wind_x"])) * 0.08, float(t), scale=0.6)
        wind_y = float(scenario["wind_y"]) + _deterministic_noise(abs(float(scenario["wind_y"])) * 0.08, float(t) + 0.4, scale=0.6)

        true_range = math.sqrt((tgt_x - own_x) ** 2 + (tgt_y - own_y) ** 2) + 1e-9
        true_bearing = math.atan2(tgt_y - own_y, tgt_x - own_x)
        own_heading_est = own_heading + _deterministic_noise(float(scenario["noise_heading_std"]), float(t))
        range_meas = max(1.0, true_range + _deterministic_noise(float(scenario["noise_range_std"]), float(t) + 0.2))
        bearing_meas = true_bearing + _deterministic_noise(float(scenario["noise_bearing_std"]), float(t) + 0.6)
        tgt_heading_est = tgt_heading + _deterministic_noise(float(scenario["noise_target_heading_std"]), float(t) + 0.8)
        tgt_speed_est = max(10.0, tgt_speed + _deterministic_noise(float(scenario["noise_target_speed_std"]), float(t) + 1.1))

        tgt_x_est = own_x + range_meas * math.cos(bearing_meas)
        tgt_y_est = own_y + range_meas * math.sin(bearing_meas)
        feature_env = terminal_feature_env(
            scenario=scenario,
            own_x=own_x,
            own_y=own_y,
            own_heading_est=own_heading_est,
            tgt_x_est=tgt_x_est,
            tgt_y_est=tgt_y_est,
            tgt_heading_est=tgt_heading_est,
            pursuer_speed=pursuer_speed,
            tgt_speed_est=tgt_speed_est,
            wind_x=wind_x,
            wind_y=wind_y,
            lookahead=float(spec["lookahead"]),
            t=float(t),
        )
        omega_base = float(feature_env["pn_base_norm"]) * OMEGA_CMD_MAX
        omega_residual = evaluate_expression(str(spec["expression"]), feature_env)
        omega_cmd = clip_turn_command(omega_base + RESIDUAL_SCALE * float(spec["coeff"]) * omega_residual)

        range_series.append(float(true_range))
        heading_series.append(float(abs(_wrap_angle(true_bearing - own_heading))))
        effort_series.append(float(abs(omega_cmd) / OMEGA_CMD_MAX))

        if (not np.isfinite(true_range)) or true_range > 2800.0 or abs(float(own_turn_rate)) > 3.2:
            failed = True
            break

        own_turn_rate += DT * ((omega_cmd - own_turn_rate) / max(float(scenario["tau_omega"]), 1e-6))
        own_heading = _wrap_angle(own_heading + DT * own_turn_rate)
        own_x += DT * (pursuer_speed * math.cos(own_heading) + wind_x)
        own_y += DT * (pursuer_speed * math.sin(own_heading) + wind_y)

        tgt_turn_rate = _target_turn_rate(scenario, float(t))
        tgt_heading = _wrap_angle(tgt_heading + DT * tgt_turn_rate)
        tgt_x += DT * tgt_speed * math.cos(tgt_heading)
        tgt_y += DT * tgt_speed * math.sin(tgt_heading)

    row: Dict[str, object] = {
        "scenario_id": str(scenario["scenario_id"]),
        "traj_kind": str(scenario["traj_kind"]),
        "split": str(scenario["split"]),
        "controller_id": str(spec["controller_id"]),
        "guidance_name": str(spec["guidance_name"]),
        "guidance_family": str(spec["guidance_family"]),
        "expression": str(spec["expression"]),
        "coeff": float(spec["coeff"]),
        "lookahead": float(spec["lookahead"]),
    }
    for name in SURROGATE_NUMERIC_FEATURES:
        if name in row:
            continue
        row[name] = float(scenario[name]) if name in scenario else float(spec[name])

    if failed or not range_series:
        metrics = {
            "terminal_window_range": FAILED_TERMINAL_RANGE,
            "mean_range": FAILED_MEAN_RANGE,
            "terminal_heading_err": FAILED_HEADING_ERR,
            "control_effort": FAILED_CONTROL_EFFORT,
        }
        segments = [FAILED_SEGMENT_RANGE for _ in range(SEGMENT_COUNT)]
        failed_flag = 1.0
    else:
        range_arr = np.array(range_series, dtype=float)
        heading_arr = np.array(heading_series, dtype=float)
        effort_arr = np.array(effort_series, dtype=float)
        tail = max(3, len(range_arr) // 5)
        metrics = {
            "terminal_window_range": float(np.mean(range_arr[-tail:])),
            "mean_range": float(np.mean(range_arr)),
            "terminal_heading_err": float(np.mean(heading_arr[-tail:])),
            "control_effort": float(np.sum(effort_arr) * DT),
        }
        bounds = np.linspace(0, len(range_arr), SEGMENT_COUNT + 1, dtype=int)
        segments = []
        for seg_idx in range(SEGMENT_COUNT):
            lo = int(bounds[seg_idx])
            hi = int(bounds[seg_idx + 1])
            if hi <= lo:
                segments.append(float(range_arr[min(lo, len(range_arr) - 1)]))
            else:
                segments.append(float(np.mean(range_arr[lo:hi])))
        failed_flag = 0.0

    for key, value in metrics.items():
        row[key] = float(value)
    for seg_idx, value in enumerate(segments):
        row[f"seg_range_{seg_idx:02d}"] = float(value)
    row["failed"] = float(failed_flag)
    row["objective"] = compute_objective(metrics, bool(failed_flag > 0.5))
    return row


def get_split_masks(rows: Sequence[Dict[str, object]]) -> Dict[str, np.ndarray]:
    split_arr = np.array([str(row["split"]) for row in rows], dtype=object)
    return {
        "train": split_arr == "train",
        "val": split_arr == "val",
        "test": split_arr == "test",
    }


def get_nonfailed_mask(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.array([float(row["failed"]) < 0.5 for row in rows], dtype=bool)


def build_numeric_matrix(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.array([[float(row[name]) for name in SURROGATE_NUMERIC_FEATURES] for row in rows], dtype=float)


def build_target_matrix(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.array([[float(row[name]) for name in SURROGATE_TARGET_FEATURES] for row in rows], dtype=float)


def controller_id_array(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.array([str(row["controller_id"]) for row in rows], dtype=object)


def build_ast_feature_map(catalog: Sequence[Dict[str, object]]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    expressions = [str(spec["expression"]) for spec in catalog]
    vocab = build_vocab(expressions)
    feature_map: Dict[str, np.ndarray] = {}
    for spec in catalog:
        feature_map[str(spec["controller_id"])] = featurize_expression(str(spec["expression"]), vocab)
    return vocab, feature_map


def baseline_controller() -> Dict[str, object]:
    return {
        "controller_id": "uav_term_baseline",
        "guidance_name": "baseline_zero",
        "guidance_family": "baseline_zero",
        "expression": "0.0",
        "coeff": 0.0,
        "lookahead": 0.0,
    }


def controller_probe_envs() -> List[Dict[str, float]]:
    return [
        {
            "heading_err": 0.0,
            "heading_err_preview": 0.0,
            "los_rate_norm": 0.0,
            "los_rate_preview_norm": 0.0,
            "pn_base_norm": 0.0,
            "zem_norm": 0.0,
            "cross_vel_norm": 0.0,
            "lead_sin": 0.0,
            "tgo_norm": 0.0,
            "range_norm": 0.0,
        },
        {
            "heading_err": 0.30,
            "heading_err_preview": 0.40,
            "los_rate_norm": 0.20,
            "los_rate_preview_norm": 0.25,
            "pn_base_norm": 0.30,
            "zem_norm": 0.70,
            "cross_vel_norm": 0.50,
            "lead_sin": 0.40,
            "tgo_norm": 1.20,
            "range_norm": 1.00,
        },
        {
            "heading_err": -0.30,
            "heading_err_preview": -0.40,
            "los_rate_norm": -0.20,
            "los_rate_preview_norm": -0.25,
            "pn_base_norm": -0.30,
            "zem_norm": -0.70,
            "cross_vel_norm": -0.50,
            "lead_sin": -0.40,
            "tgo_norm": 0.80,
            "range_norm": 0.60,
        },
        {
            "heading_err": 0.65,
            "heading_err_preview": 0.50,
            "los_rate_norm": 0.45,
            "los_rate_preview_norm": 0.35,
            "pn_base_norm": 0.55,
            "zem_norm": 1.40,
            "cross_vel_norm": 1.10,
            "lead_sin": 0.80,
            "tgo_norm": 1.80,
            "range_norm": 1.40,
        },
        {
            "heading_err": -0.65,
            "heading_err_preview": -0.50,
            "los_rate_norm": -0.45,
            "los_rate_preview_norm": -0.35,
            "pn_base_norm": -0.55,
            "zem_norm": -1.40,
            "cross_vel_norm": -1.10,
            "lead_sin": -0.80,
            "tgo_norm": 1.50,
            "range_norm": 1.10,
        },
    ]


def build_probe_feature_map(catalog: Sequence[Dict[str, object]]) -> Dict[str, np.ndarray]:
    probe_envs = controller_probe_envs()
    feature_map: Dict[str, np.ndarray] = {}
    for spec in catalog:
        values = [evaluate_expression(str(spec["expression"]), env) for env in probe_envs]
        feature_map[str(spec["controller_id"])] = np.array(values, dtype=float)
    return feature_map


def build_baseline_target_map(
    rows: Sequence[Dict[str, object]],
    repeats: int = BASELINE_MONTE_CARLO_ROLLOUTS,
) -> Dict[str, np.ndarray]:
    scenario_rows: Dict[str, Dict[str, object]] = {}
    for row in rows:
        scenario_rows.setdefault(str(row["scenario_id"]), row)
    base_spec = baseline_controller()
    baseline_map: Dict[str, np.ndarray] = {}
    for scenario_id in sorted(scenario_rows.keys()):
        scenario = scenario_rows[scenario_id]
        aggregate = np.zeros(len(SURROGATE_TARGET_FEATURES), dtype=float)
        for rep in range(max(1, int(repeats))):
            sim_row = simulate_controller_on_scenario(base_spec, scenario, seed=1234 + rep)
            aggregate += np.array([float(sim_row[name]) for name in SURROGATE_TARGET_FEATURES], dtype=float)
        baseline_map[scenario_id] = aggregate / max(1, int(repeats))
    return baseline_map


def build_delta_feature_matrix(
    rows: Sequence[Dict[str, object]],
    catalog: Sequence[Dict[str, object]],
    baseline_map: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if baseline_map is None:
        baseline_map = build_baseline_target_map(rows)
    numeric = build_numeric_matrix(rows)
    baseline_targets = np.stack([baseline_map[str(row["scenario_id"])] for row in rows]).astype(float)
    _, ast_map = build_ast_feature_map(catalog)
    probe_map = build_probe_feature_map(catalog)
    ast = np.stack([ast_map[str(row["controller_id"])] for row in rows]).astype(float)
    probe = np.stack([probe_map[str(row["controller_id"])] for row in rows]).astype(float)
    x = np.hstack([numeric, baseline_targets[:, : len(GLOBAL_TARGET_FEATURES)], ast, probe])
    return x, baseline_targets


def save_delta_surrogate_model(path: Union[str, Path], model: object) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        pickle.dump({"model_kind": "ast_delta_forest", "model": model}, handle)


def load_delta_surrogate_model(path: Union[str, Path]) -> Dict[str, object]:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def predict_with_delta_model(
    model_payload: Dict[str, object],
    rows: Sequence[Dict[str, object]],
    catalog: Sequence[Dict[str, object]],
    baseline_map: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    x, baseline_targets = build_delta_feature_matrix(rows, catalog, baseline_map=baseline_map)
    delta_pred = np.asarray(model_payload["model"].predict(x), dtype=float)
    return delta_pred + baseline_targets


def save_surrogate_model(
    path: Union[str, Path],
    model_kind: str,
    mlp: MLPRegressor,
    numeric_scaler: StandardScaler,
    target_scaler: StandardScaler,
    controller_ids: Sequence[str],
    vocab: Optional[Sequence[str]] = None,
) -> None:
    payload: Dict[str, object] = {
        "model_kind": model_kind,
        "mlp": mlp.to_dict(),
        "numeric_scaler": numeric_scaler.to_dict(),
        "target_scaler": target_scaler.to_dict(),
        "numeric_features": list(SURROGATE_NUMERIC_FEATURES),
        "target_features": list(SURROGATE_TARGET_FEATURES),
        "global_target_features": list(GLOBAL_TARGET_FEATURES),
        "controller_ids": list(controller_ids),
    }
    if vocab is not None:
        payload["vocab"] = list(vocab)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def load_surrogate_model(path: Union[str, Path]) -> Dict[str, object]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "model_kind": str(data["model_kind"]),
        "mlp": MLPRegressor.from_dict(data["mlp"]),
        "numeric_scaler": StandardScaler.from_dict(data["numeric_scaler"]),
        "target_scaler": StandardScaler.from_dict(data["target_scaler"]),
        "numeric_features": list(data["numeric_features"]),
        "target_features": list(data["target_features"]),
        "global_target_features": list(data["global_target_features"]),
        "controller_ids": list(data["controller_ids"]),
        "vocab": list(data.get("vocab", [])),
    }


def predict_with_surrogate_model(
    model_payload: Dict[str, object],
    rows: Sequence[Dict[str, object]],
    catalog: Sequence[Dict[str, object]],
) -> np.ndarray:
    numeric = build_numeric_matrix(rows)
    x_num = model_payload["numeric_scaler"].transform(numeric)
    controller_ids = controller_id_array(rows)
    order = list(model_payload["controller_ids"])

    if str(model_payload["model_kind"]) == "id_mlp":
        index = {cid: idx for idx, cid in enumerate(order)}
        one_hot = np.zeros((len(rows), len(order)), dtype=float)
        for row_idx, controller_id in enumerate(controller_ids):
            one_hot[row_idx, index[str(controller_id)]] = 1.0
        x = np.hstack([x_num, one_hot])
    else:
        vocab = list(model_payload["vocab"])
        spec_map = {str(spec["controller_id"]): spec for spec in catalog}
        sample = featurize_expression(str(catalog[0]["expression"]), vocab)
        ast = np.zeros((len(rows), len(sample)), dtype=float)
        for row_idx, controller_id in enumerate(controller_ids):
            ast[row_idx] = featurize_expression(str(spec_map[str(controller_id)]["expression"]), vocab)
        x = np.hstack([x_num, ast])

    pred_scaled = model_payload["mlp"].predict(x)
    return model_payload["target_scaler"].inverse_transform(pred_scaled)


def objective_from_target_matrix(targets: np.ndarray) -> np.ndarray:
    out = np.zeros(targets.shape[0], dtype=float)
    for idx, name in enumerate(GLOBAL_TARGET_FEATURES):
        out += float(OBJECTIVE_WEIGHTS[name]) * targets[:, idx]
    return out


def regression_metric_bundle(y_true: np.ndarray, y_pred: np.ndarray, target_names: Sequence[str]) -> Dict[str, object]:
    err = y_pred - y_true
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err * err, axis=0))
    ss_res = np.sum(err * err, axis=0)
    target_center = y_true - np.mean(y_true, axis=0, keepdims=True)
    ss_tot = np.sum(target_center * target_center, axis=0)
    ss_tot = np.where(ss_tot > 1e-12, ss_tot, 1e-12)
    r2 = 1.0 - (ss_res / ss_tot)
    std = np.std(y_true, axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    per_target: Dict[str, Dict[str, float]] = {}
    for idx, name in enumerate(target_names):
        per_target[str(name)] = {
            "mae": float(mae[idx]),
            "rmse": float(rmse[idx]),
            "rmae": float(mae[idx] / std[idx]),
            "r2": float(r2[idx]),
        }
    objective_true = objective_from_target_matrix(y_true)
    objective_pred = objective_from_target_matrix(y_pred)
    objective_err = objective_pred - objective_true
    objective_ss_res = float(np.sum(objective_err * objective_err))
    objective_ss_tot = max(float(np.sum((objective_true - np.mean(objective_true)) ** 2)), 1e-12)
    metrics: Dict[str, object] = {
        "per_target": per_target,
        "objective_mae": float(np.mean(np.abs(objective_err))),
        "objective_rmse": float(np.sqrt(np.mean(objective_err * objective_err))),
        "objective_rmae": float(np.mean(np.abs(objective_err)) / max(float(np.std(objective_true)), 1e-12)),
        "objective_r2": float(1.0 - objective_ss_res / objective_ss_tot),
    }
    seg_slice = len(GLOBAL_TARGET_FEATURES)
    if y_true.shape[1] > seg_slice:
        seg_err = np.abs(err[:, seg_slice:])
        metrics["segment_mae_mean"] = float(np.mean(seg_err))
        metrics["segment_mae_by_index"] = {
            f"seg_{idx:02d}": float(np.mean(seg_err[:, idx])) for idx in range(seg_err.shape[1])
        }
    return metrics


def scenario_summary(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    by_split: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    by_kind: Dict[str, int] = {}
    failed = 0
    for row in rows:
        split = str(row["split"])
        kind = str(row["traj_kind"])
        by_split[split] = by_split.get(split, 0) + 1
        by_kind[kind] = by_kind.get(kind, 0) + 1
        if float(row["failed"]) >= 0.5:
            failed += 1
    return {
        "rows": len(rows),
        "rows_by_split": by_split,
        "rows_by_traj_kind": by_kind,
        "failed_rows": int(failed),
        "failed_rate": float(failed / max(1, len(rows))),
    }


def fit_mlp_with_fixed_validation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: MLPConfig,
) -> MLPRegressor:
    model = MLPRegressor(input_dim=x_train.shape[1], output_dim=y_train.shape[1], config=config)
    rng = np.random.default_rng(config.seed)
    lr = float(config.learning_rate)
    wd = float(config.weight_decay)
    batch_size = max(1, int(config.batch_size))
    best_val = float("inf")
    best_state = None
    patience = 200
    wait = 0

    for epoch in range(int(config.epochs)):
        perm = rng.permutation(x_train.shape[0])
        loss_sum = 0.0
        count = 0
        for start in range(0, x_train.shape[0], batch_size):
            batch_idx = perm[start : start + batch_size]
            xb = x_train[batch_idx]
            yb = y_train[batch_idx]

            pre_acts, acts = model._forward(xb)
            pred = acts[-1]
            batch_loss = float(np.mean((pred - yb) ** 2))
            loss_sum += batch_loss * len(batch_idx)
            count += len(batch_idx)

            loss_grad = 2.0 * (pred - yb) / max(1, len(batch_idx))
            grads_w = [np.zeros_like(w) for w in model.weights]
            grads_b = [np.zeros_like(b) for b in model.biases]
            grad_out = loss_grad
            for layer_idx in reversed(range(len(model.weights))):
                if layer_idx == len(model.weights) - 1:
                    delta = grad_out
                else:
                    if config.activation == "relu":
                        delta = grad_out * (pre_acts[layer_idx] > 0)
                    else:
                        delta = grad_out * (1.0 - np.tanh(pre_acts[layer_idx]) ** 2)
                a_prev = acts[layer_idx]
                grads_w[layer_idx] = a_prev.T @ delta + wd * model.weights[layer_idx]
                grads_b[layer_idx] = np.sum(delta, axis=0)
                if layer_idx > 0:
                    grad_out = delta @ model.weights[layer_idx].T

            grad_clip = float(config.grad_clip)
            if grad_clip > 0:
                total_sq = 0.0
                for grad in grads_w:
                    total_sq += float(np.sum(grad * grad))
                for grad in grads_b:
                    total_sq += float(np.sum(grad * grad))
                total_norm = float(np.sqrt(total_sq))
                if total_norm > grad_clip:
                    scale = grad_clip / (total_norm + 1e-12)
                    for layer_idx in range(len(grads_w)):
                        grads_w[layer_idx] *= scale
                        grads_b[layer_idx] *= scale

            for layer_idx in range(len(model.weights)):
                model.weights[layer_idx] -= lr * grads_w[layer_idx]
                model.biases[layer_idx] -= lr * grads_b[layer_idx]

        train_loss = loss_sum / max(1, count)
        val_pred = model.predict(x_val)
        val_loss = float(np.mean((val_pred - y_val) ** 2))
        print(f"Epoch {epoch + 1}/{config.epochs} | train_mse={train_loss:.6g} | val_mse={val_loss:.6g}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = ([w.copy() for w in model.weights], [b.copy() for b in model.biases])
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping.")
                break

    if best_state is not None:
        model.weights, model.biases = best_state
    return model


def train_surrogate_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden_sizes: Tuple[int, ...],
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    seed: int,
) -> MLPRegressor:
    config = MLPConfig(
        hidden_sizes=hidden_sizes,
        learning_rate=float(learning_rate),
        weight_decay=float(weight_decay),
        epochs=int(epochs),
        batch_size=int(batch_size),
        seed=int(seed),
    )
    model = MLPRegressor(input_dim=x_train.shape[1], output_dim=y_train.shape[1], config=config)
    return fit_mlp_with_fixed_validation(x_train, y_train, x_val, y_val, config)


def default_catalog() -> List[Dict[str, object]]:
    return build_controller_catalog()
