import csv
import json
import math
import pickle
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.models.mlp import MLPConfig, MLPRegressor
from baseline.models.scaler import StandardScaler
from generalization_paths import artifact_dir, dataset_dir, output_dir
from graph_baseline.graph.featurizer import build_vocab, featurize_expression, featurize_expression_set


PACKAGE_DIR = Path(__file__).resolve().parent
DATASET_DIR = dataset_dir("low_dimensional")
OUTPUT_DIR = output_dir("low_dimensional")
ARTIFACT_DIR = artifact_dir("low_dimensional")

SURROGATE_RUNS_CSV = DATASET_DIR / "control_surrogate_runs.csv"
SURROGATE_SCENARIOS_JSONL = DATASET_DIR / "control_scenarios.jsonl"
SURROGATE_CATALOG_JSONL = DATASET_DIR / "controller_catalog.jsonl"
SURROGATE_DATASET_SUMMARY_JSON = DATASET_DIR / "control_surrogate_dataset_summary.json"
SURROGATE_METRICS_JSON = OUTPUT_DIR / "control_surrogate_metrics.json"
SURROGATE_TOPK_CSV = OUTPUT_DIR / "control_surrogate_top10.csv"
SURROGATE_TRAINING_SUMMARY_JSON = OUTPUT_DIR / "control_surrogate_training_summary.json"
SURROGATE_ID_MODEL = ARTIFACT_DIR / "control_surrogate_id_mlp.json"
SURROGATE_AST_MODEL = ARTIFACT_DIR / "control_surrogate_ast_mlp.json"
SURROGATE_DELTA_MODEL = ARTIFACT_DIR / "control_surrogate_ast_delta_forest.pkl"
SURROGATE_GRAPH_MODEL = ARTIFACT_DIR / "control_surrogate_ast_graph_physics.json"
PRED_SCATTER_OBJECTIVE_PNG = OUTPUT_DIR / "control_pred_scatter_objective.png"
PER_FAMILY_OBJECTIVE_MAE_PNG = OUTPUT_DIR / "control_per_family_objective_mae.png"
SEGMENT_PROFILE_EXAMPLES_PNG = OUTPUT_DIR / "control_segment_profile_examples.png"

DT = 0.02
HORIZON = 5.0
U_MAX = 4.0
BACKBONE_KP = 2.4
BACKBONE_KD = 1.6
BACKBONE_KI = 0.25
RESIDUAL_SCALE = 0.9

SCENARIO_SPLIT_COUNTS = {"train": 48, "val": 8, "test": 8}
SCENARIO_KINDS = ("hold", "step", "doublet", "ramp", "sine")
NOISE_LEVELS = ("low", "medium", "high")
NOISE_LEVEL_CONFIG: Dict[str, Dict[str, float]] = {
    "low": {"sensor_scale": 0.7, "disturbance_scale": 0.75, "init_scale": 0.8},
    "medium": {"sensor_scale": 1.0, "disturbance_scale": 1.0, "init_scale": 1.0},
    "high": {"sensor_scale": 1.35, "disturbance_scale": 1.2, "init_scale": 1.2},
}
SEGMENT_COUNT = 10
BASELINE_MONTE_CARLO_ROLLOUTS = 3
FAIL_PENALTY = 1e6
FAILED_FINAL_POS_ERR = 6.0
FAILED_MEAN_POS_ERR = 6.0
FAILED_MEAN_VEL_ERR = 4.0
FAILED_CONTROL_EFFORT = 8.0
FAILED_SEGMENT_ERR = 6.0

SURROGATE_NUMERIC_FEATURES: Tuple[str, ...] = (
    "traj_hold",
    "traj_step",
    "traj_doublet",
    "traj_ramp",
    "traj_sine",
    "noise_low",
    "noise_medium",
    "noise_high",
    "noise_scale",
    "disturbance_scale",
    "init_scale",
    "x_target",
    "amp",
    "step_t",
    "step_t2",
    "width",
    "slope",
    "freq",
    "phase",
    "noise_x_std",
    "noise_v_std",
    "disturbance",
    "drag",
    "init_x",
    "init_v",
)
GLOBAL_TARGET_FEATURES: Tuple[str, ...] = (
    "final_pos_err",
    "mean_pos_err",
    "mean_vel_err",
    "control_effort",
)
SEGMENT_TARGET_FEATURES: Tuple[str, ...] = tuple(f"seg_pos_err_{idx:02d}" for idx in range(SEGMENT_COUNT))
SURROGATE_TARGET_FEATURES: Tuple[str, ...] = GLOBAL_TARGET_FEATURES + SEGMENT_TARGET_FEATURES
OBJECTIVE_WEIGHTS: Dict[str, float] = {
    "final_pos_err": 0.4,
    "mean_pos_err": 0.25,
    "mean_vel_err": 0.25,
    "control_effort": 0.1,
}
SURROGATE_NUMERIC_KEYS = set(SURROGATE_NUMERIC_FEATURES) | set(SURROGATE_TARGET_FEATURES) | {"objective", "scenario_local_idx", "failed"}


@dataclass
class ControllerLaw:
    name: str
    family: str
    expression: str


@dataclass
class ControllerSpec:
    controller_id: str
    primary_name: str
    primary_family: str
    primary_expression: str
    shaping_name: str
    shaping_family: str
    shaping_expression: str

    @property
    def expression_set(self) -> List[str]:
        return [self.primary_expression, self.shaping_expression]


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


def write_controller_catalog(path: Union[str, Path], catalog: Sequence[ControllerSpec]) -> None:
    rows = [asdict(spec) for spec in catalog]
    write_jsonl(path, rows)


def load_controller_catalog(path: Union[str, Path]) -> List[ControllerSpec]:
    return [ControllerSpec(**row) for row in load_jsonl(path)]


def build_primary_laws() -> List[ControllerLaw]:
    return [
        ControllerLaw("p_only", "primary_p", "-e_x"),
        ControllerLaw("pd_basic", "primary_pd", "-(e_x + e_v)"),
        ControllerLaw("preview_pd", "primary_preview", "-(e_x_preview + e_v)"),
        ControllerLaw("tanh_pd", "primary_tanh", "-tanh(e_x + e_v)"),
        ControllerLaw("norm_pd", "primary_normalized", "-(x_norm + e_v)"),
        ControllerLaw("pi_like", "primary_integral", "-(e_x + e_i)"),
        ControllerLaw("mix_pd", "primary_mix", "-(e_x_mix + e_v)"),
        ControllerLaw("cmd_mix", "primary_command", "-(e_x + a_cmd_norm)"),
        ControllerLaw("base_mix", "primary_backbone", "-(e_x + u_base_norm)"),
        ControllerLaw("slope_norm", "primary_slope", "-(x_norm + tracking_slope)"),
    ]


def build_shaping_laws() -> List[ControllerLaw]:
    return [
        ControllerLaw("zero", "shape_zero", "0.0"),
        ControllerLaw("vel_bias", "shape_velocity", "-0.5 * e_v"),
        ControllerLaw("norm_vel", "shape_norm_vel", "-0.5 * v_norm"),
        ControllerLaw("aref_ff", "shape_aref", "-0.5 * a_ref"),
        ControllerLaw("cross_ev", "shape_cross", "-0.5 * cross_ev"),
        ControllerLaw("int_mix", "shape_integral", "-0.5 * int_mix"),
        ControllerLaw("jerk_ff", "shape_jerk", "-0.5 * jerk_ref_norm"),
        ControllerLaw("cross_tanh", "shape_cross_tanh", "-0.5 * tanh(cross_ev)"),
        ControllerLaw("cmd_norm", "shape_command", "-0.5 * (a_cmd_norm + v_norm)"),
        ControllerLaw("mix_tanh", "shape_mix_tanh", "-0.5 * tanh(e_x_mix + jerk_ref_norm)"),
    ]


def build_controller_catalog() -> List[ControllerSpec]:
    catalog: List[ControllerSpec] = []
    idx = 0
    for primary in build_primary_laws():
        for shaping in build_shaping_laws():
            catalog.append(
                ControllerSpec(
                    controller_id=f"ctrl_richer_{idx:03d}",
                    primary_name=primary.name,
                    primary_family=primary.family,
                    primary_expression=primary.expression,
                    shaping_name=shaping.name,
                    shaping_family=shaping.family,
                    shaping_expression=shaping.expression,
                )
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


def _split_local_index(local_idx: int, split_counts: Optional[Dict[str, int]] = None) -> int:
    counts = dict(split_counts or SCENARIO_SPLIT_COUNTS)
    train_cut = int(counts["train"])
    val_cut = train_cut + int(counts["val"])
    if local_idx < train_cut:
        return int(local_idx)
    if local_idx < val_cut:
        return int(local_idx - train_cut)
    return int(local_idx - val_cut)


def _noise_level(local_idx: int, split_counts: Optional[Dict[str, int]] = None) -> str:
    split_local = _split_local_index(local_idx, split_counts=split_counts)
    return str(NOISE_LEVELS[split_local % len(NOISE_LEVELS)])


def make_surrogate_scenario(
    kind: str,
    local_idx: int,
    rng: np.random.Generator,
    split_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    split = _scenario_split(local_idx, split_counts=split_counts)
    noise_level = _noise_level(local_idx, split_counts=split_counts)
    noise_cfg = NOISE_LEVEL_CONFIG[noise_level]
    row: Dict[str, object] = {
        "traj_kind": kind,
        "scenario_local_idx": int(local_idx),
        "split": split,
        "noise_level": noise_level,
        "noise_low": 1.0 if noise_level == "low" else 0.0,
        "noise_medium": 1.0 if noise_level == "medium" else 0.0,
        "noise_high": 1.0 if noise_level == "high" else 0.0,
        "noise_scale": float(noise_cfg["sensor_scale"]),
        "disturbance_scale": float(noise_cfg["disturbance_scale"]),
        "init_scale": float(noise_cfg["init_scale"]),
        "x_target": 0.0,
        "amp": 0.0,
        "step_t": 0.0,
        "step_t2": 0.0,
        "width": 0.0,
        "slope": 0.0,
        "freq": 0.0,
        "phase": 0.0,
        "noise_x_std": float(rng.uniform(0.0025, 0.0070) * noise_cfg["sensor_scale"]),
        "noise_v_std": float(rng.uniform(0.0045, 0.0170) * noise_cfg["sensor_scale"]),
        "disturbance": float(rng.uniform(-0.18, 0.18) * noise_cfg["disturbance_scale"]),
        "drag": float(rng.uniform(0.08, 0.20)),
        "init_x": float(rng.uniform(-0.20, 0.20) * noise_cfg["init_scale"]),
        "init_v": float(rng.uniform(-0.20, 0.20) * noise_cfg["init_scale"]),
    }
    if kind == "hold":
        row["x_target"] = float(rng.uniform(-0.4, 0.4))
    elif kind == "step":
        row["amp"] = float(rng.uniform(0.5, 1.2)) * (-1.0 if local_idx % 2 else 1.0)
        row["step_t"] = float(rng.uniform(0.8, 1.4))
        row["width"] = float(rng.uniform(0.20, 0.40))
    elif kind == "doublet":
        row["amp"] = float(rng.uniform(0.35, 0.95)) * (-1.0 if local_idx % 2 else 1.0)
        row["step_t"] = float(rng.uniform(0.7, 1.2))
        row["step_t2"] = float(row["step_t"] + rng.uniform(0.9, 1.6))
        row["width"] = float(rng.uniform(0.18, 0.35))
    elif kind == "ramp":
        row["slope"] = float(rng.uniform(0.08, 0.25)) * (-1.0 if local_idx % 2 else 1.0)
    elif kind == "sine":
        row["amp"] = float(rng.uniform(0.35, 0.85))
        row["freq"] = float(rng.uniform(0.6, 1.3))
        row["phase"] = float(rng.uniform(-0.5, 0.5))
    else:
        raise ValueError(f"Unknown trajectory kind: {kind}")
    return row


def build_surrogate_scenarios(seed: int = 0, split_counts: Optional[Dict[str, int]] = None) -> List[Dict[str, object]]:
    counts = dict(split_counts or SCENARIO_SPLIT_COUNTS)
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []
    scenario_index = 0
    for kind in SCENARIO_KINDS:
        for local_idx in range(int(sum(counts.values()))):
            row = make_surrogate_scenario(kind, local_idx, rng, split_counts=counts)
            row["scenario_id"] = f"control_scn_{scenario_index:03d}"
            row["traj_hold"] = 1.0 if kind == "hold" else 0.0
            row["traj_step"] = 1.0 if kind == "step" else 0.0
            row["traj_doublet"] = 1.0 if kind == "doublet" else 0.0
            row["traj_ramp"] = 1.0 if kind == "ramp" else 0.0
            row["traj_sine"] = 1.0 if kind == "sine" else 0.0
            rows.append(row)
            scenario_index += 1
    return rows


def _smooth_switch(t: float, t0: float, width: float) -> Tuple[float, float, float]:
    u = math.tanh((t - t0) / max(width, 1e-6))
    value = 0.5 * (1.0 + u)
    deriv = 0.5 * (1.0 - u * u) / max(width, 1e-6)
    second = -(u * (1.0 - u * u)) / max(width * width, 1e-6)
    return value, deriv, second


def reference_at_scenario(scenario: Dict[str, object], t: float) -> Dict[str, float]:
    kind = str(scenario["traj_kind"])
    if kind == "hold":
        return {"x_ref": float(scenario["x_target"]), "v_ref": 0.0, "a_ref": 0.0, "j_ref": 0.0}
    if kind == "step":
        s, ds, d2s = _smooth_switch(float(t), float(scenario["step_t"]), float(scenario["width"]))
        amp = float(scenario["amp"])
        return {"x_ref": amp * s, "v_ref": amp * ds, "a_ref": amp * d2s, "j_ref": 0.0}
    if kind == "doublet":
        s1, ds1, d2s1 = _smooth_switch(float(t), float(scenario["step_t"]), float(scenario["width"]))
        s2, ds2, d2s2 = _smooth_switch(float(t), float(scenario["step_t2"]), float(scenario["width"]))
        amp = float(scenario["amp"])
        return {
            "x_ref": amp * (s1 - s2),
            "v_ref": amp * (ds1 - ds2),
            "a_ref": amp * (d2s1 - d2s2),
            "j_ref": 0.0,
        }
    if kind == "ramp":
        slope = float(scenario["slope"])
        return {"x_ref": slope * t, "v_ref": slope, "a_ref": 0.0, "j_ref": 0.0}
    if kind == "sine":
        amp = float(scenario["amp"])
        freq = float(scenario["freq"])
        phase = float(scenario["phase"])
        return {
            "x_ref": amp * math.sin(freq * t + phase),
            "v_ref": amp * freq * math.cos(freq * t + phase),
            "a_ref": -amp * freq * freq * math.sin(freq * t + phase),
            "j_ref": -amp * freq * freq * freq * math.cos(freq * t + phase),
        }
    raise ValueError(f"Unknown trajectory kind: {kind}")


def evaluate_expression(expression: str, feature_env: Dict[str, Union[np.ndarray, float]]) -> Union[np.ndarray, float]:
    safe_globals = {"__builtins__": {}}
    safe_locals = dict(feature_env)
    safe_locals["tanh"] = np.tanh
    safe_locals["abs"] = np.abs
    return eval(expression, safe_globals, safe_locals)


def clip_control(value: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
    return np.clip(value, -U_MAX, U_MAX)


def controller_feature_env(
    measured_x: float,
    measured_v: float,
    e_i: float,
    ref: Dict[str, float],
    u_base: float,
) -> Dict[str, float]:
    e_x = float(measured_x - ref["x_ref"])
    e_v = float(measured_v - ref["v_ref"])
    e_x_preview = e_x + 0.5 * e_v
    a_cmd = float(ref["a_ref"] - BACKBONE_KP * e_x - BACKBONE_KD * e_v - BACKBONE_KI * e_i)
    return {
        "e_x": e_x,
        "e_v": e_v,
        "e_i": float(e_i),
        "e_x_preview": e_x_preview,
        "x_norm": e_x / (1.0 + abs(float(ref["v_ref"]))),
        "v_norm": e_v / (1.0 + abs(float(ref["a_ref"]))),
        "a_ref": float(ref["a_ref"]),
        "v_ref": float(ref["v_ref"]),
        "a_cmd_norm": a_cmd / (1.0 + abs(a_cmd)),
        "u_base_norm": float(u_base) / U_MAX,
        "cross_ev": e_x * e_v,
        "e_x_mix": e_x_preview + 0.25 * float(e_i),
        "tracking_slope": e_v / (1.0 + abs(float(ref["v_ref"]))),
        "int_mix": float(e_i) + float(u_base) / U_MAX,
        "jerk_ref_norm": float(ref["j_ref"]) / (1.0 + abs(float(ref["j_ref"]))),
    }


def compute_objective(metrics: Dict[str, float], failed: bool) -> float:
    if failed:
        return float(FAIL_PENALTY)
    total = 0.0
    for name, weight in OBJECTIVE_WEIGHTS.items():
        total += float(weight) * float(metrics[name])
    return float(total)


def simulate_controller_on_scenario(spec: ControllerSpec, scenario: Dict[str, object], seed: int) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    ref0 = reference_at_scenario(scenario, 0.0)
    x = float(ref0["x_ref"] + float(scenario["init_x"]))
    v = float(ref0["v_ref"] + float(scenario["init_v"]))
    e_i = 0.0
    pos_err_series: List[float] = []
    vel_err_series: List[float] = []
    effort_series: List[float] = []
    failed = False

    for t in np.arange(0.0, HORIZON + 1e-9, DT):
        ref = reference_at_scenario(scenario, float(t))
        measured_x = float(x + rng.normal(0.0, float(scenario["noise_x_std"])))
        measured_v = float(v + rng.normal(0.0, float(scenario["noise_v_std"])))
        e_x_measured = measured_x - float(ref["x_ref"])
        e_v_measured = measured_v - float(ref["v_ref"])
        u_base = float(
            clip_control(float(ref["a_ref"]) - BACKBONE_KP * e_x_measured - BACKBONE_KD * e_v_measured - BACKBONE_KI * e_i)
        )
        feature_env = controller_feature_env(measured_x, measured_v, e_i, ref, u_base)
        residual = float(evaluate_expression(spec.primary_expression, feature_env)) + float(
            evaluate_expression(spec.shaping_expression, feature_env)
        )
        u = float(clip_control(u_base + RESIDUAL_SCALE * residual))

        pos_err = abs(float(x - ref["x_ref"]))
        vel_err = abs(float(v - ref["v_ref"]))
        pos_err_series.append(pos_err)
        vel_err_series.append(vel_err)
        effort_series.append(abs(u) / U_MAX)

        if not np.isfinite(x) or not np.isfinite(v) or abs(x) > 8.0 or abs(v) > 8.0:
            failed = True
            break

        x_next = x + DT * v
        v_next = v + DT * (u - float(scenario["drag"]) * v + float(scenario["disturbance"]))
        e_i = float(np.clip(e_i + (x_next - ref["x_ref"]) * DT, -2.0, 2.0))
        x = float(x_next)
        v = float(v_next)

    row: Dict[str, object] = {
        "scenario_id": str(scenario["scenario_id"]),
        "traj_kind": str(scenario["traj_kind"]),
        "split": str(scenario["split"]),
        "noise_level": str(scenario["noise_level"]),
        "controller_id": spec.controller_id,
        "primary_name": spec.primary_name,
        "primary_family": spec.primary_family,
        "primary_expression": spec.primary_expression,
        "shaping_name": spec.shaping_name,
        "shaping_family": spec.shaping_family,
        "shaping_expression": spec.shaping_expression,
    }
    for name in SURROGATE_NUMERIC_FEATURES:
        row[name] = float(scenario[name])

    if failed or not pos_err_series:
        metrics = {
            "final_pos_err": FAILED_FINAL_POS_ERR,
            "mean_pos_err": FAILED_MEAN_POS_ERR,
            "mean_vel_err": FAILED_MEAN_VEL_ERR,
            "control_effort": FAILED_CONTROL_EFFORT,
        }
        segments = [FAILED_SEGMENT_ERR for _ in range(SEGMENT_COUNT)]
        failed_flag = 1.0
    else:
        pos_arr = np.array(pos_err_series, dtype=float)
        vel_arr = np.array(vel_err_series, dtype=float)
        effort_arr = np.array(effort_series, dtype=float)
        metrics = {
            "final_pos_err": float(pos_arr[-1]),
            "mean_pos_err": float(np.mean(pos_arr)),
            "mean_vel_err": float(np.mean(vel_arr)),
            "control_effort": float(np.sum(effort_arr) * DT),
        }
        bounds = np.linspace(0, len(pos_arr), SEGMENT_COUNT + 1, dtype=int)
        segments = []
        for seg_idx in range(SEGMENT_COUNT):
            lo = int(bounds[seg_idx])
            hi = int(bounds[seg_idx + 1])
            if hi <= lo:
                segments.append(float(pos_arr[min(lo, len(pos_arr) - 1)]))
            else:
                segments.append(float(np.mean(pos_arr[lo:hi])))
        failed_flag = 0.0

    for key, value in metrics.items():
        row[key] = float(value)
    for seg_idx, value in enumerate(segments):
        row[f"seg_pos_err_{seg_idx:02d}"] = float(value)
    row["failed"] = float(failed_flag)
    row["objective"] = compute_objective(metrics, bool(failed_flag > 0.5))
    return row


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


def build_ast_feature_map(catalog: Sequence[ControllerSpec]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    expressions: List[str] = []
    for spec in catalog:
        expressions.extend(spec.expression_set)
    vocab = build_vocab(expressions)
    feature_map: Dict[str, np.ndarray] = {}
    for spec in catalog:
        feature_map[spec.controller_id] = featurize_expression_set(spec.expression_set, vocab)
    return vocab, feature_map


def build_ordered_ast_feature_map(catalog: Sequence[ControllerSpec]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    expressions: List[str] = []
    for spec in catalog:
        expressions.extend([spec.primary_expression, spec.shaping_expression])
    vocab = build_vocab(expressions)
    feature_map: Dict[str, np.ndarray] = {}
    for spec in catalog:
        primary_feat = featurize_expression(spec.primary_expression, vocab)
        shaping_feat = featurize_expression(spec.shaping_expression, vocab)
        feature_map[spec.controller_id] = np.hstack(
            [primary_feat, shaping_feat, 0.5 * (primary_feat + shaping_feat), primary_feat - shaping_feat]
        )
    return vocab, feature_map


def baseline_controller() -> ControllerSpec:
    return ControllerSpec(
        controller_id="baseline_zero",
        primary_name="zero",
        primary_family="baseline_zero",
        primary_expression="0.0",
        shaping_name="zero",
        shaping_family="baseline_zero",
        shaping_expression="0.0",
    )


def controller_probe_envs() -> List[Dict[str, float]]:
    return [
        {
            "e_x": 0.0,
            "e_v": 0.0,
            "e_i": 0.0,
            "e_x_preview": 0.0,
            "x_norm": 0.0,
            "v_norm": 0.0,
            "a_ref": 0.0,
            "v_ref": 0.0,
            "a_cmd_norm": 0.0,
            "u_base_norm": 0.0,
            "cross_ev": 0.0,
            "e_x_mix": 0.0,
            "tracking_slope": 0.0,
            "int_mix": 0.0,
            "jerk_ref_norm": 0.0,
        },
        {
            "e_x": 1.0,
            "e_v": 0.0,
            "e_i": 0.0,
            "e_x_preview": 1.0,
            "x_norm": 0.6,
            "v_norm": 0.0,
            "a_ref": 0.0,
            "v_ref": 0.5,
            "a_cmd_norm": 0.4,
            "u_base_norm": 0.2,
            "cross_ev": 0.0,
            "e_x_mix": 1.0,
            "tracking_slope": 0.0,
            "int_mix": 0.2,
            "jerk_ref_norm": 0.0,
        },
        {
            "e_x": -1.0,
            "e_v": 0.0,
            "e_i": 0.0,
            "e_x_preview": -1.0,
            "x_norm": -0.6,
            "v_norm": 0.0,
            "a_ref": 0.0,
            "v_ref": 0.5,
            "a_cmd_norm": -0.4,
            "u_base_norm": -0.2,
            "cross_ev": 0.0,
            "e_x_mix": -1.0,
            "tracking_slope": 0.0,
            "int_mix": -0.2,
            "jerk_ref_norm": 0.0,
        },
        {
            "e_x": 0.8,
            "e_v": 0.6,
            "e_i": 0.2,
            "e_x_preview": 1.1,
            "x_norm": 0.5,
            "v_norm": 0.4,
            "a_ref": 0.3,
            "v_ref": 0.6,
            "a_cmd_norm": 0.6,
            "u_base_norm": 0.4,
            "cross_ev": 0.48,
            "e_x_mix": 0.85,
            "tracking_slope": 0.3,
            "int_mix": 0.6,
            "jerk_ref_norm": 0.1,
        },
        {
            "e_x": -0.8,
            "e_v": -0.6,
            "e_i": -0.2,
            "e_x_preview": -1.1,
            "x_norm": -0.5,
            "v_norm": -0.4,
            "a_ref": -0.3,
            "v_ref": -0.6,
            "a_cmd_norm": -0.6,
            "u_base_norm": -0.4,
            "cross_ev": 0.48,
            "e_x_mix": -0.85,
            "tracking_slope": -0.3,
            "int_mix": -0.6,
            "jerk_ref_norm": -0.1,
        },
        {
            "e_x": 0.4,
            "e_v": -0.7,
            "e_i": 0.9,
            "e_x_preview": 0.05,
            "x_norm": 0.2,
            "v_norm": -0.5,
            "a_ref": 0.1,
            "v_ref": 0.7,
            "a_cmd_norm": -0.2,
            "u_base_norm": 0.3,
            "cross_ev": -0.28,
            "e_x_mix": 0.275,
            "tracking_slope": -0.35,
            "int_mix": 1.2,
            "jerk_ref_norm": 0.7,
        },
    ]


def build_probe_feature_map(catalog: Sequence[ControllerSpec]) -> Dict[str, np.ndarray]:
    probe_envs = controller_probe_envs()
    feature_map: Dict[str, np.ndarray] = {}
    for spec in catalog:
        values: List[float] = []
        for env in probe_envs:
            values.append(float(evaluate_expression(spec.primary_expression, env)))
            values.append(float(evaluate_expression(spec.shaping_expression, env)))
        feature_map[spec.controller_id] = np.array(values, dtype=float)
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
    for scenario_idx, scenario_id in enumerate(sorted(scenario_rows.keys())):
        scenario = scenario_rows[scenario_id]
        aggregate = np.zeros(len(SURROGATE_TARGET_FEATURES), dtype=float)
        for rep in range(max(1, int(repeats))):
            seed = int(1234 + scenario_idx * 97 + rep * 7919)
            sim_row = simulate_controller_on_scenario(base_spec, scenario, seed=seed)
            aggregate += np.array([float(sim_row[name]) for name in SURROGATE_TARGET_FEATURES], dtype=float)
        baseline_map[scenario_id] = aggregate / max(1, int(repeats))
    return baseline_map


def build_delta_feature_matrix(
    rows: Sequence[Dict[str, object]],
    catalog: Sequence[ControllerSpec],
    baseline_map: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if baseline_map is None:
        baseline_map = build_baseline_target_map(rows)
    numeric = build_numeric_matrix(rows)
    baseline_targets = np.stack([baseline_map[str(row["scenario_id"])] for row in rows]).astype(float)
    _, ordered_ast_map = build_ordered_ast_feature_map(catalog)
    probe_map = build_probe_feature_map(catalog)
    ordered_ast = np.stack([ordered_ast_map[str(row["controller_id"])] for row in rows]).astype(float)
    probe = np.stack([probe_map[str(row["controller_id"])] for row in rows]).astype(float)
    x = np.hstack([numeric, baseline_targets[:, : len(GLOBAL_TARGET_FEATURES)], ordered_ast, probe])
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
    catalog: Sequence[ControllerSpec],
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
    target_log: bool,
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
        "target_log": bool(target_log),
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
        "target_log": bool(data.get("target_log", True)),
    }


def transform_targets_for_training(targets: np.ndarray, use_log: bool) -> np.ndarray:
    if not use_log:
        return np.asarray(targets, dtype=float)
    return np.log1p(np.maximum(np.asarray(targets, dtype=float), 0.0))


def inverse_transform_targets(targets: np.ndarray, use_log: bool) -> np.ndarray:
    if not use_log:
        return np.asarray(targets, dtype=float)
    return np.expm1(np.asarray(targets, dtype=float))


def predict_with_surrogate_model(
    model_payload: Dict[str, object],
    rows: Sequence[Dict[str, object]],
    catalog: Sequence[ControllerSpec],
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
        spec_map = {spec.controller_id: spec for spec in catalog}
        sample = featurize_expression_set(catalog[0].expression_set, vocab)
        ast = np.zeros((len(rows), len(sample)), dtype=float)
        for row_idx, controller_id in enumerate(controller_ids):
            ast[row_idx] = featurize_expression_set(spec_map[str(controller_id)].expression_set, vocab)
        x = np.hstack([x_num, ast])

    pred_scaled = model_payload["mlp"].predict(x)
    pred_targets = model_payload["target_scaler"].inverse_transform(pred_scaled)
    return inverse_transform_targets(pred_targets, bool(model_payload["target_log"]))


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
    by_noise_level: Dict[str, int] = {}
    failed = 0
    for row in rows:
        split = str(row["split"])
        kind = str(row["traj_kind"])
        noise_level = str(row.get("noise_level", ""))
        by_split[split] = by_split.get(split, 0) + 1
        by_kind[kind] = by_kind.get(kind, 0) + 1
        if noise_level:
            by_noise_level[noise_level] = by_noise_level.get(noise_level, 0) + 1
        if float(row["failed"]) >= 0.5:
            failed += 1
    return {
        "rows": len(rows),
        "rows_by_split": by_split,
        "rows_by_traj_kind": by_kind,
        "rows_by_noise_level": by_noise_level,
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


def train_surrogate_mlp(    x_train: np.ndarray,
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


def default_catalog() -> List[ControllerSpec]:
    return build_controller_catalog()


