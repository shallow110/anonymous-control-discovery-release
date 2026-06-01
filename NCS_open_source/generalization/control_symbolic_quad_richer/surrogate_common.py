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
from graph_baseline.graph.featurizer import build_vocab, featurize_expression, featurize_expression_set

from control_symbolic_quad.common import (
    DT,
    HORIZON,
    DELTA_T_MAX,
    TAU_MAX,
    ControllerLaw,
    ControllerSpec,
    clip_delta_t,
    clip_tau,
    evaluate_expression,
    fit_mlp_with_fixed_validation,
    step_planar_quad,
    teacher_outer_loop_targets,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DATASET_DIR = dataset_dir("planar_quadrotor")
OUTPUT_DIR = output_dir("planar_quadrotor")
ARTIFACT_DIR = artifact_dir("planar_quadrotor")

SURROGATE_RUNS_CSV = DATASET_DIR / "quad_surrogate_runs.csv"
SURROGATE_SCENARIOS_JSONL = DATASET_DIR / "quad_scenarios.jsonl"
SURROGATE_CATALOG_JSONL = DATASET_DIR / "controller_catalog.jsonl"
SURROGATE_DATASET_SUMMARY_JSON = DATASET_DIR / "quad_surrogate_dataset_summary.json"
SURROGATE_METRICS_JSON = OUTPUT_DIR / "quad_surrogate_metrics.json"
SURROGATE_TOPK_CSV = OUTPUT_DIR / "quad_surrogate_top10.csv"
SURROGATE_TRAINING_SUMMARY_JSON = OUTPUT_DIR / "quad_surrogate_training_summary.json"
SURROGATE_ID_MODEL = ARTIFACT_DIR / "quad_surrogate_id_mlp.json"
SURROGATE_AST_MODEL = ARTIFACT_DIR / "quad_surrogate_ast_mlp.json"
SURROGATE_DELTA_MODEL = ARTIFACT_DIR / "quad_surrogate_ast_delta_forest.pkl"
SURROGATE_GRAPH_MODEL = ARTIFACT_DIR / "quad_surrogate_ast_graph_physics.json"
PRED_SCATTER_OBJECTIVE_PNG = OUTPUT_DIR / "quad_pred_scatter_objective.png"
PER_FAMILY_OBJECTIVE_MAE_PNG = OUTPUT_DIR / "quad_per_family_objective_mae.png"
SEGMENT_PROFILE_EXAMPLES_PNG = OUTPUT_DIR / "quad_segment_profile_examples.png"

SCENARIO_SPLIT_COUNTS = {"train": 48, "val": 8, "test": 8}
SCENARIO_KINDS = ("hover", "x_step", "z_step", "diag_step", "sin_tracking")
NOISE_LEVELS = ("low", "medium", "high")
NOISE_LEVEL_CONFIG: Dict[str, Dict[str, float]] = {
    "low": {"sensor_scale": 0.7, "disturbance_scale": 0.75, "init_scale": 0.8},
    "medium": {"sensor_scale": 1.0, "disturbance_scale": 1.0, "init_scale": 1.0},
    "high": {"sensor_scale": 1.25, "disturbance_scale": 1.2, "init_scale": 1.15},
}
SEGMENT_COUNT = 10
BASELINE_MONTE_CARLO_ROLLOUTS = 3
FAIL_PENALTY = 1e6
FAILED_FINAL_POS_ERR = 5.0
FAILED_MEAN_POS_ERR = 5.0
FAILED_MEAN_THETA_ERR = 1.0
FAILED_CONTROL_EFFORT = 20.0
FAILED_SEGMENT_ERR = 5.0

THRUST_RESIDUAL_SCALE = 1.0
THETA_RESIDUAL_SCALE = 0.06
INNER_LOOP_K_THETA = 0.20
INNER_LOOP_K_OMEGA = 0.06
THETA_CMD_LIMIT = 0.45

SURROGATE_NUMERIC_FEATURES: Tuple[str, ...] = (
    "traj_hover",
    "traj_x_step",
    "traj_z_step",
    "traj_diag_step",
    "traj_sin_tracking",
    "noise_low",
    "noise_medium",
    "noise_high",
    "noise_scale",
    "disturbance_scale",
    "init_scale",
    "base_z",
    "x_target",
    "amp_x",
    "amp_z",
    "step_t",
    "width",
    "freq_x",
    "freq_z",
    "phase_z",
    "noise_pos_std",
    "noise_vel_std",
    "noise_theta_std",
    "dist_x",
    "dist_z",
    "init_x",
    "init_z",
    "init_theta",
    "init_vx",
    "init_vz",
    "init_omega",
)
GLOBAL_TARGET_FEATURES: Tuple[str, ...] = (
    "final_pos_err",
    "mean_pos_err",
    "mean_theta_err",
    "control_effort",
)
SEGMENT_TARGET_FEATURES: Tuple[str, ...] = tuple(f"seg_pos_err_{idx:02d}" for idx in range(SEGMENT_COUNT))
SURROGATE_TARGET_FEATURES: Tuple[str, ...] = GLOBAL_TARGET_FEATURES + SEGMENT_TARGET_FEATURES
OBJECTIVE_WEIGHTS: Dict[str, float] = {
    "final_pos_err": 0.4,
    "mean_pos_err": 0.25,
    "mean_theta_err": 0.25,
    "control_effort": 0.1,
}
SURROGATE_NUMERIC_KEYS = set(SURROGATE_NUMERIC_FEATURES) | set(SURROGATE_TARGET_FEATURES) | {
    "objective",
    "scenario_local_idx",
    "failed",
}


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
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_thrust_laws() -> List[ControllerLaw]:
    return [
        ControllerLaw("thrust_cmdmix", "vertical_cmdmix", "-(e_z + e_vz + az_cmd_norm)"),
        ControllerLaw("thrust_preview_rate", "vertical_preview_rate", "-(e_z_preview + z_rate_norm)"),
        ControllerLaw("thrust_tanh_cmd", "vertical_tanh_cmd", "-tanh(e_z + e_vz + az_cmd_norm)"),
        ControllerLaw("thrust_int_cmd", "vertical_integral_cmd", "-(z_norm + e_iz + az_cmd_norm)"),
        ControllerLaw("thrust_rate_tanh", "vertical_rate_tanh", "-(e_z + tanh(z_rate_norm + az_cmd_norm))"),
        ControllerLaw("thrust_mix_cross", "vertical_mix_cross", "-(e_z_mix + z_cross)"),
        ControllerLaw("thrust_preview_backbone", "vertical_preview_backbone", "-(e_z_preview + e_iz + delta_t_base_norm)"),
        ControllerLaw("thrust_mix_tanh", "vertical_mix_tanh", "-tanh(e_z_mix + z_rate_norm)"),
        ControllerLaw("thrust_norm_backbone", "vertical_norm_backbone", "-(z_norm + delta_t_base_norm + az_cmd_norm)"),
        ControllerLaw("thrust_cross_pd", "vertical_cross_pd", "-(e_z + e_vz + z_cross)"),
    ]


def build_pitch_laws() -> List[ControllerLaw]:
    return [
        ControllerLaw("pitch_cmdmix", "pitch_cmdmix", "-(e_x + e_vx + theta_ref_norm)"),
        ControllerLaw("pitch_preview_ref", "pitch_preview_ref", "-(e_x_preview + e_theta + omega_ref_norm)"),
        ControllerLaw("pitch_tanh_cmd", "pitch_tanh_cmd", "-tanh(e_x + e_vx + ax_cmd_norm)"),
        ControllerLaw("pitch_norm_att", "pitch_norm_att", "-(x_norm + e_theta + theta_ref_norm)"),
        ControllerLaw("pitch_rate_tanh", "pitch_rate_tanh", "-(e_x + tanh(x_rate_norm + ax_cmd_norm))"),
        ControllerLaw("pitch_mix_omega", "pitch_mix_omega", "-(e_x_mix + e_omega + theta_ref_norm)"),
        ControllerLaw("pitch_preview_cross", "pitch_preview_cross", "-(e_x_preview + x_cross + e_theta)"),
        ControllerLaw("pitch_mix_tanh", "pitch_mix_tanh", "-tanh(e_x_mix + e_theta + omega_norm)"),
        ControllerLaw("pitch_norm_rate", "pitch_norm_rate", "-(x_norm + x_rate_norm + theta_ref_norm)"),
        ControllerLaw("pitch_cross_state", "pitch_cross_state", "-(e_x + e_vx + theta_cross)"),
    ]


def build_controller_catalog() -> List[ControllerSpec]:
    catalog: List[ControllerSpec] = []
    idx = 0
    for thrust in build_thrust_laws():
        for pitch in build_pitch_laws():
            catalog.append(
                ControllerSpec(
                    controller_id=f"quad_richer_ctrl_{idx:03d}",
                    thrust_name=thrust.name,
                    thrust_family=thrust.family,
                    thrust_expression=thrust.expression,
                    pitch_name=pitch.name,
                    pitch_family=pitch.family,
                    pitch_expression=pitch.expression,
                )
            )
            idx += 1
    if len(catalog) != 100:
        raise RuntimeError(f"Expected 100 richer controllers, got {len(catalog)}")
    return catalog


def write_controller_catalog(path: Union[str, Path], catalog: Sequence[ControllerSpec]) -> None:
    rows: List[Dict[str, object]] = []
    for spec in catalog:
        rows.append(
            {
                "controller_id": spec.controller_id,
                "thrust_name": spec.thrust_name,
                "thrust_family": spec.thrust_family,
                "thrust_expression": spec.thrust_expression,
                "pitch_name": spec.pitch_name,
                "pitch_family": spec.pitch_family,
                "pitch_expression": spec.pitch_expression,
            }
        )
    write_jsonl(path, rows)


def load_controller_catalog(path: Union[str, Path]) -> List[ControllerSpec]:
    rows = load_jsonl(path)
    return [ControllerSpec(**row) for row in rows]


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
        "base_z": 1.0 + float(rng.uniform(-0.05, 0.05)),
        "x_target": 0.0,
        "amp_x": 0.0,
        "amp_z": 0.0,
        "step_t": 0.0,
        "width": 0.0,
        "freq_x": 0.0,
        "freq_z": 0.0,
        "phase_z": 0.0,
        "noise_pos_std": float(rng.uniform(0.0020, 0.0070) * noise_cfg["sensor_scale"]),
        "noise_vel_std": float(rng.uniform(0.0035, 0.0130) * noise_cfg["sensor_scale"]),
        "noise_theta_std": float(rng.uniform(0.0010, 0.0038) * noise_cfg["sensor_scale"]),
        "dist_x": float(rng.uniform(-0.035, 0.035) * noise_cfg["disturbance_scale"]),
        "dist_z": float(rng.uniform(-0.035, 0.035) * noise_cfg["disturbance_scale"]),
        "init_x": float(rng.uniform(-0.10, 0.10) * noise_cfg["init_scale"]),
        "init_z": float(rng.uniform(-0.08, 0.08) * noise_cfg["init_scale"]),
        "init_theta": float(rng.uniform(-0.035, 0.035) * noise_cfg["init_scale"]),
        "init_vx": float(rng.uniform(-0.08, 0.08) * noise_cfg["init_scale"]),
        "init_vz": float(rng.uniform(-0.08, 0.08) * noise_cfg["init_scale"]),
        "init_omega": float(rng.uniform(-0.12, 0.12) * noise_cfg["init_scale"]),
    }
    if kind == "hover":
        row["x_target"] = float(rng.uniform(-0.2, 0.2))
    elif kind == "x_step":
        row["amp_x"] = float(rng.uniform(0.35, 0.8)) * (-1.0 if local_idx % 2 else 1.0)
        row["step_t"] = float(rng.uniform(0.9, 1.6))
        row["width"] = float(rng.uniform(0.25, 0.40))
    elif kind == "z_step":
        row["amp_z"] = float(rng.uniform(0.20, 0.45))
        row["step_t"] = float(rng.uniform(0.9, 1.6))
        row["width"] = float(rng.uniform(0.25, 0.40))
    elif kind == "diag_step":
        row["amp_x"] = float(rng.uniform(0.22, 0.55)) * (-1.0 if local_idx % 2 else 1.0)
        row["amp_z"] = float(rng.uniform(0.12, 0.30))
        row["step_t"] = float(rng.uniform(0.9, 1.6))
        row["width"] = float(rng.uniform(0.25, 0.40))
    elif kind == "sin_tracking":
        row["amp_x"] = float(rng.uniform(0.18, 0.45))
        row["amp_z"] = float(rng.uniform(0.08, 0.22))
        row["freq_x"] = float(rng.uniform(0.35, 0.75))
        row["freq_z"] = float(rng.uniform(0.25, 0.55))
        row["phase_z"] = float(rng.uniform(-0.4, 0.4))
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
            row["scenario_id"] = f"quad_richer_scn_{scenario_index:03d}"
            row["traj_hover"] = 1.0 if kind == "hover" else 0.0
            row["traj_x_step"] = 1.0 if kind == "x_step" else 0.0
            row["traj_z_step"] = 1.0 if kind == "z_step" else 0.0
            row["traj_diag_step"] = 1.0 if kind == "diag_step" else 0.0
            row["traj_sin_tracking"] = 1.0 if kind == "sin_tracking" else 0.0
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
    base_z = float(scenario["base_z"])
    if kind == "hover":
        return {"x_ref": float(scenario["x_target"]), "z_ref": base_z, "vx_ref": 0.0, "vz_ref": 0.0, "a_ref_x": 0.0, "a_ref_z": 0.0}
    if kind == "x_step":
        s, ds, d2s = _smooth_switch(float(t), float(scenario["step_t"]), float(scenario["width"]))
        amp_x = float(scenario["amp_x"])
        return {"x_ref": amp_x * s, "z_ref": base_z, "vx_ref": amp_x * ds, "vz_ref": 0.0, "a_ref_x": amp_x * d2s, "a_ref_z": 0.0}
    if kind == "z_step":
        s, ds, d2s = _smooth_switch(float(t), float(scenario["step_t"]), float(scenario["width"]))
        amp_z = float(scenario["amp_z"])
        return {"x_ref": 0.0, "z_ref": base_z + amp_z * s, "vx_ref": 0.0, "vz_ref": amp_z * ds, "a_ref_x": 0.0, "a_ref_z": amp_z * d2s}
    if kind == "diag_step":
        s, ds, d2s = _smooth_switch(float(t), float(scenario["step_t"]), float(scenario["width"]))
        amp_x = float(scenario["amp_x"])
        amp_z = float(scenario["amp_z"])
        return {
            "x_ref": amp_x * s,
            "z_ref": base_z + amp_z * s,
            "vx_ref": amp_x * ds,
            "vz_ref": amp_z * ds,
            "a_ref_x": amp_x * d2s,
            "a_ref_z": amp_z * d2s,
        }
    if kind == "sin_tracking":
        amp_x = float(scenario["amp_x"])
        amp_z = float(scenario["amp_z"])
        freq_x = float(scenario["freq_x"])
        freq_z = float(scenario["freq_z"])
        phase_z = float(scenario["phase_z"])
        return {
            "x_ref": amp_x * math.sin(freq_x * t),
            "z_ref": base_z + amp_z * math.sin(freq_z * t + phase_z),
            "vx_ref": amp_x * freq_x * math.cos(freq_x * t),
            "vz_ref": amp_z * freq_z * math.cos(freq_z * t + phase_z),
            "a_ref_x": -amp_x * freq_x * freq_x * math.sin(freq_x * t),
            "a_ref_z": -amp_z * freq_z * freq_z * math.sin(freq_z * t + phase_z),
        }
    raise ValueError(f"Unknown trajectory kind: {kind}")


def controller_feature_env(
    measured_state: np.ndarray,
    ref: Dict[str, float],
    e_ix: float,
    e_iz: float,
    theta_ref: float,
    omega_ref: float,
    ax_cmd: float,
    az_cmd: float,
    delta_t_base: float,
) -> Dict[str, float]:
    x, z, theta, vx, vz, omega = [float(v) for v in measured_state]
    e_x = x - float(ref["x_ref"])
    e_z = z - float(ref["z_ref"])
    e_vx = vx - float(ref["vx_ref"])
    e_vz = vz - float(ref["vz_ref"])
    e_theta = theta - float(theta_ref)
    e_omega = omega - float(omega_ref)
    e_x_preview = e_x + 0.5 * e_vx
    e_z_preview = e_z + 0.5 * e_vz
    delta_t_base_norm = float(delta_t_base) / max(1e-9, abs(float(DELTA_T_MAX)))
    return {
        "e_x": e_x,
        "e_z": e_z,
        "e_vx": e_vx,
        "e_vz": e_vz,
        "e_theta": e_theta,
        "e_omega": e_omega,
        "e_ix": float(e_ix),
        "e_iz": float(e_iz),
        "e_x_preview": e_x_preview,
        "e_z_preview": e_z_preview,
        "a_ref_x": float(ref["a_ref_x"]),
        "a_ref_z": float(ref["a_ref_z"]),
        "x_norm": e_x / (1.0 + abs(float(ref["vx_ref"]))),
        "z_norm": e_z / (1.0 + abs(float(ref["vz_ref"]))),
        "ax_cmd_norm": float(ax_cmd) / (1.0 + abs(float(ax_cmd))),
        "az_cmd_norm": float(az_cmd) / (1.0 + abs(float(az_cmd))),
        "delta_t_base_norm": delta_t_base_norm,
        "theta_ref_norm": float(theta_ref) / max(1e-9, THETA_CMD_LIMIT),
        "omega_ref_norm": float(omega_ref) / (1.0 + abs(float(omega_ref))),
        "x_rate_norm": e_vx / (1.0 + abs(float(ref["a_ref_x"]))),
        "z_rate_norm": e_vz / (1.0 + abs(float(ref["a_ref_z"]))),
        "x_cross": e_x * e_vx,
        "z_cross": e_z * e_vz,
        "theta_cross": e_theta * e_omega,
        "e_x_mix": e_x_preview + e_theta,
        "e_z_mix": e_z_preview + delta_t_base_norm,
        "omega_norm": e_omega / (1.0 + abs(float(omega_ref))),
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
    state = np.array(
        [
            float(ref0["x_ref"]) + float(scenario["init_x"]),
            float(ref0["z_ref"]) + float(scenario["init_z"]),
            float(scenario["init_theta"]),
            float(ref0["vx_ref"]) + float(scenario["init_vx"]),
            float(ref0["vz_ref"]) + float(scenario["init_vz"]),
            float(scenario["init_omega"]),
        ],
        dtype=float,
    )
    pos_err_series: List[float] = []
    theta_err_series: List[float] = []
    effort_series: List[float] = []
    e_ix = 0.0
    e_iz = 0.0
    prev_theta_ref = 0.0
    failed = False

    for step_idx, t in enumerate(np.arange(0.0, HORIZON + 1e-9, DT)):
        ref = reference_at_scenario(scenario, float(t))
        e_x = float(state[0] - ref["x_ref"])
        e_z = float(state[1] - ref["z_ref"])
        e_vx = float(state[3] - ref["vx_ref"])
        e_vz = float(state[4] - ref["vz_ref"])
        backbone = teacher_outer_loop_targets(e_x, e_z, e_vx, e_vz, e_ix, e_iz, ref["a_ref_x"], ref["a_ref_z"])
        theta_ref = float(backbone["theta_ref"])
        omega_ref = 0.0 if step_idx == 0 else (theta_ref - prev_theta_ref) / DT

        measured = state.copy()
        measured[0] += float(rng.normal(0.0, float(scenario["noise_pos_std"])))
        measured[1] += float(rng.normal(0.0, float(scenario["noise_pos_std"])))
        measured[2] += float(rng.normal(0.0, float(scenario["noise_theta_std"])))
        measured[3] += float(rng.normal(0.0, float(scenario["noise_vel_std"])))
        measured[4] += float(rng.normal(0.0, float(scenario["noise_vel_std"])))
        measured[5] += float(rng.normal(0.0, 2.0 * float(scenario["noise_theta_std"])))

        env = controller_feature_env(
            measured,
            ref,
            e_ix,
            e_iz,
            theta_ref,
            omega_ref,
            float(backbone["ax_des"]),
            float(backbone["az_des"]),
            float(backbone["delta_t"]),
        )
        delta_t = float(
            clip_delta_t(
                float(backbone["delta_t"]) + THRUST_RESIDUAL_SCALE * float(evaluate_expression(spec.thrust_expression, env))
            )
        )
        theta_cmd = float(
            np.clip(
                theta_ref + THETA_RESIDUAL_SCALE * float(evaluate_expression(spec.pitch_expression, env)),
                -THETA_CMD_LIMIT,
                THETA_CMD_LIMIT,
            )
        )
        tau = float(clip_tau(-INNER_LOOP_K_THETA * (float(state[2]) - theta_cmd) - INNER_LOOP_K_OMEGA * (float(state[5]) - omega_ref)))

        pos_err = math.sqrt(e_x * e_x + e_z * e_z)
        theta_err = abs(float(state[2]) - theta_ref)
        effort = (abs(delta_t) / max(1e-9, abs(float(DELTA_T_MAX)))) + (abs(tau) / max(1e-9, abs(float(TAU_MAX))))
        pos_err_series.append(float(pos_err))
        theta_err_series.append(float(theta_err))
        effort_series.append(float(effort))

        if (
            not np.isfinite(state).all()
            or abs(float(state[2])) > 1.15
            or abs(float(state[0])) > 8.0
            or float(state[1]) < -0.4
            or abs(float(state[3])) > 8.0
            or abs(float(state[4])) > 8.0
        ):
            failed = True
            break

        state = step_planar_quad(state, delta_t, tau, DT)
        state[3] += DT * float(scenario["dist_x"])
        state[4] += DT * float(scenario["dist_z"])
        e_ix = float(np.clip(e_ix + e_x * DT, -1.5, 1.5))
        e_iz = float(np.clip(e_iz + e_z * DT, -1.5, 1.5))
        prev_theta_ref = theta_ref

    row: Dict[str, object] = {
        "scenario_id": str(scenario["scenario_id"]),
        "traj_kind": str(scenario["traj_kind"]),
        "split": str(scenario["split"]),
        "noise_level": str(scenario["noise_level"]),
        "controller_id": spec.controller_id,
        "thrust_name": spec.thrust_name,
        "thrust_family": spec.thrust_family,
        "thrust_expression": spec.thrust_expression,
        "pitch_name": spec.pitch_name,
        "pitch_family": spec.pitch_family,
        "pitch_expression": spec.pitch_expression,
    }
    for name in SURROGATE_NUMERIC_FEATURES:
        row[name] = float(scenario[name])

    if failed or not pos_err_series:
        metrics = {
            "final_pos_err": FAILED_FINAL_POS_ERR,
            "mean_pos_err": FAILED_MEAN_POS_ERR,
            "mean_theta_err": FAILED_MEAN_THETA_ERR,
            "control_effort": FAILED_CONTROL_EFFORT,
        }
        segments = [FAILED_SEGMENT_ERR for _ in range(SEGMENT_COUNT)]
        failed_flag = 1.0
    else:
        pos_arr = np.array(pos_err_series, dtype=float)
        theta_arr = np.array(theta_err_series, dtype=float)
        effort_arr = np.array(effort_series, dtype=float)
        metrics = {
            "final_pos_err": float(pos_arr[-1]),
            "mean_pos_err": float(np.mean(pos_arr)),
            "mean_theta_err": float(np.mean(theta_arr)),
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
    return {"train": split_arr == "train", "val": split_arr == "val", "test": split_arr == "test"}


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
        expressions.extend([spec.thrust_expression, spec.pitch_expression])
    vocab = build_vocab(expressions)
    feature_map: Dict[str, np.ndarray] = {}
    for spec in catalog:
        thrust_feat = featurize_expression(spec.thrust_expression, vocab)
        pitch_feat = featurize_expression(spec.pitch_expression, vocab)
        feature_map[spec.controller_id] = np.hstack(
            [thrust_feat, pitch_feat, 0.5 * (thrust_feat + pitch_feat), thrust_feat - pitch_feat]
        )
    return vocab, feature_map


def baseline_controller() -> ControllerSpec:
    return ControllerSpec(
        controller_id="baseline_zero",
        thrust_name="zero",
        thrust_family="baseline_zero",
        thrust_expression="0.0",
        pitch_name="zero",
        pitch_family="baseline_zero",
        pitch_expression="0.0",
    )


def controller_probe_envs() -> List[Dict[str, float]]:
    return [
        {
            "e_x": 0.0,
            "e_z": 0.0,
            "e_vx": 0.0,
            "e_vz": 0.0,
            "e_theta": 0.0,
            "e_omega": 0.0,
            "e_ix": 0.0,
            "e_iz": 0.0,
            "e_x_preview": 0.0,
            "e_z_preview": 0.0,
            "a_ref_x": 0.0,
            "a_ref_z": 0.0,
            "x_norm": 0.0,
            "z_norm": 0.0,
            "ax_cmd_norm": 0.0,
            "az_cmd_norm": 0.0,
            "delta_t_base_norm": 0.0,
            "theta_ref_norm": 0.0,
            "omega_ref_norm": 0.0,
            "x_rate_norm": 0.0,
            "z_rate_norm": 0.0,
            "x_cross": 0.0,
            "z_cross": 0.0,
            "theta_cross": 0.0,
            "e_x_mix": 0.0,
            "e_z_mix": 0.0,
            "omega_norm": 0.0,
        },
        {
            "e_x": 0.8,
            "e_z": 0.5,
            "e_vx": 0.4,
            "e_vz": -0.2,
            "e_theta": 0.15,
            "e_omega": -0.05,
            "e_ix": 0.3,
            "e_iz": 0.2,
            "e_x_preview": 1.0,
            "e_z_preview": 0.4,
            "a_ref_x": 0.3,
            "a_ref_z": -0.2,
            "x_norm": 0.45,
            "z_norm": 0.3,
            "ax_cmd_norm": 0.4,
            "az_cmd_norm": -0.25,
            "delta_t_base_norm": 0.35,
            "theta_ref_norm": 0.18,
            "omega_ref_norm": -0.08,
            "x_rate_norm": 0.25,
            "z_rate_norm": -0.18,
            "x_cross": 0.32,
            "z_cross": -0.10,
            "theta_cross": -0.0075,
            "e_x_mix": 1.15,
            "e_z_mix": 0.75,
            "omega_norm": -0.05,
        },
        {
            "e_x": -0.8,
            "e_z": -0.5,
            "e_vx": -0.4,
            "e_vz": 0.2,
            "e_theta": -0.15,
            "e_omega": 0.05,
            "e_ix": -0.3,
            "e_iz": -0.2,
            "e_x_preview": -1.0,
            "e_z_preview": -0.4,
            "a_ref_x": -0.3,
            "a_ref_z": 0.2,
            "x_norm": -0.45,
            "z_norm": -0.3,
            "ax_cmd_norm": -0.4,
            "az_cmd_norm": 0.25,
            "delta_t_base_norm": -0.35,
            "theta_ref_norm": -0.18,
            "omega_ref_norm": 0.08,
            "x_rate_norm": -0.25,
            "z_rate_norm": 0.18,
            "x_cross": 0.32,
            "z_cross": -0.10,
            "theta_cross": -0.0075,
            "e_x_mix": -1.15,
            "e_z_mix": -0.75,
            "omega_norm": 0.05,
        },
        {
            "e_x": 0.2,
            "e_z": -0.9,
            "e_vx": -0.5,
            "e_vz": 0.6,
            "e_theta": 0.3,
            "e_omega": 0.25,
            "e_ix": 0.1,
            "e_iz": -0.6,
            "e_x_preview": -0.05,
            "e_z_preview": -0.6,
            "a_ref_x": -0.15,
            "a_ref_z": 0.55,
            "x_norm": 0.1,
            "z_norm": -0.55,
            "ax_cmd_norm": -0.18,
            "az_cmd_norm": 0.45,
            "delta_t_base_norm": 0.55,
            "theta_ref_norm": 0.25,
            "omega_ref_norm": 0.22,
            "x_rate_norm": -0.35,
            "z_rate_norm": 0.38,
            "x_cross": -0.10,
            "z_cross": -0.54,
            "theta_cross": 0.075,
            "e_x_mix": 0.25,
            "e_z_mix": -0.05,
            "omega_norm": 0.18,
        },
        {
            "e_x": -0.2,
            "e_z": 0.9,
            "e_vx": 0.5,
            "e_vz": -0.6,
            "e_theta": -0.3,
            "e_omega": -0.25,
            "e_ix": -0.1,
            "e_iz": 0.6,
            "e_x_preview": 0.05,
            "e_z_preview": 0.6,
            "a_ref_x": 0.15,
            "a_ref_z": -0.55,
            "x_norm": -0.1,
            "z_norm": 0.55,
            "ax_cmd_norm": 0.18,
            "az_cmd_norm": -0.45,
            "delta_t_base_norm": -0.55,
            "theta_ref_norm": -0.25,
            "omega_ref_norm": -0.22,
            "x_rate_norm": 0.35,
            "z_rate_norm": -0.38,
            "x_cross": -0.10,
            "z_cross": -0.54,
            "theta_cross": 0.075,
            "e_x_mix": -0.25,
            "e_z_mix": 0.05,
            "omega_norm": -0.18,
        },
    ]


def build_probe_feature_map(catalog: Sequence[ControllerSpec]) -> Dict[str, np.ndarray]:
    probe_envs = controller_probe_envs()
    feature_map: Dict[str, np.ndarray] = {}
    for spec in catalog:
        values: List[float] = []
        for env in probe_envs:
            values.append(float(evaluate_expression(spec.thrust_expression, env)))
            values.append(float(evaluate_expression(spec.pitch_expression, env)))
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


def predict_with_surrogate_model(model_payload: Dict[str, object], rows: Sequence[Dict[str, object]], catalog: Sequence[ControllerSpec]) -> np.ndarray:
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
    out: Dict[str, object] = {
        "per_target": per_target,
        "objective_mae": float(np.mean(np.abs(objective_err))),
        "objective_rmse": float(np.sqrt(np.mean(objective_err * objective_err))),
        "objective_rmae": float(np.mean(np.abs(objective_err)) / max(float(np.std(objective_true)), 1e-12)),
        "objective_r2": float(1.0 - objective_ss_res / objective_ss_tot),
    }
    seg_slice = len(GLOBAL_TARGET_FEATURES)
    if y_true.shape[1] > seg_slice:
        seg_err = np.abs(err[:, seg_slice:])
        out["segment_mae_mean"] = float(np.mean(seg_err))
        out["segment_mae_by_index"] = {
            f"seg_{idx:02d}": float(np.mean(seg_err[:, idx])) for idx in range(seg_err.shape[1])
        }
    return out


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
    return fit_mlp_with_fixed_validation(x_train, y_train, x_val, y_val, config)


def default_catalog() -> List[ControllerSpec]:
    return build_controller_catalog()
