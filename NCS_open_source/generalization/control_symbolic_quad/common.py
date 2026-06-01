import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.models.mlp import MLPConfig, MLPRegressor
from baseline.models.scaler import StandardScaler
from generalization_paths import artifact_dir, output_dir
from graph_baseline.graph.featurizer import build_vocab, featurize_expression_set


PACKAGE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = output_dir("control_symbolic_quad")
ARTIFACT_DIR = artifact_dir("control_symbolic_quad")

MASS = 1.0
IYY = 0.02
GRAVITY = 9.81
DT = 0.02
HORIZON = 5.0

N_SAMPLES_PER_CONTROLLER = 256
SPLIT_COUNTS = {"train": 192, "val": 32, "test": 32}

DELTA_T_MIN = -0.6 * MASS * GRAVITY
DELTA_T_MAX = 0.6 * MASS * GRAVITY
TAU_MIN = -0.15
TAU_MAX = 0.15

TRAINING_NUMERIC_FEATURES: Tuple[str, ...] = (
    "e_x",
    "e_z",
    "e_vx",
    "e_vz",
    "e_theta",
    "e_omega",
    "e_ix",
    "e_iz",
    "e_x_preview",
    "e_z_preview",
    "a_ref_x",
    "a_ref_z",
    "x_norm",
    "z_norm",
)
TARGET_FEATURES: Tuple[str, ...] = ("delta_t", "tau")

PLOT_CONTROLLER_IDS: Tuple[str, ...] = (
    "quad_ctrl_000",
    "quad_ctrl_011",
    "quad_ctrl_022",
    "quad_ctrl_033",
    "quad_ctrl_044",
    "quad_ctrl_055",
    "quad_ctrl_066",
    "quad_ctrl_099",
)


@dataclass
class ControllerLaw:
    name: str
    family: str
    expression: str


@dataclass
class ControllerSpec:
    controller_id: str
    thrust_name: str
    thrust_family: str
    thrust_expression: str
    pitch_name: str
    pitch_family: str
    pitch_expression: str

    @property
    def expression_set(self) -> List[str]:
        return [self.thrust_expression, self.pitch_expression]


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def clip_delta_t(value: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
    return np.clip(value, DELTA_T_MIN, DELTA_T_MAX)


def clip_tau(value: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
    return np.clip(value, TAU_MIN, TAU_MAX)


def build_thrust_laws() -> List[ControllerLaw]:
    return [
        ControllerLaw("thrust_p", "vertical_p", "-e_z"),
        ControllerLaw("thrust_pd", "vertical_pd", "-(e_z + e_vz)"),
        ControllerLaw("thrust_pi", "vertical_pi", "-(e_z + e_iz)"),
        ControllerLaw("thrust_preview_pd", "vertical_preview", "-(e_z_preview + e_vz)"),
        ControllerLaw("thrust_tanh_pd", "vertical_nonlinear", "-tanh(e_z + e_vz)"),
        ControllerLaw("thrust_norm_pd", "vertical_normalized", "-(z_norm + e_vz)"),
        ControllerLaw("thrust_ff", "vertical_feedforward", "-(e_z + a_ref_z)"),
        ControllerLaw("thrust_gain_shaped", "vertical_gainshaped", "-(e_z * (1 + abs(e_vz)))"),
        ControllerLaw("thrust_cubic_pd", "vertical_cubic", "-((e_z**3) + e_vz)"),
        ControllerLaw("thrust_preview_ff", "vertical_preview_ff", "-tanh(e_z_preview + a_ref_z)"),
    ]


def build_pitch_laws() -> List[ControllerLaw]:
    return [
        ControllerLaw("pitch_p", "pitch_p", "-e_x"),
        ControllerLaw("pitch_pd", "pitch_pd", "-(e_x + e_vx)"),
        ControllerLaw("pitch_p_theta", "pitch_state", "-(e_x + e_theta)"),
        ControllerLaw("pitch_preview_state", "pitch_preview", "-(e_x_preview + e_theta + e_omega)"),
        ControllerLaw("pitch_tanh_pd", "pitch_nonlinear", "-tanh(e_x + e_vx)"),
        ControllerLaw("pitch_norm_theta", "pitch_normalized", "-(x_norm + e_theta)"),
        ControllerLaw("pitch_ff", "pitch_feedforward", "-(e_x + a_ref_x)"),
        ControllerLaw("pitch_gain_shaped", "pitch_gainshaped", "-(e_x * (1 + abs(e_vx)))"),
        ControllerLaw("pitch_pd_theta", "pitch_pd_state", "-(e_x + e_vx + e_theta)"),
        ControllerLaw("pitch_preview_ff", "pitch_preview_ff", "-tanh(e_x_preview + e_theta + a_ref_x)"),
    ]


def build_controller_catalog() -> List[ControllerSpec]:
    thrust_laws = build_thrust_laws()
    pitch_laws = build_pitch_laws()
    catalog: List[ControllerSpec] = []
    idx = 0
    for thrust in thrust_laws:
        for pitch in pitch_laws:
            catalog.append(
                ControllerSpec(
                    controller_id=f"quad_ctrl_{idx:03d}",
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
        raise RuntimeError(f"Expected 100 controllers, got {len(catalog)}")
    return catalog


def write_controller_catalog(path: Path, catalog: Sequence[ControllerSpec]) -> None:
    ensure_dirs()
    with path.open("w", encoding="utf-8") as handle:
        for spec in catalog:
            handle.write(json.dumps(asdict(spec), ensure_ascii=True) + "\n")


def load_controller_catalog(path: Union[str, Path]) -> List[ControllerSpec]:
    specs: List[ControllerSpec] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            specs.append(ControllerSpec(**json.loads(line)))
    return specs


def _smooth_switch(t: float, t0: float, width: float = 0.25) -> Tuple[float, float, float]:
    u = math.tanh((t - t0) / max(width, 1e-6))
    value = 0.5 * (1.0 + u)
    deriv = 0.5 * (1.0 - u * u) / max(width, 1e-6)
    second = -(u * (1.0 - u * u)) / max(width * width, 1e-6)
    return value, deriv, second


def make_reference_params(kind: str, episode_idx: int, rng: np.random.Generator) -> Dict[str, float]:
    base_z = 1.0 + 0.1 * float(rng.uniform(-1.0, 1.0))
    params: Dict[str, float] = {"base_z": base_z}
    if kind == "hover":
        params["x_target"] = float(rng.uniform(-0.3, 0.3))
    elif kind == "x_step":
        params["amp_x"] = float(rng.uniform(0.8, 1.5)) * (-1.0 if episode_idx % 2 else 1.0)
        params["step_t"] = float(rng.uniform(0.7, 1.4))
        params["width"] = float(rng.uniform(0.18, 0.32))
    elif kind == "z_step":
        params["amp_z"] = float(rng.uniform(0.4, 0.9))
        params["step_t"] = float(rng.uniform(0.7, 1.4))
        params["width"] = float(rng.uniform(0.18, 0.32))
    elif kind == "sin_tracking":
        params["amp_x"] = float(rng.uniform(0.5, 1.0))
        params["amp_z"] = float(rng.uniform(0.2, 0.5))
        params["freq_x"] = float(rng.uniform(0.7, 1.4))
        params["freq_z"] = float(rng.uniform(0.4, 0.8))
        params["phase_z"] = float(rng.uniform(-0.5, 0.5))
    else:
        raise ValueError(f"Unknown reference kind: {kind}")
    return params


def reference_at(kind: str, t: float, params: Dict[str, float]) -> Dict[str, float]:
    base_z = float(params.get("base_z", 1.0))
    if kind == "hover":
        x_ref = float(params.get("x_target", 0.0))
        z_ref = base_z
        vx_ref = vz_ref = a_ref_x = a_ref_z = 0.0
    elif kind == "x_step":
        amp = float(params.get("amp_x", 1.0))
        step_t = float(params.get("step_t", 1.0))
        width = float(params.get("width", 0.25))
        s, ds, d2s = _smooth_switch(t, step_t, width)
        x_ref = amp * s
        z_ref = base_z
        vx_ref = amp * ds
        vz_ref = 0.0
        a_ref_x = amp * d2s
        a_ref_z = 0.0
    elif kind == "z_step":
        amp = float(params.get("amp_z", 0.6))
        step_t = float(params.get("step_t", 1.0))
        width = float(params.get("width", 0.25))
        s, ds, d2s = _smooth_switch(t, step_t, width)
        x_ref = 0.0
        z_ref = base_z + amp * s
        vx_ref = 0.0
        vz_ref = amp * ds
        a_ref_x = 0.0
        a_ref_z = amp * d2s
    elif kind == "sin_tracking":
        amp_x = float(params.get("amp_x", 0.8))
        amp_z = float(params.get("amp_z", 0.3))
        freq_x = float(params.get("freq_x", 1.0))
        freq_z = float(params.get("freq_z", 0.5))
        phase_z = float(params.get("phase_z", 0.0))
        x_ref = amp_x * math.sin(freq_x * t)
        z_ref = base_z + amp_z * math.sin(freq_z * t + phase_z)
        vx_ref = amp_x * freq_x * math.cos(freq_x * t)
        vz_ref = amp_z * freq_z * math.cos(freq_z * t + phase_z)
        a_ref_x = -amp_x * freq_x * freq_x * math.sin(freq_x * t)
        a_ref_z = -amp_z * freq_z * freq_z * math.sin(freq_z * t + phase_z)
    else:
        raise ValueError(f"Unknown reference kind: {kind}")
    return {
        "x_ref": x_ref,
        "z_ref": z_ref,
        "vx_ref": vx_ref,
        "vz_ref": vz_ref,
        "a_ref_x": a_ref_x,
        "a_ref_z": a_ref_z,
    }


def teacher_outer_loop_targets(
    e_x: float,
    e_z: float,
    e_vx: float,
    e_vz: float,
    e_ix: float,
    e_iz: float,
    a_ref_x: float,
    a_ref_z: float,
) -> Dict[str, float]:
    ax_des = a_ref_x - 2.4 * e_x - 1.6 * e_vx - 0.12 * e_ix
    az_des = a_ref_z - 3.0 * e_z - 2.0 * e_vz - 0.15 * e_iz
    theta_ref = float(np.clip(math.atan2(-ax_des, GRAVITY + az_des), -0.75, 0.75))
    thrust = MASS * math.sqrt(ax_des * ax_des + (GRAVITY + az_des) * (GRAVITY + az_des))
    delta_t = float(clip_delta_t(thrust - MASS * GRAVITY))
    return {"ax_des": ax_des, "az_des": az_des, "theta_ref": theta_ref, "delta_t": delta_t}


def evaluate_expression(expression: str, feature_env: Dict[str, Union[np.ndarray, float]]) -> Union[np.ndarray, float]:
    safe_globals = {"__builtins__": {}}
    safe_locals = dict(feature_env)
    safe_locals["tanh"] = np.tanh
    safe_locals["abs"] = np.abs
    return eval(expression, safe_globals, safe_locals)


def controller_outputs(
    spec: ControllerSpec,
    feature_env: Dict[str, Union[np.ndarray, float]],
) -> Tuple[Union[np.ndarray, float], Union[np.ndarray, float]]:
    delta_t = evaluate_expression(spec.thrust_expression, feature_env)
    tau = evaluate_expression(spec.pitch_expression, feature_env)
    return clip_delta_t(delta_t), clip_tau(tau)


def step_planar_quad(
    state: np.ndarray,
    delta_t: float,
    tau: float,
    dt: float = DT,
) -> np.ndarray:
    x, z, theta, vx, vz, omega = [float(v) for v in state]
    thrust = MASS * GRAVITY + float(clip_delta_t(delta_t))
    tau = float(clip_tau(tau))

    x_dot = vx
    z_dot = vz
    theta_dot = omega
    vx_dot = -(thrust / MASS) * math.sin(theta)
    vz_dot = (thrust / MASS) * math.cos(theta) - GRAVITY
    omega_dot = tau / IYY

    next_state = np.array(
        [
            x + dt * x_dot,
            z + dt * z_dot,
            theta + dt * theta_dot,
            vx + dt * vx_dot,
            vz + dt * vz_dot,
            omega + dt * omega_dot,
        ],
        dtype=float,
    )
    next_state[2] = float(np.clip(next_state[2], -1.2, 1.2))
    next_state[3] = float(np.clip(next_state[3], -6.0, 6.0))
    next_state[4] = float(np.clip(next_state[4], -6.0, 6.0))
    next_state[5] = float(np.clip(next_state[5], -8.0, 8.0))
    return next_state


def initial_state_for_episode(kind: str, params: Dict[str, float], rng: np.random.Generator) -> np.ndarray:
    ref0 = reference_at(kind, 0.0, params)
    return np.array(
        [
            ref0["x_ref"] + float(rng.uniform(-0.35, 0.35)),
            ref0["z_ref"] + float(rng.uniform(-0.25, 0.25)),
            float(rng.uniform(-0.12, 0.12)),
            ref0["vx_ref"] + float(rng.uniform(-0.5, 0.5)),
            ref0["vz_ref"] + float(rng.uniform(-0.4, 0.4)),
            float(rng.uniform(-0.8, 0.8)),
        ],
        dtype=float,
    )


def feature_row_from_state(
    state: np.ndarray,
    ref: Dict[str, float],
    e_ix: float,
    e_iz: float,
    theta_ref: float,
    omega_ref: float,
) -> Dict[str, float]:
    x, z, theta, vx, vz, omega = [float(v) for v in state]
    e_x = x - float(ref["x_ref"])
    e_z = z - float(ref["z_ref"])
    e_vx = vx - float(ref["vx_ref"])
    e_vz = vz - float(ref["vz_ref"])
    e_theta = theta - float(theta_ref)
    e_omega = omega - float(omega_ref)
    e_x_preview = e_x + 0.5 * e_vx
    e_z_preview = e_z + 0.5 * e_vz
    x_norm = e_x / (1.0 + abs(float(ref["vx_ref"])))
    z_norm = e_z / (1.0 + abs(float(ref["vz_ref"])))
    row = {
        "x": x,
        "z": z,
        "theta": theta,
        "vx": vx,
        "vz": vz,
        "omega": omega,
        "x_ref": float(ref["x_ref"]),
        "z_ref": float(ref["z_ref"]),
        "vx_ref": float(ref["vx_ref"]),
        "vz_ref": float(ref["vz_ref"]),
        "a_ref_x": float(ref["a_ref_x"]),
        "a_ref_z": float(ref["a_ref_z"]),
        "theta_ref": float(theta_ref),
        "omega_ref": float(omega_ref),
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
        "x_norm": x_norm,
        "z_norm": z_norm,
    }
    return row


def generate_state_pool(
    episodes_per_traj: int = 8,
    seed: int = 0,
) -> List[Dict[str, float]]:
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    state_id = 0
    t_grid = np.arange(0.0, HORIZON + 1e-9, DT)
    ref_kinds = ("hover", "x_step", "z_step", "sin_tracking")

    for kind in ref_kinds:
        for episode_idx in range(episodes_per_traj):
            params = make_reference_params(kind, episode_idx, rng)
            state = initial_state_for_episode(kind, params, rng)
            e_ix = 0.0
            e_iz = 0.0
            prev_theta_ref = 0.0
            for step_idx, t in enumerate(t_grid):
                ref = reference_at(kind, float(t), params)
                e_x = float(state[0] - ref["x_ref"])
                e_z = float(state[1] - ref["z_ref"])
                e_vx = float(state[3] - ref["vx_ref"])
                e_vz = float(state[4] - ref["vz_ref"])
                targets = teacher_outer_loop_targets(e_x, e_z, e_vx, e_vz, e_ix, e_iz, ref["a_ref_x"], ref["a_ref_z"])
                theta_ref = float(targets["theta_ref"])
                omega_ref = 0.0 if step_idx == 0 else (theta_ref - prev_theta_ref) / DT
                feature_row = feature_row_from_state(state, ref, e_ix, e_iz, theta_ref, omega_ref)
                tau_teacher = float(clip_tau(-2.8 * feature_row["e_theta"] - 0.9 * feature_row["e_omega"]))
                row: Dict[str, object] = dict(feature_row)
                row.update(
                    {
                        "state_id": state_id,
                        "traj_kind": kind,
                        "episode_id": episode_idx,
                        "t": float(t),
                        "teacher_delta_t": float(targets["delta_t"]),
                        "teacher_tau": tau_teacher,
                    }
                )
                rows.append(row)  # type: ignore[arg-type]
                state_id += 1
                state = step_planar_quad(state, float(targets["delta_t"]), tau_teacher, DT)
                prev_theta_ref = theta_ref
                e_ix += e_x * DT
                e_iz += e_z * DT
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_csv_rows(path: Union[str, Path]) -> List[Dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_dataset_rows(path: Union[str, Path]) -> List[Dict[str, object]]:
    rows = load_csv_rows(path)
    numeric_keys = set(TRAINING_NUMERIC_FEATURES) | set(TARGET_FEATURES) | {
        "state_id",
        "sample_idx",
        "x",
        "z",
        "theta",
        "vx",
        "vz",
        "omega",
        "x_ref",
        "z_ref",
        "vx_ref",
        "vz_ref",
        "theta_ref",
        "omega_ref",
    }
    parsed: List[Dict[str, object]] = []
    for row in rows:
        parsed_row: Dict[str, object] = {}
        for key, value in row.items():
            if key in numeric_keys:
                try:
                    parsed_row[key] = float(value)
                except Exception:
                    parsed_row[key] = float("nan")
            else:
                parsed_row[key] = value
        parsed.append(parsed_row)
    return parsed


def save_json(path: Union[str, Path], payload: Dict[str, object]) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def load_json(path: Union[str, Path]) -> Dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_ast_feature_map(catalog: Sequence[ControllerSpec]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    expressions: List[str] = []
    for spec in catalog:
        expressions.extend(spec.expression_set)
    vocab = build_vocab(expressions)
    feature_map: Dict[str, np.ndarray] = {}
    for spec in catalog:
        feature_map[spec.controller_id] = featurize_expression_set(spec.expression_set, vocab)
    return vocab, feature_map


def row_feature_env(row: Dict[str, object]) -> Dict[str, float]:
    return {name: float(row[name]) for name in TRAINING_NUMERIC_FEATURES}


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
            grads_w: List[np.ndarray] = [np.zeros_like(w) for w in model.weights]
            grads_b: List[np.ndarray] = [np.zeros_like(b) for b in model.biases]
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


def save_baseline_model(
    path: Path,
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
        "numeric_features": list(TRAINING_NUMERIC_FEATURES),
        "target_features": list(TARGET_FEATURES),
        "controller_ids": list(controller_ids),
    }
    if vocab is not None:
        payload["vocab"] = list(vocab)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def load_baseline_model(path: Union[str, Path]) -> Dict[str, object]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "model_kind": str(data["model_kind"]),
        "mlp": MLPRegressor.from_dict(data["mlp"]),
        "numeric_scaler": StandardScaler.from_dict(data["numeric_scaler"]),
        "target_scaler": StandardScaler.from_dict(data["target_scaler"]),
        "numeric_features": list(data["numeric_features"]),
        "target_features": list(data["target_features"]),
        "controller_ids": list(data["controller_ids"]),
        "vocab": list(data.get("vocab", [])),
    }


def get_split_masks(rows: Sequence[Dict[str, object]]) -> Dict[str, np.ndarray]:
    split_arr = np.array([str(row["split"]) for row in rows], dtype=object)
    return {
        "train": split_arr == "train",
        "val": split_arr == "val",
        "test": split_arr == "test",
    }


def build_numeric_matrix(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.array([[float(row[name]) for name in TRAINING_NUMERIC_FEATURES] for row in rows], dtype=float)


def build_target_matrix(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.array([[float(row[name]) for name in TARGET_FEATURES] for row in rows], dtype=float)


def controller_id_array(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.array([str(row["controller_id"]) for row in rows], dtype=object)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err * err, axis=0))
    target_std = np.std(y_true, axis=0)
    target_std = np.where(target_std > 1e-12, target_std, 1.0)
    return {
        "mae_delta_t": float(mae[0]),
        "rmse_delta_t": float(rmse[0]),
        "rmae_delta_t": float(mae[0] / target_std[0]),
        "mae_tau": float(mae[1]),
        "rmse_tau": float(rmse[1]),
        "rmae_tau": float(mae[1] / target_std[1]),
    }


def predict_from_model(
    model_payload: Dict[str, object],
    rows: Sequence[Dict[str, object]],
    catalog: Sequence[ControllerSpec],
) -> np.ndarray:
    numeric = build_numeric_matrix(rows)
    numeric_scaler: StandardScaler = model_payload["numeric_scaler"]  # type: ignore[assignment]
    x_num = numeric_scaler.transform(numeric)
    controller_ids = controller_id_array(rows)
    order = list(model_payload["controller_ids"])  # type: ignore[arg-type]

    if str(model_payload["model_kind"]) == "id_mlp":
        index = {cid: i for i, cid in enumerate(order)}
        one_hot = np.zeros((len(rows), len(order)), dtype=float)
        for row_idx, controller_id in enumerate(controller_ids):
            one_hot[row_idx, index[str(controller_id)]] = 1.0
        x = np.hstack([x_num, one_hot])
    else:
        vocab = list(model_payload["vocab"])  # type: ignore[arg-type]
        spec_map = {spec.controller_id: spec for spec in catalog}
        ast_matrix = np.zeros((len(rows), len(vocab) + 8), dtype=float)
        for row_idx, controller_id in enumerate(controller_ids):
            spec = spec_map[str(controller_id)]
            ast_matrix[row_idx] = featurize_expression_set(spec.expression_set, vocab)
        x = np.hstack([x_num, ast_matrix])

    mlp: MLPRegressor = model_payload["mlp"]  # type: ignore[assignment]
    target_scaler: StandardScaler = model_payload["target_scaler"]  # type: ignore[assignment]
    return target_scaler.inverse_transform(mlp.predict(x))

