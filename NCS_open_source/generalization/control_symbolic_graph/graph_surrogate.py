import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from baseline.models.scaler import StandardScaler
from graph_physics.gnn.encoder import GraphEncoder, GraphEncoderConfig
from graph_physics.gnn.mlp import MLPConfig, MLPRegressor
from graph_physics.graph.pb_hypergraph import (
    build_guidance_graphs as build_pb_guidance,
    build_vocab as build_pb_vocab,
)


ArrayBuilder = Callable[[Sequence[Dict[str, Any]]], np.ndarray]
CatalogIdFn = Callable[[Any], str]
CatalogExprFn = Callable[[Any], Sequence[str]]


@dataclass
class GraphTrainConfig:
    hidden_sizes: Tuple[int, ...] = (192, 192)
    epochs: int = 220
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0
    gnn_embed_dim: int = 48
    gnn_layers: int = 3
    gnn_learning_rate: float = 5e-4
    gnn_weight_decay: float = 1e-4
    gnn_grad_clip: float = 5.0
    patience: int = 45
    global_target_count: int = 4
    global_loss_weight: float = 2.0
    segment_loss_weight: float = 0.6
    clip_nonnegative: bool = True
    calibrator_trees: int = 120
    calibrator_min_leaf: int = 4
    calibrator_max_depth: int = 20
    calibrator_max_features: str = "sqrt"


def parse_hidden_sizes(value: str) -> Tuple[int, ...]:
    parts = [item.strip() for item in str(value).split(",") if item.strip()]
    return tuple(int(item) for item in parts) if parts else (192, 192)


def _build_guidance_maps(
    catalog: Sequence[Any],
    controller_id_fn: CatalogIdFn,
    expression_fn: CatalogExprFn,
) -> Tuple[Dict[str, List[str]], List[str], Dict[str, object]]:
    guidance_exprs: Dict[str, List[str]] = {}
    expressions: List[str] = []
    for spec in catalog:
        controller_id = str(controller_id_fn(spec))
        exprs = [str(expr) for expr in expression_fn(spec) if str(expr).strip()]
        guidance_exprs[controller_id] = exprs
        expressions.extend(exprs)
    vocab = build_pb_vocab(expressions)
    graphs = build_pb_guidance(guidance_exprs, vocab)
    return guidance_exprs, vocab, graphs


def _node_features(graph, param_scaled: np.ndarray, feat_dim: int) -> np.ndarray:
    num_nodes = len(graph.node_idx)
    feat = np.zeros((num_nodes, feat_dim), dtype=float)
    if feat_dim <= 0:
        return feat
    phys = graph.phys_nodes or {}
    if "N" in phys:
        feat[int(phys["N"]), 0] = float(param_scaled[0]) if len(param_scaled) > 0 else 0.0
    if "T" in phys and feat_dim > 1:
        feat[int(phys["T"]), 1] = float(param_scaled[1]) if len(param_scaled) > 1 else 0.0
    return feat


def _encode_batch(
    gnn: GraphEncoder,
    guidance_graphs: Dict[str, object],
    controller_ids: np.ndarray,
    params_scaled: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, object]]:
    controller_ids = np.array([str(controller_id) for controller_id in controller_ids], dtype=object)
    unique_keys: List[Tuple[str, Tuple[float, ...]]] = []
    key_to_idx: Dict[Tuple[str, Tuple[float, ...]], int] = {}
    inverse = np.zeros(len(controller_ids), dtype=int)
    for row_idx, controller_id in enumerate(controller_ids):
        param_key = tuple(float(v) for v in np.round(params_scaled[row_idx], 12))
        key = (str(controller_id), param_key)
        unique_idx = key_to_idx.get(key)
        if unique_idx is None:
            unique_idx = len(unique_keys)
            unique_keys.append(key)
            key_to_idx[key] = unique_idx
        inverse[row_idx] = unique_idx
    emb_unique = np.zeros((len(unique_keys), gnn.config.embed_dim), dtype=float)
    cache_list: List[Dict[str, object]] = []
    for unique_idx, (controller_id, param_key) in enumerate(unique_keys):
        graph = guidance_graphs.get(str(controller_id))
        if graph is None:
            cache_list.append({})
            continue
        feat = _node_features(graph, np.array(param_key, dtype=float), gnn.config.feat_dim)
        emb, cache = gnn.forward(graph, node_features=feat)
        emb_unique[unique_idx] = emb
        cache_list.append(cache)
    emb_batch = emb_unique[inverse]
    return emb_batch, {"unique_keys": unique_keys, "inverse": inverse, "cache_list": cache_list}


def _weighted_mse(pred: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    diff = pred - target
    return float(np.mean((diff * np.sqrt(weights[None, :])) ** 2))


def _evaluate_loss(
    gnn: GraphEncoder,
    mlp: MLPRegressor,
    guidance_graphs: Dict[str, object],
    x_numeric_scaled: np.ndarray,
    params_scaled: np.ndarray,
    controller_ids: np.ndarray,
    y_scaled: np.ndarray,
    indices: np.ndarray,
    loss_weights: np.ndarray,
) -> float:
    if len(indices) == 0:
        return float("inf")
    emb_batch, _ = _encode_batch(gnn, guidance_graphs, controller_ids[indices], params_scaled[indices])
    x = np.hstack([x_numeric_scaled[indices], emb_batch])
    pred = mlp.predict(x)
    return _weighted_mse(pred, y_scaled[indices], loss_weights)


def _target_loss_weights(target_dim: int, global_target_count: int, global_weight: float, segment_weight: float) -> np.ndarray:
    weights = np.full(target_dim, float(segment_weight), dtype=float)
    weights[: int(global_target_count)] = float(global_weight)
    return weights


def save_graph_surrogate_model(path: Path, payload: Dict[str, object]) -> None:
    data = dict(payload)
    calibrator = data.pop("calibrator", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    if calibrator is not None:
        calibrator_path = path.parent / f"{path.name}.cal.pkl"
        with calibrator_path.open("wb") as handle:
            pickle.dump(calibrator, handle, protocol=pickle.HIGHEST_PROTOCOL)
        data["calibrator_path"] = calibrator_path.name
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8")


def load_graph_surrogate_model(path: Path) -> Dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    calibrator = None
    calibrator_path = data.get("calibrator_path")
    cal_path = None
    if calibrator_path:
        cal_path = Path(calibrator_path)
        if not cal_path.is_absolute():
            cal_path = path.parent / cal_path
    if cal_path is not None and cal_path.exists():
        with cal_path.open("rb") as handle:
            calibrator = pickle.load(handle)
    return {
        "model_kind": str(data["model_kind"]),
        "gnn": GraphEncoder.from_dict(data["gnn"]),
        "mlp": MLPRegressor.from_dict(data["mlp"]),
        "numeric_scaler": StandardScaler.from_dict(data["numeric_scaler"]),
        "param_scaler": StandardScaler.from_dict(data["param_scaler"]),
        "target_scaler": StandardScaler.from_dict(data["target_scaler"]),
        "vocab": list(data["vocab"]),
        "target_names": list(data["target_names"]),
        "global_target_count": int(data["global_target_count"]),
        "loss_weights": np.array(data.get("loss_weights", []), dtype=float),
        "use_residual": bool(data.get("use_residual", True)),
        "clip_nonnegative": bool(data.get("clip_nonnegative", True)),
        "numeric_feature_dim": int(data.get("numeric_feature_dim", 0)),
        "param_feature_dim": int(data.get("param_feature_dim", 0)),
        "baseline_feature_dim": int(data.get("baseline_feature_dim", 0)),
        "config": dict(data.get("config", {})),
        "calibrator": calibrator,
    }


def train_graph_residual_surrogate(
    rows: Sequence[Dict[str, Any]],
    masks: Dict[str, np.ndarray],
    catalog: Sequence[Any],
    controller_id_fn: CatalogIdFn,
    expression_fn: CatalogExprFn,
    build_numeric_matrix: ArrayBuilder,
    build_target_matrix: ArrayBuilder,
    build_param_matrix: ArrayBuilder,
    baseline_targets: np.ndarray,
    out_model: Path,
    target_names: Sequence[str],
    config: GraphTrainConfig,
) -> Dict[str, object]:
    if len(rows) == 0:
        raise RuntimeError("No rows available for graph surrogate training.")

    _, vocab, guidance_graphs = _build_guidance_maps(catalog, controller_id_fn, expression_fn)
    controller_ids = np.array([str(row["controller_id"]) for row in rows], dtype=object)
    numeric = np.asarray(build_numeric_matrix(rows), dtype=float)
    params = np.asarray(build_param_matrix(rows), dtype=float)
    if params.ndim != 2:
        raise RuntimeError("Parameter matrix must be two-dimensional.")
    targets = np.asarray(build_target_matrix(rows), dtype=float)
    baseline_targets = np.asarray(baseline_targets, dtype=float)
    if baseline_targets.shape != targets.shape:
        raise RuntimeError("Baseline targets shape mismatch.")

    baseline_global = baseline_targets[:, : int(config.global_target_count)]
    x_numeric = np.hstack([numeric, baseline_global])
    y_delta = targets - baseline_targets

    train_mask = np.asarray(masks["train"], dtype=bool)
    val_mask = np.asarray(masks["val"], dtype=bool)
    test_mask = np.asarray(masks["test"], dtype=bool)

    numeric_scaler = StandardScaler().fit(x_numeric[train_mask])
    param_scaler = StandardScaler().fit(params[train_mask])
    target_scaler = StandardScaler().fit(y_delta[train_mask])

    x_numeric_scaled = numeric_scaler.transform(x_numeric)
    params_scaled = param_scaler.transform(params)
    y_scaled = target_scaler.transform(y_delta)

    gnn_cfg = GraphEncoderConfig(
        embed_dim=int(config.gnn_embed_dim),
        num_layers=int(config.gnn_layers),
        feat_dim=int(params.shape[1]),
    )
    gnn = GraphEncoder(vocab_size=len(vocab), config=gnn_cfg, seed=int(config.seed))
    mlp_cfg = MLPConfig(
        hidden_sizes=tuple(int(v) for v in config.hidden_sizes),
        learning_rate=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
        epochs=int(config.epochs),
        batch_size=int(config.batch_size),
        seed=int(config.seed),
    )
    mlp = MLPRegressor(
        input_dim=int(x_numeric_scaled.shape[1] + config.gnn_embed_dim),
        output_dim=int(y_scaled.shape[1]),
        config=mlp_cfg,
    )

    rng = np.random.default_rng(int(config.seed))
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    test_idx = np.flatnonzero(test_mask)
    loss_weights = _target_loss_weights(
        target_dim=int(y_scaled.shape[1]),
        global_target_count=int(config.global_target_count),
        global_weight=float(config.global_loss_weight),
        segment_weight=float(config.segment_loss_weight),
    )

    best_val = float("inf")
    best_state: Optional[Dict[str, object]] = None
    wait = 0

    for epoch in range(int(config.epochs)):
        perm = rng.permutation(train_idx)
        loss_sum = 0.0
        count = 0
        for start in range(0, len(perm), int(config.batch_size)):
            batch_idx = perm[start : start + int(config.batch_size)]
            emb_batch, cache_info = _encode_batch(gnn, guidance_graphs, controller_ids[batch_idx], params_scaled[batch_idx])
            x = np.hstack([x_numeric_scaled[batch_idx], emb_batch])
            pred, mlp_cache = mlp.forward(x)
            y_batch = y_scaled[batch_idx]
            batch_loss = _weighted_mse(pred, y_batch, loss_weights)
            loss_sum += batch_loss * len(batch_idx)
            count += len(batch_idx)

            grad_pred = 2.0 * (pred - y_batch) * loss_weights[None, :] / max(1, len(batch_idx))
            grad_input, grads_w, grads_b = mlp.backward(grad_pred, mlp_cache)
            mlp.step(grads_w, grads_b)

            grad_graph = grad_input[:, -gnn_cfg.embed_dim :]
            gnn_grads = gnn.init_grads()
            unique_keys = cache_info["unique_keys"]
            inverse = cache_info["inverse"]
            cache_list = cache_info["cache_list"]
            for unique_idx, (controller_id, _param_key) in enumerate(unique_keys):
                graph = guidance_graphs.get(str(controller_id))
                if graph is None:
                    continue
                grad_sum = np.sum(grad_graph[inverse == unique_idx], axis=0)
                grads = gnn.backward(graph, cache_list[unique_idx], grad_sum)
                gnn.add_grads(gnn_grads, grads)
            gnn.apply_gradients(
                gnn_grads,
                lr=float(config.gnn_learning_rate),
                weight_decay=float(config.gnn_weight_decay),
                grad_clip=float(config.gnn_grad_clip),
            )

        train_loss = loss_sum / max(1, count)
        val_loss = _evaluate_loss(
            gnn=gnn,
            mlp=mlp,
            guidance_graphs=guidance_graphs,
            x_numeric_scaled=x_numeric_scaled,
            params_scaled=params_scaled,
            controller_ids=controller_ids,
            y_scaled=y_scaled,
            indices=val_idx,
            loss_weights=loss_weights,
        )
        print(
            f"Epoch {epoch + 1}/{int(config.epochs)} | train_weighted_mse={train_loss:.6g} | "
            f"val_weighted_mse={val_loss:.6g}"
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                "gnn": gnn.to_dict(),
                "mlp": mlp.to_dict(),
            }
            wait = 0
        else:
            wait += 1
            if wait >= int(config.patience):
                print("Early stopping.")
                break

    if best_state is None:
        raise RuntimeError("Graph surrogate training failed to produce a model state.")

    gnn = GraphEncoder.from_dict(best_state["gnn"])
    mlp = MLPRegressor.from_dict(best_state["mlp"])
    emb_all, _ = _encode_batch(gnn, guidance_graphs, controller_ids, params_scaled)
    x_model = np.hstack([x_numeric_scaled, emb_all])
    pred_scaled = mlp.predict(x_model)
    pred_delta = target_scaler.inverse_transform(pred_scaled)
    calib_features = np.hstack([x_numeric, emb_all, pred_delta])
    calibrator = ExtraTreesRegressor(
        n_estimators=int(config.calibrator_trees),
        min_samples_leaf=int(config.calibrator_min_leaf),
        max_depth=int(config.calibrator_max_depth),
        max_features=config.calibrator_max_features,
        random_state=int(config.seed),
        n_jobs=-1,
    )
    calibrator.fit(calib_features[train_mask], (targets - baseline_targets - pred_delta)[train_mask])

    save_graph_surrogate_model(
        Path(out_model),
        {
            "model_kind": "ast_graph_physics_delta_mlp",
            "gnn": gnn.to_dict(),
            "mlp": mlp.to_dict(),
            "numeric_scaler": numeric_scaler.to_dict(),
            "param_scaler": param_scaler.to_dict(),
            "target_scaler": target_scaler.to_dict(),
            "vocab": list(vocab),
            "target_names": list(target_names),
            "global_target_count": int(config.global_target_count),
            "loss_weights": loss_weights.tolist(),
            "use_residual": True,
            "clip_nonnegative": bool(config.clip_nonnegative),
            "numeric_feature_dim": int(numeric.shape[1]),
            "param_feature_dim": int(params.shape[1]),
            "baseline_feature_dim": int(baseline_global.shape[1]),
            "config": {
                "hidden_sizes": list(config.hidden_sizes),
                "epochs": int(config.epochs),
                "batch_size": int(config.batch_size),
                "learning_rate": float(config.learning_rate),
                "weight_decay": float(config.weight_decay),
                "seed": int(config.seed),
                "gnn_embed_dim": int(config.gnn_embed_dim),
                "gnn_layers": int(config.gnn_layers),
                "gnn_learning_rate": float(config.gnn_learning_rate),
                "gnn_weight_decay": float(config.gnn_weight_decay),
                "gnn_grad_clip": float(config.gnn_grad_clip),
                "patience": int(config.patience),
            },
            "calibrator": calibrator,
        },
    )

    return {
        "best_val_weighted_mse": float(best_val),
        "train_rows": int(train_mask.sum()),
        "val_rows": int(val_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "numeric_feature_dim": int(x_numeric.shape[1]),
        "graph_vocab_size": int(len(vocab)),
        "graph_embed_dim": int(config.gnn_embed_dim),
        "param_feature_dim": int(params.shape[1]),
        "calibrator_trees": int(config.calibrator_trees),
        "calibrator_min_leaf": int(config.calibrator_min_leaf),
        "calibrator_max_depth": int(config.calibrator_max_depth),
    }


def predict_graph_residual_surrogate(
    model_payload: Dict[str, object],
    rows: Sequence[Dict[str, Any]],
    catalog: Sequence[Any],
    controller_id_fn: CatalogIdFn,
    expression_fn: CatalogExprFn,
    build_numeric_matrix: ArrayBuilder,
    build_param_matrix: ArrayBuilder,
    baseline_targets: np.ndarray,
) -> np.ndarray:
    guidance_exprs: Dict[str, List[str]] = {}
    for spec in catalog:
        guidance_exprs[str(controller_id_fn(spec))] = [str(expr) for expr in expression_fn(spec) if str(expr).strip()]
    guidance_graphs = build_pb_guidance(guidance_exprs, list(model_payload["vocab"]))

    numeric = np.asarray(build_numeric_matrix(rows), dtype=float)
    params = np.asarray(build_param_matrix(rows), dtype=float)
    baseline_targets = np.asarray(baseline_targets, dtype=float)
    baseline_global = baseline_targets[:, : int(model_payload["global_target_count"])]
    x_numeric = np.hstack([numeric, baseline_global])
    x_numeric_scaled = model_payload["numeric_scaler"].transform(x_numeric)
    params_scaled = model_payload["param_scaler"].transform(params)
    controller_ids = np.array([str(row["controller_id"]) for row in rows], dtype=object)
    emb_batch, _ = _encode_batch(model_payload["gnn"], guidance_graphs, controller_ids, params_scaled)
    x = np.hstack([x_numeric_scaled, emb_batch])
    pred_scaled = model_payload["mlp"].predict(x)
    pred_delta = model_payload["target_scaler"].inverse_transform(pred_scaled)
    calibrator = model_payload.get("calibrator")
    if calibrator is not None:
        calib_features = np.hstack([x_numeric, emb_batch, pred_delta])
        pred_delta = pred_delta + np.asarray(calibrator.predict(calib_features), dtype=float)
    pred = pred_delta + baseline_targets
    if bool(model_payload.get("clip_nonnegative", True)):
        pred = np.maximum(pred, 0.0)
    return pred
