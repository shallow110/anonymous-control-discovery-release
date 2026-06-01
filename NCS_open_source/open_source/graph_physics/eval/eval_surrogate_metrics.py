import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

OPEN_SOURCE_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = OPEN_SOURCE_ROOT.parent
for path in (str(PACKAGE_ROOT), str(OPEN_SOURCE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from project_paths import GRAPH_SURROGATE_METRICS, GRAPH_SURROGATE_MODEL, GUIDANCE_RUNS_100_CLEAN, GUIDANCE_STRUCTS_100
from common.utils.structs import build_guidance_expression_map, load_structs
from graph_physics.data.features import build_condition_matrix, build_param_matrix
from graph_physics.data.loader import OBJECTIVE_FIELDS, load_synthetic_rows, parse_training_rows
from graph_physics.gnn.attention import (
    ParamAttention,
    ParamAttentionConfig,
    StructuralAttention,
    StructuralAttentionConfig,
)
from graph_physics.gnn.surrogate_model import SurrogateModel
from graph_physics.graph.pb_hypergraph import build_guidance_graphs as build_pb_guidance
from graph_physics.utils.struct_features import build_struct_feature_batch, build_struct_feature_map


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate PB-hypergraph surrogate with held-out R2 metrics.")
    p.add_argument(
        "--model",
        type=str,
        default=str(GRAPH_SURROGATE_MODEL),
    )
    p.add_argument(
        "--runs_csv",
        type=str,
        default=str(GUIDANCE_RUNS_100_CLEAN),
    )
    p.add_argument(
        "--structs_jsonl",
        type=str,
        default=str(GUIDANCE_STRUCTS_100),
    )
    p.add_argument("--target_mode", type=str, default="global", choices=("full", "global"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument(
        "--out_json",
        type=str,
        default=str(GRAPH_SURROGATE_METRICS),
    )
    return p.parse_args()


def _metric_bundle(y_true: np.ndarray, y_pred: np.ndarray, target_names: List[str]) -> Dict[str, object]:
    err = y_pred - y_true
    ss_res = np.sum(err * err, axis=0)
    centered = y_true - np.mean(y_true, axis=0, keepdims=True)
    ss_tot = np.sum(centered * centered, axis=0)
    ss_tot = np.where(ss_tot > 1e-12, ss_tot, 1e-12)
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err * err, axis=0))
    r2 = 1.0 - (ss_res / ss_tot)
    per_target = {
        str(name): {"mae": float(mae[idx]), "rmse": float(rmse[idx]), "r2": float(r2[idx])}
        for idx, name in enumerate(target_names)
    }
    obj_count = min(len(OBJECTIVE_FIELDS), y_true.shape[1])
    obj_true = np.sum(y_true[:, :obj_count], axis=1)
    obj_pred = np.sum(y_pred[:, :obj_count], axis=1)
    obj_err = obj_pred - obj_true
    obj_ss_res = float(np.sum(obj_err * obj_err))
    obj_ss_tot = max(float(np.sum((obj_true - np.mean(obj_true)) ** 2)), 1e-12)
    return {
        "per_target": per_target,
        "objective_mae": float(np.mean(np.abs(obj_err))),
        "objective_rmse": float(np.sqrt(np.mean(obj_err * obj_err))),
        "objective_r2": float(1.0 - obj_ss_res / obj_ss_tot),
    }


def _build_unique_mapping(names: List[str], params_scaled: np.ndarray) -> Tuple[List[str], np.ndarray, np.ndarray]:
    key_to_index = {}
    unique_names: List[str] = []
    unique_params: List[np.ndarray] = []
    inverse = np.zeros(len(names), dtype=int)
    for row_idx, name in enumerate(names):
        param_key = tuple(float(v) for v in np.round(params_scaled[row_idx], 12))
        key = (str(name), param_key)
        unique_idx = key_to_index.get(key)
        if unique_idx is None:
            unique_idx = len(unique_names)
            key_to_index[key] = unique_idx
            unique_names.append(str(name))
            unique_params.append(np.array(param_key, dtype=float))
        inverse[row_idx] = unique_idx
    if unique_params:
        unique_params_arr = np.stack(unique_params, axis=0)
    else:
        unique_params_arr = np.zeros((0, params_scaled.shape[1]), dtype=float)
    return unique_names, unique_params_arr, inverse


def _apply_attention(
    model: SurrogateModel,
    embeddings: np.ndarray,
    mode: str,
    params_scaled: np.ndarray,
    struct_features: np.ndarray,
) -> np.ndarray:
    device = torch.device("cpu")
    emb_t = torch.tensor(embeddings, dtype=torch.float32, device=device)
    out_t = emb_t
    if mode in {"struct", "dual"}:
        attention = StructuralAttention(
            StructuralAttentionConfig(alpha=float(model.attention_alpha), temperature=float(model.attention_sigma))
        )
        feat_t = torch.tensor(struct_features, dtype=torch.float32, device=device)
        out_t, _ = attention.apply_torch(out_t, feat_t)
    if mode in {"param", "dual"}:
        attention = ParamAttention(ParamAttentionConfig(alpha=float(model.attention_alpha), sigma=float(model.attention_sigma)))
        feat_t = torch.tensor(params_scaled, dtype=torch.float32, device=device)
        out_t, _ = attention.apply_torch(out_t, feat_t)
    return out_t.detach().cpu().numpy()


def main() -> None:
    args = _parse_args()
    model = SurrogateModel.load(args.model)
    rows = load_synthetic_rows(args.runs_csv)
    data = parse_training_rows(rows)
    n = len(data["control_law_id"])
    rng = np.random.default_rng(int(args.seed))
    indices = np.arange(n)
    rng.shuffle(indices)
    split = int(n * (1.0 - float(args.val_split)))
    train_idx = indices[:split]
    val_idx = indices[split:]

    structs = load_structs(args.structs_jsonl)
    guidance_exprs = build_guidance_expression_map(structs)
    guidance_graphs = build_pb_guidance(guidance_exprs, model.vocab)

    eval_names = [str(data["control_law_id"][idx]) for idx in val_idx]
    att_mode = (model.attention_mode or "param").lower()
    if att_mode in {"struct", "dual"}:
        struct_dim = int(model.struct_dim) if int(model.struct_dim) > 0 else 512
        struct_map = build_struct_feature_map(
            guidance_exprs,
            dim=struct_dim,
            subtree_depth=int(model.struct_subtree_depth),
            path_depth=int(model.struct_path_depth),
        )
        struct_features = build_struct_feature_batch(eval_names, struct_map, struct_dim)
    else:
        struct_dim = 0
        struct_features = np.zeros((len(eval_names), 0), dtype=float)
    cond_parts = [build_condition_matrix(data)[val_idx], build_param_matrix(data)[val_idx]]
    if att_mode in {"struct", "dual"}:
        cond_parts.append(struct_features)
    cond_val = np.hstack(cond_parts)

    params = build_param_matrix(data)
    params_scaled = model.param_scaler.transform(params)
    eval_params = params_scaled[val_idx]
    unique_names, unique_params, inverse = _build_unique_mapping(eval_names, eval_params)
    embed_dim = int(model.gnn.config.embed_dim)
    gemb_unique = np.zeros((len(unique_names), embed_dim), dtype=float)
    for unique_idx, name in enumerate(unique_names):
        graph = guidance_graphs.get(str(name))
        if graph is None:
            continue
        gemb_unique[unique_idx] = model.gnn.forward_numpy(graph, phys_params=unique_params[unique_idx])
    if att_mode in {"struct", "dual"}:
        unique_struct = build_struct_feature_batch(unique_names, struct_map, struct_dim)
    else:
        unique_struct = np.zeros((len(unique_names), 0), dtype=float)
    gemb_unique = _apply_attention(model, gemb_unique, att_mode, unique_params, unique_struct)
    gemb_val = gemb_unique[inverse]

    preds_val = model.predict(cond_val, gemb_val)
    target_names = list(model.target_names)
    y_true = np.stack([data[name] for name in target_names], axis=1)
    metrics = {
        "model": str(Path(args.model)),
        "runs_csv": str(Path(args.runs_csv)),
        "target_names": target_names,
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "val": _metric_bundle(y_true[val_idx], preds_val, target_names),
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"Saved metrics to {out_path}")
    print(f"Val objective R2: {metrics['val']['objective_r2']:.6f}")


if __name__ == "__main__":
    main()
