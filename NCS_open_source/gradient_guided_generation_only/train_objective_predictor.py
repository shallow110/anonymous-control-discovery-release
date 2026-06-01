import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OPEN_SOURCE_ROOT = ROOT / "open_source"
for path in (str(ROOT), str(OPEN_SOURCE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

try:
    import torch
    import torch.nn.functional as F
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from open_source.graph_physics_diffusion.hypergraph_denoiser import HypergraphDiffusionArtifact
from open_source.graph_physics_diffusion.paper_common import split_state_keys, state_to_expressions
from open_source.graph_physics.utils.struct_features import build_struct_feature_batch, build_struct_feature_map
from gradient_guided_generation_only.experiment_common import (
    TARGET_NAMES,
    TARGET_WEIGHTS,
    combine_target_components,
    load_experiment_dataset,
    save_json,
    target_components,
)
from gradient_guided_generation_only.predictor_models import SoftGraphPredictor, SoftGraphPredictorConfig, node_probs_from_labels
from project_paths import (
    DIFFUSION_MODEL,
    GUIDANCE_RUNS_100_CLEAN,
    GUIDANCE_STRUCTS_100,
    OBJECTIVE_PREDICTOR_TRAIN_ARTIFACT,
    OBJECTIVE_PREDICTOR_TRAIN_SUMMARY,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the differentiable objective predictor used by gradient-guided generation.")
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
    p.add_argument(
        "--diffusion_model",
        type=str,
        default=str(DIFFUSION_MODEL),
    )
    p.add_argument(
        "--out_artifact",
        type=str,
        default=str(OBJECTIVE_PREDICTOR_TRAIN_ARTIFACT),
    )
    p.add_argument(
        "--out_summary",
        type=str,
        default=str(OBJECTIVE_PREDICTOR_TRAIN_SUMMARY),
    )
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--max_rows", type=int, default=0)
    p.add_argument("--learning_rate", type=float, default=1.0e-3)
    p.add_argument("--weight_decay", type=float, default=1.0e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--eval_interval", type=int, default=1)
    p.add_argument("--eval_batch_size", type=int, default=0)
    p.add_argument("--embed_dim", type=int, default=96)
    p.add_argument("--gnn_layers", type=int, default=3)
    p.add_argument("--hidden_dim", type=int, default=192)
    p.add_argument("--cond_layers", type=int, default=2)
    p.add_argument("--head_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--attention_mode", type=str, default="dual", choices=["none", "struct", "param", "dual"])
    p.add_argument("--attention_alpha", type=float, default=0.3)
    p.add_argument("--attention_sigma", type=float, default=1.0)
    p.add_argument("--struct_dim", type=int, default=512)
    p.add_argument("--struct_path_depth", type=int, default=4)
    p.add_argument("--struct_subtree_depth", type=int, default=0)
    p.add_argument("--train_scope", type=str, default="full", choices=["full", "split"])
    p.add_argument("--split_source", type=str, default="diffusion", choices=["diffusion", "predictor"])
    p.add_argument("--split_unit", type=str, default="state", choices=["state", "row"])
    p.add_argument("--val_fraction", type=float, default=0.15)
    p.add_argument("--split_seed", type=int, default=2026)
    return p.parse_args()


def _select_device(requested: str) -> torch.device:
    req = (requested or "auto").lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 1.0e-12:
        return 1.0
    resid = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - resid / denom


def _build_struct_map(
    dataset,
    struct_dim: int,
    struct_path_depth: int,
    struct_subtree_depth: int,
) -> Dict[str, np.ndarray]:
    guidance_exprs: Dict[str, List[str]] = {}
    for state_key, entry in dataset.state_library.items():
        state = entry["state"]
        guidance_exprs[str(state_key)] = state_to_expressions(state, const_source=state)
    return build_struct_feature_map(
        guidance_exprs,
        dim=int(struct_dim),
        subtree_depth=int(struct_subtree_depth),
        path_depth=int(struct_path_depth),
    )


def _predictor_record_split(records, seed: int, val_fraction: float):
    all_records = list(records)
    if len(all_records) < 2:
        raise RuntimeError("Predictor row split requires at least two rows.")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(all_records))
    n_val = int(round(len(all_records) * float(val_fraction)))
    n_val = min(max(1, n_val), len(all_records) - 1)
    val_idx = set(int(idx) for idx in order[:n_val])
    train_records = [record for idx, record in enumerate(all_records) if idx not in val_idx]
    val_records = [record for idx, record in enumerate(all_records) if idx in val_idx]
    return train_records, val_records


def _select_train_val_records(args: argparse.Namespace, diffusion, dataset):
    records = list(dataset.records)
    if str(args.split_source) == "predictor":
        if str(args.split_unit) == "row":
            split_train, split_val = _predictor_record_split(
                records,
                seed=int(args.split_seed),
                val_fraction=float(args.val_fraction),
            )
        else:
            train_keys, val_keys = split_state_keys(
                [record.state_key for record in records],
                seed=int(args.split_seed),
                val_fraction=float(args.val_fraction),
            )
            train_key_set = set(train_keys)
            val_key_set = set(val_keys)
            split_train = [record for record in records if record.state_key in train_key_set]
            split_val = [record for record in records if record.state_key in val_key_set]
        train_records = records if str(args.train_scope) == "full" else split_train
        val_records = split_val
        split_meta = {
            "split_source": "predictor",
            "split_unit": str(args.split_unit),
            "val_fraction": float(args.val_fraction),
            "split_seed": int(args.split_seed),
        }
    else:
        train_keys = set(diffusion.payload.get("split", {}).get("train_state_keys", []))
        val_keys = set(diffusion.payload.get("split", {}).get("val_state_keys", []))
        split_train = [record for record in records if record.state_key in train_keys]
        split_val = [record for record in records if record.state_key in val_keys]
        train_records = records if str(args.train_scope) == "full" else split_train
        val_records = split_val
        if str(args.train_scope) == "full" and not val_records:
            val_records = records
        split_meta = {
            "split_source": "diffusion",
            "split_unit": "state",
            "val_fraction": None,
            "split_seed": None,
        }
    if not train_records or not val_records:
        raise RuntimeError("Predictor train/val split is empty.")
    return train_records, val_records, split_meta


def _prepare_records(
    records,
    dataset,
    vocab: Sequence[str],
    vocab_index: Dict[str, int],
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    param_mean: np.ndarray,
    param_std: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    struct_map: Optional[Dict[str, np.ndarray]],
    struct_dim: int,
    use_struct: bool,
    device: torch.device,
) -> Dict[str, object]:
    graphs = []
    node_probs = []
    cond_scaled = []
    params_scaled = []
    target_scaled = []
    truth = []
    state_keys = []
    graph_cache = {}
    node_prob_cache = {}
    for record in records:
        state_key = str(record.state_key)
        state = dataset.state_library[record.state_key]["state"]
        if state_key not in graph_cache:
            graph = state.to_graph_data(vocab)
            graph.neighbor_index_tensors = [
                None if not nbrs else torch.tensor(nbrs, dtype=torch.long, device=device)
                for nbrs in graph.neighbors
            ]
            graph_cache[state_key] = graph
            node_prob_cache[state_key] = node_probs_from_labels(state.nodes, vocab_index, device=device)
        graph = graph_cache[state_key]
        graphs.append(graph)
        node_probs.append(node_prob_cache[state_key])
        cond_scaled.append((np.asarray(record.cond, dtype=float) - cond_mean) / cond_std)
        params_scaled.append((np.asarray([record.coeff, record.lookahead], dtype=float) - param_mean) / param_std)
        components = target_components(record)
        target_scaled.append((np.log1p(components) - target_mean) / target_std)
        truth.append(components)
        state_keys.append(state_key)

    struct_t = None
    if use_struct and struct_map is not None:
        struct_np = build_struct_feature_batch(state_keys, struct_map, int(struct_dim))
        struct_t = torch.tensor(struct_np, dtype=torch.float32, device=device)
    return {
        "graphs": graphs,
        "node_probs": node_probs,
        "cond": torch.tensor(np.asarray(cond_scaled, dtype=float), dtype=torch.float32, device=device),
        "params": torch.tensor(np.asarray(params_scaled, dtype=float), dtype=torch.float32, device=device),
        "target": torch.tensor(np.asarray(target_scaled, dtype=float), dtype=torch.float32, device=device),
        "truth": np.asarray(truth, dtype=float),
        "struct": struct_t,
        "state_keys": state_keys,
    }


def _select_batch(bundle: Dict[str, object], indices: Sequence[int]):
    idx_list = [int(idx) for idx in indices]
    device = bundle["cond"].device
    idx_t = torch.tensor(idx_list, dtype=torch.long, device=device)
    graphs = [bundle["graphs"][idx] for idx in idx_list]
    node_probs = [bundle["node_probs"][idx] for idx in idx_list]
    state_keys = [bundle["state_keys"][idx] for idx in idx_list]
    struct_all = bundle.get("struct")
    struct_features = None if struct_all is None else struct_all.index_select(0, idx_t)
    return (
        graphs,
        node_probs,
        state_keys,
        bundle["cond"].index_select(0, idx_t),
        bundle["params"].index_select(0, idx_t),
        struct_features,
        bundle["target"].index_select(0, idx_t),
    )


def _forward_batch_cached(
    model: SoftGraphPredictor,
    graphs,
    node_probs,
    state_keys,
    cond_scaled: torch.Tensor,
    params_scaled: torch.Tensor,
    struct_features: Optional[torch.Tensor],
) -> torch.Tensor:
    first_pos: Dict[str, int] = {}
    unique_positions: List[int] = []
    inverse: List[int] = []
    for pos, key in enumerate(state_keys):
        key_s = str(key)
        if key_s not in first_pos:
            first_pos[key_s] = len(unique_positions)
            unique_positions.append(pos)
        inverse.append(first_pos[key_s])

    if len(unique_positions) == len(state_keys):
        return model.forward_batch(
            graphs=graphs,
            node_probs_list=node_probs,
            cond_scaled=cond_scaled,
            params_scaled=params_scaled,
            struct_features=struct_features,
        )

    unique_emb = torch.stack(
        [
            model.encode_graph(
                graphs[pos],
                node_probs=node_probs[pos],
                params_scaled=params_scaled[pos],
            )
            for pos in unique_positions
        ],
        dim=0,
    )
    inverse_t = torch.tensor(inverse, dtype=torch.long, device=cond_scaled.device)
    graph_emb = unique_emb.index_select(0, inverse_t)
    graph_emb = model.apply_kernel_attention(
        graph_emb,
        params_scaled=params_scaled,
        struct_features=struct_features,
    )
    return model.predict_from_embeddings(graph_emb, cond_scaled)


def _state_grouped_epoch_order(bundle: Dict[str, object], rng: np.random.Generator) -> np.ndarray:
    groups: Dict[str, List[int]] = {}
    for idx, key in enumerate(bundle["state_keys"]):
        groups.setdefault(str(key), []).append(int(idx))
    keys = list(groups.keys())
    rng.shuffle(keys)
    order: List[int] = []
    for key in keys:
        rows = np.asarray(groups[key], dtype=int)
        rng.shuffle(rows)
        order.extend(int(v) for v in rows.tolist())
    return np.asarray(order, dtype=int)


def _eval_bundle(
    model: SoftGraphPredictor,
    bundle: Dict[str, object],
    target_mean: np.ndarray,
    target_std: np.ndarray,
    batch_size: int,
) -> Dict[str, float]:
    preds_scaled: List[np.ndarray] = []
    n = len(bundle["graphs"])
    with torch.no_grad():
        for start in range(0, n, max(1, int(batch_size))):
            batch_idx = list(range(start, min(n, start + max(1, int(batch_size)))))
            graphs, node_probs, state_keys, cond_scaled, params_scaled, struct_features, _ = _select_batch(bundle, batch_idx)
            pred = _forward_batch_cached(
                model=model,
                graphs=graphs,
                node_probs=node_probs,
                state_keys=state_keys,
                cond_scaled=cond_scaled,
                params_scaled=params_scaled,
                struct_features=struct_features,
            )
            preds_scaled.append(pred.detach().cpu().numpy())
    y_true = np.asarray(bundle["truth"], dtype=float)
    y_pred_scaled = (
        np.concatenate(preds_scaled, axis=0)
        if preds_scaled
        else np.zeros((0, len(TARGET_NAMES)), dtype=float)
    )
    y_pred = np.expm1(y_pred_scaled * target_std + target_mean)
    true_obj = np.asarray([combine_target_components(row) for row in y_true], dtype=float)
    pred_obj = np.asarray([combine_target_components(row) for row in y_pred], dtype=float)
    out: Dict[str, float] = {
        "r2": _r2(true_obj, pred_obj),
        "mae": float(np.mean(np.abs(true_obj - pred_obj))),
        "rmse": float(np.sqrt(np.mean((true_obj - pred_obj) ** 2))),
    }
    for idx, name in enumerate(TARGET_NAMES):
        out[f"{name}_r2"] = _r2(y_true[:, idx], y_pred[:, idx])
        out[f"{name}_mae"] = float(np.mean(np.abs(y_true[:, idx] - y_pred[:, idx])))
        out[f"{name}_rmse"] = float(np.sqrt(np.mean((y_true[:, idx] - y_pred[:, idx]) ** 2)))
    return out


def main() -> None:
    args = _parse_args()
    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = _select_device(args.device)

    diffusion = HypergraphDiffusionArtifact.load(args.diffusion_model, device=str(device))
    dataset = load_experiment_dataset(args.runs_csv, args.structs_jsonl, max_rows=int(args.max_rows))
    train_records, val_records, split_meta = _select_train_val_records(args, diffusion, dataset)
    train_state_keys = sorted({str(record.state_key) for record in train_records})
    val_state_keys = sorted({str(record.state_key) for record in val_records})

    vocab = list(diffusion.vocab)
    vocab_index = {tok: idx for idx, tok in enumerate(vocab)}

    cond_train = np.asarray([record.cond for record in train_records], dtype=float)
    cond_mean = cond_train.mean(axis=0)
    cond_std = np.where(cond_train.std(axis=0) > 0, cond_train.std(axis=0), 1.0)
    params_train = np.asarray([[record.coeff, record.lookahead] for record in train_records], dtype=float)
    param_mean = params_train.mean(axis=0)
    param_std = np.where(params_train.std(axis=0) > 0, params_train.std(axis=0), 1.0)
    target_train = np.log1p(np.asarray([target_components(record) for record in train_records], dtype=float))
    target_mean = target_train.mean(axis=0)
    target_std = np.where(target_train.std(axis=0) > 0, target_train.std(axis=0), 1.0)

    att_mode = str(args.attention_mode or "dual").lower()
    use_struct = att_mode in {"struct", "dual"}
    struct_dim = int(max(8, int(args.struct_dim)))
    struct_map = None
    if use_struct:
        struct_map = _build_struct_map(
            dataset,
            struct_dim=struct_dim,
            struct_path_depth=int(args.struct_path_depth),
            struct_subtree_depth=int(args.struct_subtree_depth),
        )

    config = SoftGraphPredictorConfig(
        vocab_size=len(vocab),
        embed_dim=int(args.embed_dim),
        gnn_layers=int(args.gnn_layers),
        hidden_dim=int(args.hidden_dim),
        cond_layers=int(args.cond_layers),
        head_layers=int(args.head_layers),
        dropout=float(args.dropout),
        attention_mode=att_mode,
        attention_alpha=float(args.attention_alpha),
        attention_sigma=float(args.attention_sigma),
        struct_dim=struct_dim,
        struct_path_depth=int(args.struct_path_depth),
        struct_subtree_depth=int(args.struct_subtree_depth),
        output_dim=len(TARGET_NAMES),
    )
    model = SoftGraphPredictor(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))

    train_bundle = _prepare_records(
        train_records,
        dataset,
        vocab,
        vocab_index,
        cond_mean,
        cond_std,
        param_mean,
        param_std,
        target_mean,
        target_std,
        struct_map,
        struct_dim,
        use_struct,
        device,
    )
    val_bundle = _prepare_records(
        val_records,
        dataset,
        vocab,
        vocab_index,
        cond_mean,
        cond_std,
        param_mean,
        param_std,
        target_mean,
        target_std,
        struct_map,
        struct_dim,
        use_struct,
        device,
    )

    best_state = None
    best_score = None
    history: List[Dict[str, float]] = []
    wait = 0
    batch_size = max(1, int(args.batch_size))
    eval_batch_size = max(1, int(args.eval_batch_size)) if int(args.eval_batch_size) > 0 else max(batch_size, len(train_records), len(val_records))
    eval_interval = max(1, int(args.eval_interval))

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        order = _state_grouped_epoch_order(train_bundle, rng)
        losses = []
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            graphs, node_probs, state_keys, cond_scaled, params_scaled, struct_features, target = _select_batch(train_bundle, batch_idx)
            pred = _forward_batch_cached(
                model=model,
                graphs=graphs,
                node_probs=node_probs,
                state_keys=state_keys,
                cond_scaled=cond_scaled,
                params_scaled=params_scaled,
                struct_features=struct_features,
            )
            loss = F.mse_loss(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        should_eval = epoch == 1 or epoch == int(args.epochs) or epoch % eval_interval == 0
        if not should_eval:
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(np.mean(losses)) if losses else 0.0,
                }
            )
            print(f"Epoch {epoch}/{args.epochs} | train_loss={float(np.mean(losses)) if losses else 0.0:.6g}", flush=True)
            continue

        train_eval = _eval_bundle(model, train_bundle, target_mean, target_std, eval_batch_size)
        val_eval = _eval_bundle(model, val_bundle, target_mean, target_std, eval_batch_size)
        epoch_row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
        }
        epoch_row.update({f"train_{key}": float(value) for key, value in train_eval.items()})
        epoch_row.update({f"val_{key}": float(value) for key, value in val_eval.items()})
        history.append(epoch_row)
        print(
            f"Epoch {epoch}/{args.epochs} | train_r2={train_eval['r2']:.4f} "
            f"val_r2={val_eval['r2']:.4f} | val_mae={val_eval['mae']:.4f} "
            f"| val_mean_same_time_r2={val_eval['mean_same_time_r2']:.4f} "
            f"val_control_effort_r2={val_eval['control_effort_r2']:.4f} "
            f"| val_same_time_mae={val_eval['mean_same_time_mae']:.4f} "
            f"val_control_mae={val_eval['control_effort_mae']:.4f}",
            flush=True,
        )
        score = float(val_eval["r2"])
        if best_score is None or score > best_score:
            best_score = score
            wait = 0
            best_state = {
                "epoch": epoch,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "train_eval": train_eval,
                "val_eval": val_eval,
            }
        else:
            wait += 1
            if wait >= int(args.patience):
                break

    if best_state is None:
        raise RuntimeError("Predictor training failed to produce a checkpoint.")

    out_artifact = Path(args.out_artifact)
    out_artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "vocab": vocab,
            "config": config.__dict__,
            "cond_mean": cond_mean.tolist(),
            "cond_std": cond_std.tolist(),
            "param_mean": param_mean.tolist(),
            "param_std": param_std.tolist(),
            "target_names": list(TARGET_NAMES),
            "target_weights": TARGET_WEIGHTS.tolist(),
            "target_mean": target_mean.tolist(),
            "target_std": target_std.tolist(),
            "target_log": True,
            "split": split_meta,
            "state_dict": best_state["state_dict"],
            "train_eval": best_state["train_eval"],
            "val_eval": best_state["val_eval"],
        },
        out_artifact,
    )

    summary = {
        "model_path": str(out_artifact),
        "train_scope": str(args.train_scope),
        **split_meta,
        "target_names": list(TARGET_NAMES),
        "target_weights": TARGET_WEIGHTS.tolist(),
        "combined_r2_definition": "R2 of the weighted sum of predicted components in original target scale.",
        "dataset_rows": len(dataset.records),
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "train_state_count": len(train_state_keys),
        "val_state_count": len(val_state_keys),
        "predictor_train_state_keys": train_state_keys,
        "predictor_val_state_keys": val_state_keys,
        "best_epoch": int(best_state["epoch"]),
        "config": config.__dict__,
        "train_eval": best_state["train_eval"],
        "val_eval": best_state["val_eval"],
        "history": history,
    }
    save_json(args.out_summary, summary)
    print(f"Saved predictor to {out_artifact}")
    print(json.dumps(summary["val_eval"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

