import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from control_symbolic_graph.graph_surrogate import load_graph_surrogate_model, predict_graph_residual_surrogate
from control_symbolic_uav_terminal.surrogate_common import (
    OBJECTIVE_WEIGHTS,
    PER_FAMILY_OBJECTIVE_MAE_PNG,
    PRED_SCATTER_OBJECTIVE_PNG,
    SEGMENT_COUNT,
    SEGMENT_PROFILE_EXAMPLES_PNG,
    SURROGATE_GRAPH_MODEL,
    SURROGATE_METRICS_JSON,
    SURROGATE_RUNS_CSV,
    SURROGATE_TARGET_FEATURES,
    SURROGATE_TOPK_CSV,
    build_baseline_target_map,
    build_numeric_matrix,
    default_catalog,
    ensure_surrogate_dirs,
    get_nonfailed_mask,
    load_surrogate_rows,
    objective_from_target_matrix,
    regression_metric_bundle,
    save_json,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AST-graph + physics surrogate for UAV terminal guidance.")
    parser.add_argument("--dataset_csv", type=str, default=str(SURROGATE_RUNS_CSV))
    parser.add_argument("--graph_model", type=str, default=str(SURROGATE_GRAPH_MODEL))
    parser.add_argument("--out_json", type=str, default=str(SURROGATE_METRICS_JSON))
    parser.add_argument("--topk_csv", type=str, default=str(SURROGATE_TOPK_CSV))
    parser.add_argument("--objective_plot", type=str, default=str(PRED_SCATTER_OBJECTIVE_PNG))
    parser.add_argument("--family_plot", type=str, default=str(PER_FAMILY_OBJECTIVE_MAE_PNG))
    parser.add_argument("--segment_plot", type=str, default=str(SEGMENT_PROFILE_EXAMPLES_PNG))
    parser.add_argument("--k", type=int, default=10)
    return parser.parse_args()


def _build_graph_param_matrix(rows):
    return np.array([[float(row["coeff"]), float(row["lookahead"])] for row in rows], dtype=float)


def _baseline_targets(rows, baseline_map):
    return np.stack([baseline_map[str(row["scenario_id"])] for row in rows]).astype(float)


def _group_objective_mae(rows, objective_true, objective_pred, key_name: str) -> Dict[str, float]:
    groups: Dict[str, List[float]] = {}
    for row, true_val, pred_val in zip(rows, objective_true, objective_pred):
        key = str(row[key_name])
        groups.setdefault(key, []).append(abs(float(pred_val - true_val)))
    return {key: float(np.mean(vals)) for key, vals in sorted(groups.items())}


def _scatter_plot(path: str, true_obj: np.ndarray, pred_obj: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true_obj, pred_obj, s=12, alpha=0.35, edgecolors="none")
    lo = min(float(np.min(true_obj)), float(np.min(pred_obj)))
    hi = max(float(np.max(true_obj)), float(np.max(pred_obj)))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1.0)
    ax.set_title("AST-Graph + Physics Objective Prediction")
    ax.set_xlabel("True objective")
    ax.set_ylabel("Pred objective")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _family_plot(path: str, family_mae: Dict[str, float], lookahead_mae: Dict[str, float]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    family_keys = list(family_mae.keys())
    lookahead_keys = list(lookahead_mae.keys())
    axes[0].bar(range(len(family_keys)), [family_mae[key] for key in family_keys], color="#2f6b8a")
    axes[1].bar(range(len(lookahead_keys)), [lookahead_mae[key] for key in lookahead_keys], color="#b86b2b")
    axes[0].set_xticks(range(len(family_keys)))
    axes[1].set_xticks(range(len(lookahead_keys)))
    axes[0].set_xticklabels(family_keys, rotation=45, ha="right")
    axes[1].set_xticklabels(lookahead_keys, rotation=45, ha="right")
    axes[0].set_title("Objective MAE by Guidance Family")
    axes[1].set_title("Objective MAE by Lookahead")
    axes[0].set_ylabel("MAE")
    axes[1].set_ylabel("MAE")
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _segment_plot(path: str, rows: Sequence[Dict[str, object]], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    objective_true = objective_from_target_matrix(y_true)
    order = np.argsort(objective_true)
    choose = [int(order[0]), int(order[len(order) // 3]), int(order[(2 * len(order)) // 3]), int(order[-1])]
    seg_x = np.arange(SEGMENT_COUNT)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    axes_list = list(axes.ravel())
    for axis, idx in zip(axes_list, choose):
        seg_true = y_true[idx, len(OBJECTIVE_WEIGHTS) :]
        seg_pred = y_pred[idx, len(OBJECTIVE_WEIGHTS) :]
        axis.plot(seg_x, seg_true, marker="o", label="true")
        axis.plot(seg_x, seg_pred, marker="s", linestyle="--", label="pred")
        axis.set_title(f"{rows[idx]['scenario_id']} | {rows[idx]['controller_id']}")
        axis.set_xlabel("segment")
        axis.set_ylabel("mean range")
        axis.grid(alpha=0.2)
    handles, labels = axes_list[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _topk_eval(rows: Sequence[Dict[str, object]], y_true: np.ndarray, y_pred: np.ndarray, k: int):
    by_scenario: Dict[str, List[int]] = {}
    for idx, row in enumerate(rows):
        by_scenario.setdefault(str(row["scenario_id"]), []).append(idx)
    out_rows: List[Dict[str, object]] = []
    hit1 = 0
    hit5 = 0
    hitk = 0
    best_rank_sum = 0.0
    best_gap_sum = 0.0
    best_gap_values: List[float] = []
    scenario_count = 0
    for scenario_id, indices in sorted(by_scenario.items()):
        true_obj = objective_from_target_matrix(y_true[indices])
        pred_obj = objective_from_target_matrix(y_pred[indices])
        pred_order = np.argsort(pred_obj)
        true_order = np.argsort(true_obj)
        true_top1 = int(true_order[0])
        true_top5 = set(int(v) for v in true_order[: min(5, len(true_order))])
        true_topk = set(int(v) for v in true_order[: min(k, len(true_order))])
        if int(pred_order[0]) == true_top1:
            hit1 += 1
        if int(pred_order[0]) in true_top5:
            hit5 += 1
        if any(int(v) in true_topk for v in pred_order[: min(k, len(pred_order))]):
            hitk += 1
        rank_of_pred_best = int(np.where(true_order == int(pred_order[0]))[0][0]) + 1
        best_gap = float(true_obj[int(pred_order[0])] - float(np.min(true_obj)))
        best_rank_sum += float(rank_of_pred_best)
        best_gap_sum += best_gap
        best_gap_values.append(best_gap)
        scenario_count += 1
        for rank, local_idx in enumerate(pred_order[: min(k, len(pred_order))], start=1):
            global_idx = indices[int(local_idx)]
            row = rows[global_idx]
            out_rows.append(
                {
                    "scenario_id": scenario_id,
                    "rank": rank,
                    "controller_id": row["controller_id"],
                    "guidance_name": row["guidance_name"],
                    "guidance_family": row["guidance_family"],
                    "coeff": row["coeff"],
                    "lookahead": row["lookahead"],
                    "traj_kind": row["traj_kind"],
                    "pred_objective": float(pred_obj[int(local_idx)]),
                    "true_objective": float(true_obj[int(local_idx)]),
                    "true_rank": int(np.where(true_order == int(local_idx))[0][0]) + 1,
                }
            )
    return {
        "scenarios": int(scenario_count),
        "hit_at_1": float(hit1 / max(1, scenario_count)),
        "hit_at_5": float(hit5 / max(1, scenario_count)),
        f"hit_at_{k}": float(hitk / max(1, scenario_count)),
        "mean_true_rank_of_pred_best": float(best_rank_sum / max(1, scenario_count)),
        "mean_best_objective_gap": float(best_gap_sum / max(1, scenario_count)),
        "median_best_objective_gap": float(np.median(np.array(best_gap_values, dtype=float))) if best_gap_values else 0.0,
    }, out_rows


def _write_csv(path: str, rows: Sequence[Dict[str, object]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = _parse_args()
    ensure_surrogate_dirs()
    rows = load_surrogate_rows(args.dataset_csv)
    nonfailed = get_nonfailed_mask(rows)
    test_rows = [row for row, keep in zip(rows, nonfailed) if bool(keep) and str(row["split"]) == "test"]
    if not test_rows:
        raise RuntimeError("No non-failed test rows found.")
    catalog = default_catalog()
    y_true = np.array([[float(row[name]) for name in SURROGATE_TARGET_FEATURES] for row in test_rows], dtype=float)
    baseline_map = build_baseline_target_map(test_rows)
    baseline_targets = _baseline_targets(test_rows, baseline_map)
    model = load_graph_surrogate_model(Path(args.graph_model))
    y_pred = predict_graph_residual_surrogate(
        model_payload=model,
        rows=test_rows,
        catalog=catalog,
        controller_id_fn=lambda spec: str(spec["controller_id"]),
        expression_fn=lambda spec: [str(spec["expression"])],
        build_numeric_matrix=build_numeric_matrix,
        build_param_matrix=_build_graph_param_matrix,
        baseline_targets=baseline_targets,
    )
    true_obj = objective_from_target_matrix(y_true)
    pred_obj = objective_from_target_matrix(y_pred)
    metrics = {
        "primary_model": "ast_graph_physics_delta_mlp",
        "test_rows": len(test_rows),
        "objective_weights": OBJECTIVE_WEIGHTS,
        "ast_graph_physics_delta_mlp": regression_metric_bundle(y_true, y_pred, SURROGATE_TARGET_FEATURES),
    }
    metrics["ast_graph_physics_delta_mlp"]["per_guidance_family_objective_mae"] = _group_objective_mae(
        test_rows, true_obj, pred_obj, "guidance_family"
    )
    metrics["ast_graph_physics_delta_mlp"]["per_lookahead_objective_mae"] = _group_objective_mae(
        test_rows, true_obj, pred_obj, "lookahead"
    )
    topk_summary, topk_rows = _topk_eval(test_rows, y_true, y_pred, int(args.k))
    metrics["ast_graph_physics_delta_mlp"]["topk"] = topk_summary
    _scatter_plot(args.objective_plot, true_obj, pred_obj)
    _family_plot(
        args.family_plot,
        metrics["ast_graph_physics_delta_mlp"]["per_guidance_family_objective_mae"],
        metrics["ast_graph_physics_delta_mlp"]["per_lookahead_objective_mae"],
    )
    _segment_plot(args.segment_plot, test_rows, y_true, y_pred)
    _write_csv(args.topk_csv, topk_rows)
    save_json(Path(args.out_json), metrics)
    print(f"Saved evaluation metrics to {args.out_json}")


if __name__ == "__main__":
    main()
