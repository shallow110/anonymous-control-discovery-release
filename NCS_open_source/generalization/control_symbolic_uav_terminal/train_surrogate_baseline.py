import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from control_symbolic_graph.graph_surrogate import (
    GraphTrainConfig,
    load_graph_surrogate_model,
    parse_hidden_sizes,
    predict_graph_residual_surrogate,
    train_graph_residual_surrogate,
)
from control_symbolic_uav_terminal.surrogate_common import (
    GLOBAL_TARGET_FEATURES,
    SURROGATE_GRAPH_MODEL,
    SURROGATE_RUNS_CSV,
    SURROGATE_TARGET_FEATURES,
    SURROGATE_TRAINING_SUMMARY_JSON,
    build_baseline_target_map,
    build_numeric_matrix,
    build_target_matrix,
    default_catalog,
    ensure_surrogate_dirs,
    get_nonfailed_mask,
    get_split_masks,
    load_surrogate_rows,
    regression_metric_bundle,
    save_json,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AST-graph + physics surrogate for UAV terminal guidance.")
    parser.add_argument("--dataset_csv", type=str, default=str(SURROGATE_RUNS_CSV))
    parser.add_argument("--graph_model", type=str, default=str(SURROGATE_GRAPH_MODEL))
    parser.add_argument("--summary_json", type=str, default=str(SURROGATE_TRAINING_SUMMARY_JSON))
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=8e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden_sizes", type=str, default="224,224")
    parser.add_argument("--gnn_embed_dim", type=int, default=48)
    parser.add_argument("--gnn_layers", type=int, default=3)
    parser.add_argument("--gnn_learning_rate", type=float, default=4e-4)
    parser.add_argument("--gnn_weight_decay", type=float, default=1e-4)
    parser.add_argument("--gnn_grad_clip", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--global_loss_weight", type=float, default=2.5)
    parser.add_argument("--segment_loss_weight", type=float, default=0.55)
    return parser.parse_args()


def _build_graph_param_matrix(rows):
    return np.array(
        [[float(row["coeff"]), float(row["lookahead"])] for row in rows],
        dtype=float,
    )


def _baseline_targets(rows, baseline_map):
    return np.stack([baseline_map[str(row["scenario_id"])] for row in rows]).astype(float)


def main() -> None:
    args = _parse_args()
    ensure_surrogate_dirs()
    rows = load_surrogate_rows(args.dataset_csv)
    masks = get_split_masks(rows)
    nonfailed = get_nonfailed_mask(rows)
    effective_masks = {key: np.logical_and(mask, nonfailed) for key, mask in masks.items()}
    catalog = default_catalog()
    baseline_map = build_baseline_target_map(rows)
    baseline_targets = _baseline_targets(rows, baseline_map)

    print(
        f"Train rows: {int(effective_masks['train'].sum())} | "
        f"Val rows: {int(effective_masks['val'].sum())} | "
        f"Test rows: {int(effective_masks['test'].sum())}"
    )
    train_info = train_graph_residual_surrogate(
        rows=rows,
        masks=effective_masks,
        catalog=catalog,
        controller_id_fn=lambda spec: str(spec["controller_id"]),
        expression_fn=lambda spec: [str(spec["expression"])],
        build_numeric_matrix=build_numeric_matrix,
        build_target_matrix=build_target_matrix,
        build_param_matrix=_build_graph_param_matrix,
        baseline_targets=baseline_targets,
        out_model=Path(args.graph_model),
        target_names=SURROGATE_TARGET_FEATURES,
        config=GraphTrainConfig(
            hidden_sizes=parse_hidden_sizes(args.hidden_sizes),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            learning_rate=float(args.learning_rate),
            weight_decay=float(args.weight_decay),
            seed=int(args.seed),
            gnn_embed_dim=int(args.gnn_embed_dim),
            gnn_layers=int(args.gnn_layers),
            gnn_learning_rate=float(args.gnn_learning_rate),
            gnn_weight_decay=float(args.gnn_weight_decay),
            gnn_grad_clip=float(args.gnn_grad_clip),
            patience=int(args.patience),
            global_target_count=len(GLOBAL_TARGET_FEATURES),
            global_loss_weight=float(args.global_loss_weight),
            segment_loss_weight=float(args.segment_loss_weight),
        ),
    )

    model = load_graph_surrogate_model(Path(args.graph_model))
    y_true = build_target_matrix(rows)
    y_pred = predict_graph_residual_surrogate(
        model_payload=model,
        rows=rows,
        catalog=catalog,
        controller_id_fn=lambda spec: str(spec["controller_id"]),
        expression_fn=lambda spec: [str(spec["expression"])],
        build_numeric_matrix=build_numeric_matrix,
        build_param_matrix=_build_graph_param_matrix,
        baseline_targets=baseline_targets,
    )

    summary = {
        "dataset_csv": str(Path(args.dataset_csv)),
        "graph_model": str(Path(args.graph_model)),
        "train_rows": int(effective_masks["train"].sum()),
        "val_rows": int(effective_masks["val"].sum()),
        "test_rows": int(effective_masks["test"].sum()),
        "target_features": list(SURROGATE_TARGET_FEATURES),
        "primary_model": "ast_graph_physics_delta_mlp",
        "ast_graph_physics_delta_mlp": {
            **train_info,
            "val": regression_metric_bundle(
                y_true[effective_masks["val"]],
                y_pred[effective_masks["val"]],
                SURROGATE_TARGET_FEATURES,
            ),
            "test": regression_metric_bundle(
                y_true[effective_masks["test"]],
                y_pred[effective_masks["test"]],
                SURROGATE_TARGET_FEATURES,
            ),
        },
    }
    save_json(Path(args.summary_json), summary)
    print(f"Saved surrogate summary to {args.summary_json}")


if __name__ == "__main__":
    main()
