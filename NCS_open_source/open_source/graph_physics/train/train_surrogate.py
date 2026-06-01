import argparse
import sys
from pathlib import Path

OPEN_SOURCE_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = OPEN_SOURCE_ROOT.parent
for path in (str(PACKAGE_ROOT), str(OPEN_SOURCE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from project_paths import GRAPH_SURROGATE_TRAIN_OUTPUT, GUIDANCE_RUNS_100_CLEAN, GUIDANCE_STRUCTS_100
from common.utils.structs import build_guidance_expression_map, load_structs
from graph_physics.data.loader import load_synthetic_rows, parse_training_rows
from graph_physics.gnn.training import train_surrogate


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PB-hypergraph surrogate.")
    p.add_argument(
        "--synthetic_csv",
        type=str,
        default=str(GUIDANCE_RUNS_100_CLEAN),
    )
    p.add_argument(
        "--structs_jsonl",
        type=str,
        default=str(GUIDANCE_STRUCTS_100),
    )
    p.add_argument(
        "--out_model",
        type=str,
        default=str(GRAPH_SURROGATE_TRAIN_OUTPUT),
    )
    p.add_argument("--target_mode", type=str, default="full", choices=("full", "global"))

    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=1000)
    p.add_argument("--learning_rate", type=float, default=1e-2)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_target_log", action="store_true")
    p.add_argument("--max_rows", type=int, default=0)

    p.add_argument("--gnn_embed_dim", type=int, default=32)
    p.add_argument("--gnn_layers", type=int, default=2)
    p.add_argument("--gnn_learning_rate", type=float, default=3e-3)
    p.add_argument("--gnn_weight_decay", type=float, default=1e-4)
    p.add_argument("--gnn_grad_clip", type=float, default=5.0)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--device", type=str, default="auto")

    p.add_argument("--att_alpha", type=float, default=0.0)
    p.add_argument("--att_sigma", type=float, default=1.0)
    p.add_argument("--att_mode", type=str, default="dual", choices=("struct", "param", "dual"))
    p.add_argument("--att_struct_dim", type=int, default=512)
    p.add_argument("--att_path_depth", type=int, default=4)
    p.add_argument("--att_subtree_depth", type=int, default=0)
    p.add_argument("--cond_embed_dim", type=int, default=64)
    p.add_argument("--head_hidden", type=int, default=128)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    rows = load_synthetic_rows(args.synthetic_csv, max_rows=int(args.max_rows))
    data = parse_training_rows(rows)

    structs = load_structs(args.structs_jsonl)
    guidance_exprs = build_guidance_expression_map(structs)
    if not guidance_exprs:
        raise RuntimeError(f"No guidance expressions found in {args.structs_jsonl}.")

    train_surrogate(
        data=data,
        guidance_exprs=guidance_exprs,
        out_model=args.out_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        target_log=False if args.target_mode == "global" else not args.no_target_log,
        gnn_embed_dim=args.gnn_embed_dim,
        gnn_layers=args.gnn_layers,
        gnn_learning_rate=args.gnn_learning_rate,
        gnn_weight_decay=args.gnn_weight_decay,
        gnn_grad_clip=args.gnn_grad_clip,
        val_split=args.val_split,
        target_mode=args.target_mode,
        att_alpha=args.att_alpha,
        att_sigma=args.att_sigma,
        att_mode=args.att_mode,
        att_struct_dim=args.att_struct_dim,
        att_path_depth=args.att_path_depth,
        att_subtree_depth=args.att_subtree_depth,
        cond_embed_dim=args.cond_embed_dim,
        head_hidden=args.head_hidden,
        device=args.device,
    )


if __name__ == "__main__":
    main()
