import argparse
import subprocess
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from project_paths import DIFFUSION_CANDIDATES, DIFFUSION_EVAL_SUMMARY, DIFFUSION_MODEL, DIFFUSION_TRAINING_SUMMARY


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate the portable diffusion generator.")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--samples_per_condition", type=int, default=64)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--model", type=str, default=str(DIFFUSION_MODEL))
    p.add_argument("--summary", type=str, default=str(DIFFUSION_TRAINING_SUMMARY))
    p.add_argument("--eval_json", type=str, default=str(DIFFUSION_EVAL_SUMMARY))
    p.add_argument("--candidates_jsonl", type=str, default=str(DIFFUSION_CANDIDATES))
    return p.parse_args()


def _run(cmd):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = _parse_args()
    python = sys.executable
    base = Path(__file__).resolve().parent
    _run(
        [
            python,
            str(base / "train_hypergraph_diffusion.py"),
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--device",
            str(args.device),
            "--out_model",
            str(args.model),
            "--out_summary",
            str(args.summary),
        ]
    )
    _run(
        [
            python,
            str(base / "eval_hypergraph_diffusion.py"),
            "--device",
            str(args.device),
            "--model",
            str(args.model),
            "--samples_per_condition",
            str(args.samples_per_condition),
            "--out_json",
            str(args.eval_json),
            "--out_candidates",
            str(args.candidates_jsonl),
        ]
    )


if __name__ == "__main__":
    main()
