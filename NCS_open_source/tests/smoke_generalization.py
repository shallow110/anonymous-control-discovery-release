from __future__ import annotations

import sys
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GEN_ROOT = ROOT / "generalization"
for path in (GEN_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from control_symbolic_richer.surrogate_common import SURROGATE_RUNS_CSV as LOW_DIM_RUNS, default_catalog as low_dim_catalog
from control_symbolic_quad_richer.surrogate_common import SURROGATE_RUNS_CSV as QUAD_RUNS, default_catalog as quad_catalog
from control_symbolic_unicycle.surrogate_common import SURROGATE_RUNS_CSV as UNICYCLE_RUNS, default_catalog as unicycle_catalog
from control_symbolic_uav_terminal.surrogate_common import SURROGATE_RUNS_CSV as UAV_RUNS, default_catalog as uav_catalog
from graph_baseline.graph.featurizer import build_vocab, featurize_expression_set


def _count_csv_rows(path: Path) -> int:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return sum(1 for _ in reader)


def main() -> None:
    tasks = {
        "low_dimensional": (LOW_DIM_RUNS, low_dim_catalog()),
        "planar_quadrotor": (QUAD_RUNS, quad_catalog()),
        "unicycle": (UNICYCLE_RUNS, unicycle_catalog()),
        "uav_terminal": (UAV_RUNS, uav_catalog()),
    }
    row_counts = {}
    for task_name, (runs_csv, catalog) in tasks.items():
        if len(catalog) != 100:
            raise RuntimeError(f"Expected 100 controllers for {task_name}, got {len(catalog)}")
        row_counts[task_name] = _count_csv_rows(Path(runs_csv))

    catalog = tasks["unicycle"][1]
    expressions = [expr for spec in catalog[:10] for expr in spec.expression_set]
    vocab = build_vocab(expressions)
    features = featurize_expression_set(catalog[0].expression_set, vocab)
    if features.size == 0:
        raise RuntimeError("Empty generalization feature vector.")
    print(
        "smoke_generalization ok | "
        f"tasks={len(tasks)} | "
        f"rows={row_counts} | "
        f"vocab={len(vocab)} | "
        f"feature_dim={features.size}"
    )


if __name__ == "__main__":
    main()
