import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from open_source.graph_physics_diffusion.paper_common import (
    DiffusionRecord,
    group_records_by_condition,
    load_diffusion_records,
)


TARGET_NAMES = ("mean_same_time", "control_effort")
TARGET_METRIC_INDICES = (1, 3)
TARGET_WEIGHTS = np.ones(len(TARGET_NAMES), dtype=float)
OBJECTIVE_WEIGHTS = np.asarray([0.0, 1.0, 0.0, 1.0], dtype=float)


@dataclass
class ExperimentDataset:
    records: List[DiffusionRecord]
    state_library: Dict[str, Dict[str, object]]
    coeff_grid: List[float]
    lookahead_grid: List[float]
    conditions: List[str]
    per_condition_records: Dict[str, List[DiffusionRecord]]


def load_experiment_dataset(runs_csv: str, structs_jsonl: str, max_rows: int = 0) -> ExperimentDataset:
    dataset = load_diffusion_records(
        runs_csv=runs_csv,
        structs_jsonl=structs_jsonl,
        objective_weights=OBJECTIVE_WEIGHTS,
        max_rows=int(max_rows),
    )
    records = list(dataset["records"])
    coeff_grid = list(dataset["coeff_grid"])
    lookahead_grid = list(dataset["lookahead_grid"])
    per_condition = group_records_by_condition(records)
    return ExperimentDataset(
        records=records,
        state_library=dict(dataset["state_library"]),
        coeff_grid=coeff_grid,
        lookahead_grid=lookahead_grid,
        conditions=sorted(per_condition.keys()),
        per_condition_records=per_condition,
    )


def objective_oracle(records: Sequence[DiffusionRecord]) -> float:
    return float(min(record.objective for record in records))


def target_components(record: DiffusionRecord) -> np.ndarray:
    metrics = np.asarray(record.metrics, dtype=float)
    return metrics[np.asarray(TARGET_METRIC_INDICES, dtype=int)]


def combine_target_components(values: Sequence[float]) -> float:
    vals = np.asarray(values, dtype=float)
    return float(np.dot(TARGET_WEIGHTS, vals))


def best_of_k_from_candidates(
    candidates: Sequence[Dict[str, object]],
) -> Optional[float]:
    values: List[float] = []
    for cand in candidates:
        if not bool(cand.get("valid", False)):
            continue
        val = cand.get("objective")
        if val is None:
            continue
        values.append(float(val))
    if not values:
        return None
    return float(min(values))


def save_json(path: str, payload: Dict[str, object]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
