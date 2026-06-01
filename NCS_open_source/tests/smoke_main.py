from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OPEN_SOURCE = ROOT / "open_source"
for path in (ROOT, OPEN_SOURCE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from project_paths import GUIDANCE_RUNS_100_CLEAN, GUIDANCE_STRUCTS_100, PHYSICS_TYPE_MAP
from common.utils.structs import build_guidance_expression_map, load_structs
from graph_physics.data.loader import load_synthetic_rows, parse_training_rows
from graph_physics.graph.pb_hypergraph import build_guidance_graphs, build_vocab
from graph_physics.typing.type_env import TypeEnv


def main() -> None:
    rows = load_synthetic_rows(str(GUIDANCE_RUNS_100_CLEAN), max_rows=16)
    data = parse_training_rows(rows)
    structs = load_structs(str(GUIDANCE_STRUCTS_100))
    exprs = build_guidance_expression_map(structs)
    if not rows:
        raise RuntimeError(f"No rows loaded from {GUIDANCE_RUNS_100_CLEAN}")
    if not exprs:
        raise RuntimeError(f"No structures loaded from {GUIDANCE_STRUCTS_100}")
    vocab = build_vocab(exprs)
    graphs = build_guidance_graphs(dict(list(exprs.items())[:3]), vocab)
    type_env = TypeEnv.from_json(PHYSICS_TYPE_MAP)
    if not graphs:
        raise RuntimeError("No PB hypergraphs were built.")
    print(
        "smoke_main ok | "
        f"rows={len(rows)} | "
        f"targets={len(data)} | "
        f"structures={len(exprs)} | "
        f"vocab={len(vocab)} | "
        f"type_env={len(type_env.feature_types)}"
    )


if __name__ == "__main__":
    main()
