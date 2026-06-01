from __future__ import annotations

import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
OPEN_SOURCE_ROOT = PACKAGE_ROOT / "open_source"
DATASET_ROOT_NAME = "NCS_open_source_datasets"


def _is_dataset_dir(path: Path) -> bool:
    return (path / "control laws.csv").exists()


def _find_workspace_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / DATASET_ROOT_NAME / "main_experiment").exists():
            return candidate
        if (candidate / "data" / "datasets").exists():
            return candidate
        if (candidate / "datasets").exists():
            return candidate
    return PACKAGE_ROOT.parent


WORKSPACE_ROOT = _find_workspace_root(PACKAGE_ROOT)


def dataset_dir() -> Path:
    env_dir = os.environ.get("NCS_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    candidates = [
        WORKSPACE_ROOT / DATASET_ROOT_NAME / "main_experiment",
        PACKAGE_ROOT.parent / DATASET_ROOT_NAME / "main_experiment",
        PACKAGE_ROOT / "data" / "datasets",
        WORKSPACE_ROOT / "data" / "datasets",
        WORKSPACE_ROOT / "datasets",
    ]
    for candidate in candidates:
        if candidate.exists() and _is_dataset_dir(candidate):
            return candidate
    return candidates[0]


DATASET_DIR = dataset_dir()
GUIDANCE_RUNS_100 = DATASET_DIR / "control laws.csv"
GUIDANCE_RUNS_100_CLEAN = DATASET_DIR / "control laws.csv"
GUIDANCE_STRUCTS_100 = DATASET_DIR / "control_laws_structures.jsonl"

GRAPH_PHYSICS_DIR = OPEN_SOURCE_ROOT / "graph_physics"
GRAPH_DIFFUSION_DIR = OPEN_SOURCE_ROOT / "graph_physics_diffusion"
GRADIENT_GUIDED_DIR = PACKAGE_ROOT / "gradient_guided_generation_only"
TRAINED_MODELS_DIR = PACKAGE_ROOT / "trained_models" / "main_experiment"

GRAPH_SURROGATE_MODEL = TRAINED_MODELS_DIR / "pb_surrogate.json"
GRAPH_SURROGATE_TRAIN_OUTPUT = GRAPH_PHYSICS_DIR / "artifacts" / "surrogate_pb_portable.json"
GRAPH_SURROGATE_METRICS = GRAPH_PHYSICS_DIR / "outputs" / "surrogate_pb_portable_metrics.json"

DIFFUSION_MODEL = TRAINED_MODELS_DIR / "hypergraph_diffusion.json"
DIFFUSION_TRAIN_OUTPUT = GRAPH_DIFFUSION_DIR / "artifacts" / "hypergraph_diffusion_portable.json"
DIFFUSION_TRAINING_SUMMARY = GRAPH_DIFFUSION_DIR / "outputs" / "hypergraph_diffusion_training_summary.json"
DIFFUSION_EVAL_SUMMARY = GRAPH_DIFFUSION_DIR / "outputs" / "hypergraph_diffusion_eval_summary.json"
DIFFUSION_CANDIDATES = GRAPH_DIFFUSION_DIR / "outputs" / "hypergraph_diffusion_candidates.jsonl"
PHYSICS_TYPE_MAP = GRAPH_DIFFUSION_DIR / "configs" / "physics_type_map_default.json"

OBJECTIVE_PREDICTOR_ARTIFACT = TRAINED_MODELS_DIR / "soft_objective_predictor.pt"
OBJECTIVE_PREDICTOR_SUMMARY = TRAINED_MODELS_DIR / "soft_objective_predictor_summary.json"
OBJECTIVE_PREDICTOR_TRAIN_ARTIFACT = GRADIENT_GUIDED_DIR / "artifacts" / "soft_objective_predictor.pt"
OBJECTIVE_PREDICTOR_TRAIN_SUMMARY = GRADIENT_GUIDED_DIR / "outputs" / "soft_objective_predictor_summary.json"
GRADIENT_GUIDED_RESULTS_JSON = GRADIENT_GUIDED_DIR / "outputs" / "gradient_guided_generation_results.json"
GRADIENT_GUIDED_RESULTS_MD = GRADIENT_GUIDED_DIR / "outputs" / "gradient_guided_generation_results.md"
