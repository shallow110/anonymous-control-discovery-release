from __future__ import annotations

import os
from pathlib import Path


GENERALIZATION_ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = GENERALIZATION_ROOT.parent
DEFAULT_DATA_ROOT = PACKAGE_ROOT.parent / "NCS_open_source_datasets" / "generalization"


def data_root() -> Path:
    env_dir = os.environ.get("NCS_GENERALIZATION_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_DATA_ROOT


def dataset_dir(task_name: str) -> Path:
    return data_root() / task_name


def output_dir(task_name: str) -> Path:
    return PACKAGE_ROOT / "outputs" / "generalization" / task_name


def artifact_dir(task_name: str) -> Path:
    return output_dir(task_name) / "artifacts"
