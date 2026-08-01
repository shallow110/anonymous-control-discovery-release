# NCS Open-Source Release

This repository contains the code and dataset collection for the NCS paper release.

- `NCS_open_source`: main method code, generalization experiment code, smoke tests, and trained main-experiment model artifacts.
- `NCS_open_source_datasets`: the main experiment dataset and four generalization datasets.

The main code expects the dataset folder to sit next to `NCS_open_source`, as it does in this repository.

## System Requirements

Tested environment:

- Operating system: Windows 10, version `10.0.26100`
- Python: `3.8.1`
- NumPy: `1.24.3`
- scikit-learn: `1.3.2`
- Matplotlib: `3.7.4`
- PyTorch: `2.1.1`

Hardware:

- No non-standard hardware is required for installation, smoke tests, or the demo commands below.
- The demo commands are intended to run on CPU.
- A CUDA GPU can be used for longer training runs by changing `--device cpu` to a CUDA device, but GPU hardware is not required for the software demo.

Data access:

- Large CSV datasets are tracked with Git LFS.
- Use `git clone` plus `git lfs pull` to obtain the real CSV files. GitHub's default "Download ZIP" workflow may contain LFS pointer files instead of the full CSV data.

## Installation

The commands below are written for Windows PowerShell.

```powershell
git lfs install
git clone https://github.com/shallow110/anonymous-control-discovery-release.git
cd anonymous-control-discovery-release\NCS_open_source

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Typical installation time on a normal desktop computer is about 5-15 minutes, dominated by the PyTorch wheel download and installation.

## Demo

The demo uses row-limited reads from the released datasets and runs on CPU. It does not run the closed-loop simulator.

### Smoke Tests

```powershell
cd NCS_open_source
python -B tests\smoke_main.py
python -B tests\smoke_generalization.py
```

Expected output:

```text
smoke_main ok | rows=16 | targets=152 | structures=100 | vocab=203 | type_env=22
smoke_generalization ok | tasks=4 | rows={'low_dimensional': 32000, 'planar_quadrotor': 32000, 'unicycle': 32000, 'uav_terminal': 16000} | vocab=17 | feature_dim=25
```

Expected runtime on a normal desktop computer: under 2 minutes after installation.

### Main-Method Generation Demo

This command loads the released trained main-experiment model artifacts and writes a small generated-candidate report.

```powershell
python gradient_guided_generation_only\run_gradient_guided_generation.py `
  --max_rows 8 `
  --k_main 1 `
  --k_extra 1 `
  --sample_steps 1 `
  --proposal_multiplier 1 `
  --device cpu `
  --out_json outputs\demo\gradient_guided_default_model.json `
  --out_md outputs\demo\gradient_guided_default_model.md
```

Expected output files:

- `outputs\demo\gradient_guided_default_model.json`
- `outputs\demo\gradient_guided_default_model.md`

Expected runtime on a normal desktop computer: about 1-5 minutes after installation.

## Instructions for Use

The main-method code reads data from `..\NCS_open_source_datasets\main_experiment` by default. To use a different main-experiment dataset directory, set:

```powershell
$env:NCS_DATA_DIR = "D:\path\to\main_experiment_dataset"
```

The directory must contain:

- `control laws.csv`
- `control_laws_structures.jsonl`

The generalization code reads data from `..\NCS_open_source_datasets\generalization` by default. To use a different generalization dataset root, set:

```powershell
$env:NCS_GENERALIZATION_DATA_DIR = "D:\path\to\generalization_dataset_root"
```

More entry points and smoke-sized training commands are listed in `NCS_open_source\README.md` and `NCS_open_source\OPEN_SOURCE_MANIFEST.md`.

## Reproduction Notes

The released package includes code, datasets, and trained main-experiment model artifacts needed for software review and demo execution. Full quantitative reproduction uses the same training and evaluation entry points listed in `NCS_open_source\OPEN_SOURCE_MANIFEST.md`, with the smoke-sized `--max_rows` and reduced model arguments removed.

For peer review, we recommend first running the smoke tests and main-method generation demo above, then running full training/evaluation on the provided datasets if full manuscript-result reproduction is required.

## License

This repository is released under the MIT License. See `LICENSE`.
