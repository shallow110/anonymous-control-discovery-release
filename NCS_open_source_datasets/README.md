# NCS open-source dataset collection

This folder contains the dataset collection needed by the code release:

- `main_experiment/control laws.csv`
- `main_experiment/control_laws_structures.jsonl`
- `generalization/low_dimensional`
- `generalization/planar_quadrotor`
- `generalization/unicycle`
- `generalization/uav_terminal`


The main code in `../NCS_open_source` uses `main_experiment` by default. To use another main dataset directory, set:

```powershell
$env:NCS_DATA_DIR = "D:\path\to\main_dataset_directory"
```

The generalization code uses `generalization` by default. To use another generalization dataset root, set:

```powershell
$env:NCS_GENERALIZATION_DATA_DIR = "D:\path\to\generalization_root"
```
