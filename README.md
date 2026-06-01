# NCS Open-Source Release

This repository contains the code and dataset collection for the NCS paper release.

- `NCS_open_source`: main method code, generalization experiment code, smoke tests, and trained main-experiment model artifacts.
- `NCS_open_source_datasets`: the main experiment dataset and four generalization datasets.

The main code expects the dataset folder to sit next to `NCS_open_source`, as it does in this repository.

## Quick Check

```powershell
cd NCS_open_source
pip install -r requirements.txt
python tests\smoke_main.py
python tests\smoke_generalization.py
```

Large CSV files are tracked with Git LFS.
