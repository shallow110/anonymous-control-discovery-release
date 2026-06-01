# NCS open-source code

This folder contains the code-only release for the paper method:

- `open_source/graph_physics`: PB quotient / AST graph surrogate.
- `open_source/graph_physics_diffusion`: physically typed hypergraph diffusion.
- `gradient_guided_generation_only`: differentiable objective predictor and gradient-guided generation.
- `generalization/control_symbolic_*`: four cross-system generalization experiments.
- `trained_models/main_experiment`: trained main-experiment model artifacts.

Datasets are intentionally stored outside this code folder. By default the code looks for the sibling folder
`../NCS_open_source_datasets/main_experiment`. You can also set `NCS_DATA_DIR` to the directory that contains the
`control laws.csv` and `control_laws_structures.jsonl` files.

Generalization code reads `../NCS_open_source_datasets/generalization` by default. Set `NCS_GENERALIZATION_DATA_DIR`
to use a different generalization dataset root.

Default evaluation and generation commands load main-experiment artifacts from `trained_models/main_experiment`.


## Install

```powershell
pip install -r requirements.txt
```

## Main smoke commands

```powershell
python tests\smoke_main.py
python open_source\graph_physics\train\train_surrogate.py --max_rows 128 --epochs 1 --batch_size 32 --gnn_embed_dim 8 --gnn_layers 1 --cond_embed_dim 8 --head_hidden 16 --att_struct_dim 16 --target_mode global --device cpu --out_model outputs\smoke\surrogate_smoke.json
python open_source\graph_physics_diffusion\train_hypergraph_diffusion.py --max_rows 24 --epochs 1 --batch_size 8 --diffusion_steps 4 --device cpu --out_model outputs\smoke\diffusion_smoke.json --out_summary outputs\smoke\diffusion_smoke_summary.json
python open_source\graph_physics_diffusion\eval_hypergraph_diffusion.py --model outputs\smoke\diffusion_smoke.json --max_conditions 1 --samples_per_condition 1 --sample_steps 1 --device cpu --out_json outputs\smoke\diffusion_eval_smoke.json --out_candidates outputs\smoke\diffusion_candidates_smoke.jsonl
python gradient_guided_generation_only\train_objective_predictor.py --diffusion_model outputs\smoke\diffusion_smoke.json --out_artifact outputs\smoke\objective_predictor_smoke.pt --out_summary outputs\smoke\objective_predictor_smoke_summary.json --max_rows 24 --epochs 1 --batch_size 8 --embed_dim 8 --gnn_layers 1 --hidden_dim 16 --cond_layers 1 --head_layers 1 --attention_mode none --struct_dim 16 --device cpu
python gradient_guided_generation_only\run_gradient_guided_generation.py --diffusion_model outputs\smoke\diffusion_smoke.json --predictor_artifact outputs\smoke\objective_predictor_smoke.pt --predictor_summary outputs\smoke\objective_predictor_smoke_summary.json --out_json outputs\smoke\gradient_guided_smoke.json --out_md outputs\smoke\gradient_guided_smoke.md --max_rows 24 --k_main 1 --k_extra 1 --sample_steps 1 --proposal_multiplier 1 --device cpu
python tests\smoke_generalization.py
```

Full training uses the same entry points without the smoke-sized `--max_rows` and reduced model arguments.
