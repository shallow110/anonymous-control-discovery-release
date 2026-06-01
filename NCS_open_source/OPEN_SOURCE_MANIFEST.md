# Open-source Manifest

## Included

- `open_source/graph_physics`: symbolic law parsing, PB quotient hypergraph construction, graph surrogate model, training and evaluation entry points.
- `open_source/graph_physics_diffusion`: typed hypergraph diffusion model, training entry point, and generation/reconstruction evaluation without closed-loop simulation.
- `gradient_guided_generation_only`: differentiable objective predictor and predictor-guided symbolic generation.
- `generalization/control_symbolic_richer`: low-dimensional benchmark generalization experiment.
- `generalization/control_symbolic_quad_richer`: planar quadrotor generalization experiment.
- `generalization/control_symbolic_unicycle`: nonholonomic unicycle generalization experiment.
- `generalization/control_symbolic_uav_terminal`: terminal UAV generalization experiment.
- `generalization/control_symbolic_quad`, `generalization/control_symbolic_graph`, `generalization/baseline`, `generalization/graph_baseline` and `generalization/graph_physics`: shared generalization utilities.
- `trained_models/main_experiment`: trained main-experiment model artifacts used by the default evaluation and generation entry points.
- `tests`: smoke tests for the main method and the generalization code.
- `project_paths.py`: release-local data path discovery. The default main dataset path is `../NCS_open_source_datasets/main_experiment`; `NCS_DATA_DIR` can override it.
- `generalization/generalization_paths.py`: release-local generalization data path discovery. The default root is `../NCS_open_source_datasets/generalization`; `NCS_GENERALIZATION_DATA_DIR` can override it.

## Excluded

- Closed-loop simulator code.
- Paper source files, figures, PDFs and LaTeX build files.
- Experiment result folders, caches and intermediate checkpoints outside `trained_models/main_experiment`.
- `__pycache__`, `.pyc`, `outputs` and generated smoke-test files.

## Verified

The following commands were run successfully from `NCS_open_source`:

```powershell
python -B tests\smoke_main.py
python -B tests\smoke_generalization.py
python open_source\graph_physics\train\train_surrogate.py --max_rows 128 --epochs 1 --batch_size 32 --gnn_embed_dim 8 --gnn_layers 1 --cond_embed_dim 8 --head_hidden 16 --att_struct_dim 16 --target_mode global --device cpu --out_model outputs\smoke\surrogate_smoke.json
python open_source\graph_physics_diffusion\train_hypergraph_diffusion.py --max_rows 24 --epochs 1 --batch_size 8 --diffusion_steps 4 --device cpu --out_model outputs\smoke\diffusion_smoke.json --out_summary outputs\smoke\diffusion_smoke_summary.json
python open_source\graph_physics_diffusion\eval_hypergraph_diffusion.py --model outputs\smoke\diffusion_smoke.json --max_conditions 1 --samples_per_condition 1 --sample_steps 1 --device cpu --out_json outputs\smoke\diffusion_eval_smoke.json --out_candidates outputs\smoke\diffusion_candidates_smoke.jsonl
python gradient_guided_generation_only\train_objective_predictor.py --diffusion_model outputs\smoke\diffusion_smoke.json --out_artifact outputs\smoke\objective_predictor_smoke.pt --out_summary outputs\smoke\objective_predictor_smoke_summary.json --max_rows 24 --epochs 1 --batch_size 8 --embed_dim 8 --gnn_layers 1 --hidden_dim 16 --cond_layers 1 --head_layers 1 --attention_mode none --struct_dim 16 --device cpu
python gradient_guided_generation_only\run_gradient_guided_generation.py --diffusion_model outputs\smoke\diffusion_smoke.json --predictor_artifact outputs\smoke\objective_predictor_smoke.pt --predictor_summary outputs\smoke\objective_predictor_smoke_summary.json --out_json outputs\smoke\gradient_guided_smoke.json --out_md outputs\smoke\gradient_guided_smoke.md --max_rows 24 --k_main 1 --k_extra 1 --sample_steps 1 --proposal_multiplier 1 --device cpu
python gradient_guided_generation_only\run_gradient_guided_generation.py --max_rows 8 --k_main 1 --k_extra 1 --sample_steps 1 --proposal_multiplier 1 --device cpu --out_json outputs\smoke\gradient_guided_default_model.json --out_md outputs\smoke\gradient_guided_default_model.md
```

Generated `outputs/` and Python cache directories were removed after verification.
