import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OPEN_SOURCE_ROOT = ROOT / "open_source"
for path in (str(ROOT), str(OPEN_SOURCE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from open_source.graph_physics.typing.type_env import TypeEnv
from open_source.graph_physics_diffusion.hypergraph_denoiser import HypergraphDiffusionArtifact
from gradient_guided_generation_only.experiment_common import (
    best_of_k_from_candidates,
    load_experiment_dataset,
    objective_oracle,
    save_json,
)
from gradient_guided_generation_only.guided_generation import (
    ObjectivePredictorArtifact,
    sample_gradient_guided_candidates,
)
from project_paths import (
    DIFFUSION_MODEL,
    GRADIENT_GUIDED_RESULTS_JSON,
    GRADIENT_GUIDED_RESULTS_MD,
    GUIDANCE_RUNS_100_CLEAN,
    GUIDANCE_STRUCTS_100,
    OBJECTIVE_PREDICTOR_ARTIFACT,
    OBJECTIVE_PREDICTOR_SUMMARY,
    PHYSICS_TYPE_MAP,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run only the gradient-guided generation method.")
    p.add_argument(
        "--runs_csv",
        type=str,
        default=str(GUIDANCE_RUNS_100_CLEAN),
    )
    p.add_argument(
        "--structs_jsonl",
        type=str,
        default=str(GUIDANCE_STRUCTS_100),
    )
    p.add_argument(
        "--diffusion_model",
        type=str,
        default=str(DIFFUSION_MODEL),
    )
    p.add_argument(
        "--physics_type_map",
        type=str,
        default=str(PHYSICS_TYPE_MAP),
    )
    p.add_argument(
        "--predictor_artifact",
        type=str,
        default=str(OBJECTIVE_PREDICTOR_ARTIFACT),
    )
    p.add_argument(
        "--predictor_summary",
        type=str,
        default=str(OBJECTIVE_PREDICTOR_SUMMARY),
    )
    p.add_argument(
        "--out_json",
        type=str,
        default=str(GRADIENT_GUIDED_RESULTS_JSON),
    )
    p.add_argument(
        "--out_md",
        type=str,
        default=str(GRADIENT_GUIDED_RESULTS_MD),
    )
    p.add_argument("--k_main", type=int, default=64)
    p.add_argument("--k_extra", type=int, default=10)
    p.add_argument("--max_rows", type=int, default=0)
    p.add_argument("--sample_steps", type=int, default=12)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--topk", type=int, default=4)
    p.add_argument("--initial_mask_prob", type=float, default=0.45)
    p.add_argument("--proposal_multiplier", type=int, default=3)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guidance_scale", type=float, default=0.4)
    p.add_argument("--param_step", type=float, default=0.05)
    p.add_argument("--tune_guidance", action="store_true")
    return p.parse_args()


def _strip_private_fields(row: Dict[str, object]) -> Dict[str, object]:
    return {str(key): value for key, value in row.items() if not str(key).startswith("_")}


def _ensure_predictor(args: argparse.Namespace) -> Dict[str, object]:
    artifact = Path(args.predictor_artifact)
    summary = Path(args.predictor_summary)
    if artifact.exists() and summary.exists():
        payload = json.loads(summary.read_text(encoding="utf-8-sig"))
        payload["model_path"] = str(args.predictor_artifact)
        return payload
    cmd = [
        sys.executable,
        str(ROOT / "gradient_guided_generation_only" / "train_objective_predictor.py"),
        "--runs_csv",
        str(args.runs_csv),
        "--structs_jsonl",
        str(args.structs_jsonl),
        "--diffusion_model",
        str(args.diffusion_model),
        "--out_artifact",
        str(args.predictor_artifact),
        "--out_summary",
        str(args.predictor_summary),
        "--device",
        str(args.device),
        "--max_rows",
        str(args.max_rows),
    ]
    subprocess.run(cmd, check=True)
    payload = json.loads(summary.read_text(encoding="utf-8-sig"))
    payload["model_path"] = str(args.predictor_artifact)
    return payload


def _heldout_drop_pct(rows: List[Dict[str, object]], key_name: str = "pred_bok_64") -> Optional[float]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        group_key = f"{float(row['speed']):.6g}|{float(row['pitch_deg']):.6g}"
        grouped.setdefault(group_key, []).append(row)
    drops: List[float] = []
    for group_rows in grouped.values():
        low = None
        high = None
        for row in sorted(group_rows, key=lambda item: float(item["noise_level"])):
            if row.get(key_name) is None:
                continue
            if low is None:
                low = float(row[key_name])
            high = float(row[key_name])
        if low is None or high is None or low <= 1.0e-12:
            continue
        drops.append(100.0 * (high - low) / low)
    if not drops:
        return None
    return float(np.median(drops))


def _evaluate_gradient_guided(
    dataset,
    diffusion: HypergraphDiffusionArtifact,
    type_env: TypeEnv,
    predictor: ObjectivePredictorArtifact,
    args: argparse.Namespace,
    guidance_scale: float,
    param_step: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for cond_idx, cond_key in enumerate(dataset.conditions):
        cond_records = dataset.per_condition_records[cond_key]
        cond = cond_records[0].cond
        candidates = sample_gradient_guided_candidates(
            artifact=diffusion,
            cond=cond,
            num_samples=max(int(args.k_main), int(args.k_extra)),
            seed=int(args.seed) + 97 * cond_idx,
            type_env=type_env,
            predictor=predictor,
            guidance_scale=float(guidance_scale),
            param_step=float(param_step),
            sample_steps=int(args.sample_steps),
            temperature=float(args.temperature),
            topk=int(args.topk),
            initial_mask_prob=float(args.initial_mask_prob),
            proposal_multiplier=int(args.proposal_multiplier),
        )
        generated = []
        for sample_idx, cand in enumerate(candidates):
            row = _strip_private_fields(dict(cand))
            row["objective"] = float(row["pred_objective"])
            row["sample_idx"] = int(sample_idx)
            generated.append(row)
        oracle = objective_oracle(cond_records)
        pred_bok_64 = best_of_k_from_candidates(generated[: int(args.k_main)])
        pred_bok_10 = best_of_k_from_candidates(generated[: int(args.k_extra)])
        rows.append(
            {
                "condition_key": cond_key,
                "speed": float(cond[0]),
                "pitch_deg": float(cond[1]),
                "noise_level": float(cond[2]),
                "validity": float(sum(int(c["valid"]) for c in generated)) / max(1, len(generated)),
                "unique_valid": len({str(c["signature"]) for c in generated if bool(c["valid"])}),
                "novel_valid": len(
                    {str(c["signature"]) for c in generated if bool(c["valid"]) and bool(c.get("novel", False))}
                ),
                "dataset_oracle_best": oracle,
                "pred_bok_64": pred_bok_64,
                "pred_bok_10": pred_bok_10,
                "candidates": generated,
            }
        )
    return rows


def _median_metric(rows: List[Dict[str, object]], name: str) -> Optional[float]:
    vals = [float(row[name]) for row in rows if row.get(name) is not None]
    if not vals:
        return None
    return float(np.median(vals))


def _fmt(value: Optional[object]) -> str:
    if value is None:
        return "-"
    try:
        v = float(value)
    except Exception:
        return str(value)
    if np.isnan(v):
        return "-"
    if abs(v) >= 100.0:
        return f"{v:.2f}"
    if abs(v) >= 10.0:
        return f"{v:.3f}"
    return f"{v:.4f}"


def _write_markdown(path: str, predictor_summary: Dict[str, object], tuned_guidance: Dict[str, float], rows: List[Dict[str, object]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Gradient-guided generation results",
        "",
        "## Predictor",
        "",
        f"- Validation `R2`: `{float(predictor_summary['val_eval']['r2']):.6f}`",
        f"- Validation `MAE`: `{float(predictor_summary['val_eval']['mae']):.6f}`",
        f"- Predictor artifact: `{predictor_summary['model_path']}`",
        "",
        "## Generation summary",
        "",
        f"- `guidance_scale = {tuned_guidance['guidance_scale']}`",
        f"- `param_step = {tuned_guidance['param_step']}`",
        f"- Median predicted `BoK@64`: `{_fmt(_median_metric(rows, 'pred_bok_64'))}`",
        f"- Median predicted `BoK@10`: `{_fmt(_median_metric(rows, 'pred_bok_10'))}`",
        f"- Median validity: `{_fmt(_median_metric(rows, 'validity'))}`",
        f"- Median novel-valid count: `{_fmt(_median_metric(rows, 'novel_valid'))}`",
        f"- Held-out drop (%): `{_fmt(_heldout_drop_pct(rows, 'pred_bok_64'))}`",
        "",
        "## Per-condition results",
        "",
        "| Condition | Validity | Unique valid | Novel valid | Dataset oracle | Predicted BoK@64 | Predicted BoK@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        cond_label = f"spd={float(row['speed']):.0f}, pitch={float(row['pitch_deg']):.0f}, noise={float(row['noise_level']):.0f}"
        lines.append(
            f"| {cond_label} | "
            f"{_fmt(row.get('validity'))} | "
            f"{_fmt(row.get('unique_valid'))} | "
            f"{_fmt(row.get('novel_valid'))} | "
            f"{_fmt(row.get('dataset_oracle_best'))} | "
            f"{_fmt(row.get('pred_bok_64'))} | "
            f"{_fmt(row.get('pred_bok_10'))} |"
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    predictor_summary = _ensure_predictor(args)
    dataset = load_experiment_dataset(args.runs_csv, args.structs_jsonl, max_rows=int(args.max_rows))
    diffusion = HypergraphDiffusionArtifact.load(args.diffusion_model, device=args.device)
    type_env = TypeEnv.from_json(args.physics_type_map)
    predictor = ObjectivePredictorArtifact.load(args.predictor_artifact, device=args.device)

    tuned_guidance = {"guidance_scale": float(args.guidance_scale), "param_step": float(args.param_step)}
    if args.tune_guidance:
        grid = [
            {"guidance_scale": 0.4, "param_step": 0.05},
            {"guidance_scale": 0.6, "param_step": 0.08},
            {"guidance_scale": 0.8, "param_step": 0.08},
            {"guidance_scale": 0.8, "param_step": 0.12},
            {"guidance_scale": 1.0, "param_step": 0.10},
        ]
        best_cfg = tuned_guidance
        best_score = None
        for cfg in grid:
            rows = _evaluate_gradient_guided(
                dataset=dataset,
                diffusion=diffusion,
                type_env=type_env,
                predictor=predictor,
                args=args,
                guidance_scale=float(cfg["guidance_scale"]),
                param_step=float(cfg["param_step"]),
            )
            score = _median_metric(rows, "pred_bok_64")
            if score is not None and (best_score is None or float(score) < float(best_score)):
                best_score = float(score)
                best_cfg = dict(cfg)
        tuned_guidance = best_cfg

    rows = _evaluate_gradient_guided(
        dataset=dataset,
        diffusion=diffusion,
        type_env=type_env,
        predictor=predictor,
        args=args,
        guidance_scale=float(tuned_guidance["guidance_scale"]),
        param_step=float(tuned_guidance["param_step"]),
    )

    payload = {
        "predictor_summary": predictor_summary,
        "tuned_guidance": tuned_guidance,
        "summary": {
            "median_validity": _median_metric(rows, "validity"),
            "median_unique_valid": _median_metric(rows, "unique_valid"),
            "median_novel_valid": _median_metric(rows, "novel_valid"),
            "median_pred_bok_64": _median_metric(rows, "pred_bok_64"),
            "median_pred_bok_10": _median_metric(rows, "pred_bok_10"),
            "heldout_drop_pct": _heldout_drop_pct(rows, "pred_bok_64"),
        },
        "per_condition_rows": rows,
    }
    save_json(args.out_json, payload)
    _write_markdown(args.out_md, predictor_summary, tuned_guidance, rows)
    print(f"Saved result json to {args.out_json}")
    print(f"Saved result markdown to {args.out_md}")


if __name__ == "__main__":
    main()
