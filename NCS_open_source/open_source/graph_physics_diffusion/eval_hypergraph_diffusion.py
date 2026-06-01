import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

OPEN_SOURCE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = OPEN_SOURCE_ROOT.parent
for path in (str(PACKAGE_ROOT), str(OPEN_SOURCE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

try:
    import torch
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from graph_physics.typing.grammar import build_node_label_mask
from graph_physics.typing.type_env import TypeEnv
from graph_physics_diffusion.hypergraph_denoiser import HypergraphDiffusionArtifact
from graph_physics_diffusion.hypergraph_noise import mask_state_positions, sample_mask_positions
from graph_physics_diffusion.paper_common import (
    OBJECTIVE_FIELDS,
    SPECIAL_TOKENS,
    group_records_by_condition,
    load_diffusion_records,
    role_token_mask,
)
from project_paths import (
    DIFFUSION_CANDIDATES,
    DIFFUSION_EVAL_SUMMARY,
    DIFFUSION_MODEL,
    GUIDANCE_RUNS_100_CLEAN,
    GUIDANCE_STRUCTS_100,
    PHYSICS_TYPE_MAP,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the portable PB-hypergraph diffusion generator.")
    p.add_argument("--model", type=str, default=str(DIFFUSION_MODEL))
    p.add_argument("--runs_csv", type=str, default=str(GUIDANCE_RUNS_100_CLEAN))
    p.add_argument("--structs_jsonl", type=str, default=str(GUIDANCE_STRUCTS_100))
    p.add_argument("--physics_type_map", type=str, default=str(PHYSICS_TYPE_MAP))
    p.add_argument("--out_json", type=str, default=str(DIFFUSION_EVAL_SUMMARY))
    p.add_argument("--out_candidates", type=str, default=str(DIFFUSION_CANDIDATES))
    p.add_argument("--samples_per_condition", type=int, default=64)
    p.add_argument("--sample_steps", type=int, default=12)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--topk", type=int, default=4)
    p.add_argument("--initial_mask_prob", type=float, default=0.45)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_conditions", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def _strip_private_fields(row: Dict[str, object]) -> Dict[str, object]:
    return {str(key): value for key, value in row.items() if not str(key).startswith("_")}


def _combine_valid_mask(base_state, masked_state, node_id: int, vocab: Sequence[str], type_env: Optional[TypeEnv]) -> np.ndarray:
    valid_mask = np.array(role_token_mask(base_state, node_id, vocab, "MASK"), copy=True)
    target_token = str(base_state.nodes[int(node_id)])
    if type_env is not None:
        valid_mask &= np.asarray(build_node_label_mask(masked_state, node_id, list(vocab), type_env), dtype=bool)
        target_idx = vocab.index(target_token) if target_token in vocab else -1
        if not np.any(valid_mask) or (target_idx >= 0 and not bool(valid_mask[target_idx])):
            valid_mask = role_token_mask(base_state, node_id, vocab, "MASK")
    vocab_index = {tok: idx for idx, tok in enumerate(vocab)}
    for special in SPECIAL_TOKENS:
        idx = vocab_index.get(special)
        if idx is not None:
            valid_mask[int(idx)] = False
    return valid_mask


def _reconstruction_metrics(artifact: HypergraphDiffusionArtifact, records, type_env: Optional[TypeEnv], seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(int(seed))
    total_masked = 0
    total_correct = 0
    total_exact = 0
    coeff_true: List[float] = []
    coeff_pred: List[float] = []
    look_true: List[float] = []
    look_pred: List[float] = []

    vocab = artifact.vocab
    vocab_index = artifact.vocab_index
    alpha_bars = np.asarray(artifact.alpha_bars, dtype=float)

    for record in records:
        base_state = artifact.state_library[record.state_key]["state"]
        positions = sample_mask_positions(base_state, rng, mask_prob=0.35)
        masked_state = mask_state_positions(base_state, positions, mask_token="MASK")
        graph = masked_state.to_graph_data(vocab)
        cond_scaled = artifact._cond_scaled(record.cond)
        param_raw = np.asarray([record.coeff, record.lookahead], dtype=float)
        param_scaled = (param_raw - artifact.param_mean) / artifact.param_std
        t_idx = int(rng.integers(0, len(alpha_bars)))
        alpha_bar = float(alpha_bars[t_idx])
        eps = rng.normal(0.0, 1.0, size=2).astype(np.float32)
        zt = np.sqrt(alpha_bar) * param_scaled + np.sqrt(max(0.0, 1.0 - alpha_bar)) * eps
        cond_t = torch.tensor(cond_scaled, dtype=torch.float32, device=artifact.device)
        z_t = torch.tensor(zt, dtype=torch.float32, device=artifact.device)
        t_norm = torch.tensor([float(t_idx) / float(max(1, len(alpha_bars) - 1))], dtype=torch.float32, device=artifact.device)
        with torch.no_grad():
            logits_t, eps_t = artifact.model(graph, cond_t, z_t, t_norm)
        logits = logits_t.detach().cpu().numpy()
        eps_pred = eps_t.detach().cpu().numpy()

        preds = []
        for pos in positions:
            valid_mask = _combine_valid_mask(base_state, masked_state, int(pos), vocab, type_env)
            node_logits = np.array(logits[int(pos)], copy=True)
            node_logits[~valid_mask] = -1.0e9
            preds.append(int(np.argmax(node_logits)))
        targets = [int(vocab_index[base_state.nodes[int(pos)]]) for pos in positions]
        correct = sum(int(p == t) for p, t in zip(preds, targets))
        total_correct += correct
        total_masked += len(positions)
        total_exact += int(correct == len(positions))

        z0_hat = (zt - np.sqrt(max(0.0, 1.0 - alpha_bar)) * eps_pred) / max(1.0e-6, np.sqrt(alpha_bar))
        param_hat = z0_hat * artifact.param_std + artifact.param_mean
        coeff_true.append(float(param_raw[0]))
        look_true.append(float(param_raw[1]))
        coeff_pred.append(float(param_hat[0]))
        look_pred.append(float(param_hat[1]))

    def _r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        denom = float(np.sum((yt - np.mean(yt)) ** 2))
        if denom <= 1.0e-12:
            return 1.0
        return 1.0 - float(np.sum((yt - yp) ** 2)) / denom

    coeff_r2 = _r2(coeff_true, coeff_pred)
    lookahead_r2 = _r2(look_true, look_pred)
    return {
        "masked_token_acc": float(total_correct) / max(1, total_masked),
        "exact_match_rate": float(total_exact) / max(1, len(records)),
        "coeff_r2": coeff_r2,
        "lookahead_r2": lookahead_r2,
        "param_r2_mean": float(np.mean([coeff_r2, lookahead_r2])),
    }


def _median(values: Sequence[float]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None
    return float(np.median(vals))


def main() -> None:
    args = _parse_args()
    artifact = HypergraphDiffusionArtifact.load(args.model, device=args.device)
    type_env = TypeEnv.from_json(args.physics_type_map) if args.physics_type_map else None
    dataset = load_diffusion_records(
        runs_csv=args.runs_csv,
        structs_jsonl=args.structs_jsonl,
        objective_weights=np.ones(len(OBJECTIVE_FIELDS), dtype=float),
    )
    records = dataset["records"]
    condition_groups = group_records_by_condition(records)

    val_keys = set(str(v) for v in artifact.payload.get("split", {}).get("val_state_keys", []))
    val_records = [record for record in records if record.state_key in val_keys]
    recon = _reconstruction_metrics(artifact, val_records, type_env, seed=int(args.seed))

    condition_keys = sorted(condition_groups.keys())
    if args.max_conditions and len(condition_keys) > int(args.max_conditions):
        condition_keys = condition_keys[: int(args.max_conditions)]

    all_candidates: List[Dict[str, object]] = []
    per_condition: List[Dict[str, object]] = []
    for cond_idx, cond_key in enumerate(condition_keys):
        group = condition_groups[cond_key]
        cond = group[0].cond
        candidates = artifact.sample_candidates(
            cond=cond,
            num_samples=int(args.samples_per_condition),
            seed=int(args.seed) + cond_idx,
            type_env=type_env,
            steps=int(args.sample_steps) if int(args.sample_steps) > 0 else None,
            temperature=float(args.temperature),
            topk=int(args.topk),
            initial_mask_prob=float(args.initial_mask_prob),
        )
        valid_candidates = [cand for cand in candidates if bool(cand["valid"])]
        unique_valid = len({str(cand["signature"]) for cand in valid_candidates})
        novel_valid = len({str(cand["signature"]) for cand in valid_candidates if bool(cand["novel"])})
        for sample_idx, cand in enumerate(candidates):
            row = _strip_private_fields(dict(cand))
            row["condition_key"] = cond_key
            row["sample_idx"] = int(sample_idx)
            all_candidates.append(row)

        per_condition.append(
            {
                "condition_key": cond_key,
                "speed": float(cond[0]),
                "pitch_deg": float(cond[1]),
                "noise_level": float(cond[2]),
                "validity": float(sum(int(c["valid"]) for c in candidates)) / max(1, len(candidates)),
                "unique_valid": int(unique_valid),
                "novel_valid": int(novel_valid),
            }
        )

    summary = {
        "model": str(Path(args.model)),
        "samples_per_condition": int(args.samples_per_condition),
        "conditions_evaluated": len(per_condition),
        "reconstruction": recon,
        "generation": {
            "median_validity": _median([row["validity"] for row in per_condition]),
            "median_unique_valid": _median([row["unique_valid"] for row in per_condition]),
            "median_novel_valid": _median([row["novel_valid"] for row in per_condition]),
        },
        "per_condition": per_condition,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")

    out_candidates = Path(args.out_candidates)
    out_candidates.parent.mkdir(parents=True, exist_ok=True)
    with out_candidates.open("w", encoding="utf-8") as f:
        for row in all_candidates:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    print(json.dumps(summary["reconstruction"], ensure_ascii=True))
    print(json.dumps(summary["generation"], ensure_ascii=True))
    print(f"Saved diffusion eval summary to {out_json}")
    print(f"Saved generated candidates to {out_candidates}")


if __name__ == "__main__":
    main()
