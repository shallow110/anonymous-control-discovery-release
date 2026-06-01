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
    import torch.nn.functional as F
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from graph_physics.graph.pb_hypergraph import build_vocab
from graph_physics.typing.grammar import build_node_label_mask
from graph_physics.typing.type_env import TypeEnv
from graph_physics_diffusion.hypergraph_model import HypergraphDenoiserConfig, HypergraphDenoiserTorch
from graph_physics_diffusion.hypergraph_noise import mask_state_positions, sample_mask_positions
from graph_physics_diffusion.paper_common import (
    OBJECTIVE_FIELDS,
    SPECIAL_TOKENS,
    load_diffusion_records,
    role_token_mask,
    split_state_keys,
    state_to_dict,
)
from project_paths import (
    DIFFUSION_TRAIN_OUTPUT,
    DIFFUSION_TRAINING_SUMMARY,
    GUIDANCE_RUNS_100_CLEAN,
    GUIDANCE_STRUCTS_100,
    PHYSICS_TYPE_MAP,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the portable PB-hypergraph diffusion generator.")
    p.add_argument("--runs_csv", type=str, default=str(GUIDANCE_RUNS_100_CLEAN))
    p.add_argument("--structs_jsonl", type=str, default=str(GUIDANCE_STRUCTS_100))
    p.add_argument("--out_model", type=str, default=str(DIFFUSION_TRAIN_OUTPUT))
    p.add_argument("--out_summary", type=str, default=str(DIFFUSION_TRAINING_SUMMARY))
    p.add_argument("--physics_type_map", type=str, default=str(PHYSICS_TYPE_MAP))
    p.add_argument("--max_rows", type=int, default=0)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--mask_prob", type=float, default=0.35)
    p.add_argument("--diffusion_steps", type=int, default=24)
    p.add_argument("--beta_start", type=float, default=1.0e-4)
    p.add_argument("--beta_end", type=float, default=2.0e-2)
    p.add_argument("--learning_rate", type=float, default=3.0e-4)
    p.add_argument("--weight_decay", type=float, default=1.0e-5)
    p.add_argument("--param_weight", type=float, default=0.35)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--val_fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--patience", type=int, default=4)
    return p.parse_args()


def _select_device(requested: str) -> torch.device:
    req = (requested or "auto").lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


def _noise_schedule(steps: int, beta_start: float, beta_end: float) -> Dict[str, np.ndarray]:
    betas = np.linspace(float(beta_start), float(beta_end), max(1, int(steps)), dtype=float)
    betas = np.clip(betas, 1.0e-8, 0.999)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    return {"betas": betas, "alphas": alphas, "alpha_bars": alpha_bars}


def _combine_valid_mask(
    base_state,
    masked_state,
    node_id: int,
    vocab: Sequence[str],
    mask_token: str,
    type_env: Optional[TypeEnv],
) -> np.ndarray:
    valid_mask = np.array(role_token_mask(base_state, node_id, vocab, mask_token), copy=True)
    target_token = str(base_state.nodes[int(node_id)])
    if type_env is not None:
        valid_mask &= np.asarray(build_node_label_mask(masked_state, node_id, list(vocab), type_env), dtype=bool)
        target_idx = vocab.index(target_token) if target_token in vocab else -1
        if not np.any(valid_mask) or (target_idx >= 0 and not bool(valid_mask[target_idx])):
            valid_mask = role_token_mask(base_state, node_id, vocab, mask_token)
    vocab_index = {tok: idx for idx, tok in enumerate(vocab)}
    for special in SPECIAL_TOKENS:
        tok_idx = vocab_index.get(special)
        if tok_idx is not None:
            valid_mask[int(tok_idx)] = False
    return valid_mask


def _batch_step(
    records,
    state_library,
    model,
    optimizer,
    vocab,
    cond_mean,
    cond_std,
    param_mean,
    param_std,
    alpha_bars_t,
    args,
    type_env,
    device,
    rng,
    train: bool,
) -> Dict[str, float]:
    total_loss = 0.0
    total_token = 0
    correct_token = 0
    exact_match = 0
    param_true: List[np.ndarray] = []
    param_pred: List[np.ndarray] = []
    batches = 0

    indices = np.arange(len(records))
    if train:
        rng.shuffle(indices)
    batch_size = max(1, int(args.batch_size))

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        if train:
            optimizer.zero_grad(set_to_none=True)
        losses = []

        for row_idx in batch_idx:
            record = records[int(row_idx)]
            base_state = state_library[record.state_key]["state"]
            positions = sample_mask_positions(base_state, rng, float(args.mask_prob))
            masked_state = mask_state_positions(base_state, positions, mask_token="MASK")
            graph = masked_state.to_graph_data(vocab)

            cond_raw = np.asarray(record.cond, dtype=float)
            cond_scaled = (cond_raw - cond_mean) / cond_std
            param_raw = np.asarray([record.coeff, record.lookahead], dtype=float)
            param_scaled = (param_raw - param_mean) / param_std

            t_idx = int(rng.integers(0, int(alpha_bars_t.numel())))
            alpha_bar = alpha_bars_t[int(t_idx)]
            eps = torch.randn(2, dtype=torch.float32, device=device)
            z0_t = torch.tensor(param_scaled, dtype=torch.float32, device=device)
            zt = torch.sqrt(alpha_bar) * z0_t + torch.sqrt(1.0 - alpha_bar) * eps
            cond_t = torch.tensor(cond_scaled, dtype=torch.float32, device=device)
            t_norm = torch.tensor(
                [float(t_idx) / float(max(1, int(alpha_bars_t.numel()) - 1))],
                dtype=torch.float32,
                device=device,
            )

            logits, eps_pred = model(graph, cond_t, zt, t_norm)
            masked_pos = [int(v) for v in positions]
            masked_pos_t = torch.tensor(masked_pos, dtype=torch.long, device=device)
            target_idx = torch.tensor(
                [vocab.index(base_state.nodes[pos]) for pos in masked_pos],
                dtype=torch.long,
                device=device,
            )
            masked_logits = logits.index_select(0, masked_pos_t)
            masks = [
                _combine_valid_mask(base_state, masked_state, pos, vocab, "MASK", type_env)
                for pos in masked_pos
            ]
            mask_t = torch.tensor(np.stack(masks, axis=0), dtype=torch.bool, device=device)
            masked_logits = masked_logits.masked_fill(~mask_t, -1.0e9)
            token_loss = F.cross_entropy(masked_logits, target_idx)
            eps_loss = F.mse_loss(eps_pred, eps)
            loss = token_loss + float(args.param_weight) * eps_loss
            losses.append(loss)

            pred_idx = masked_logits.argmax(dim=1)
            correct = int((pred_idx == target_idx).sum().item())
            correct_token += correct
            total_token += int(len(masked_pos))
            exact_match += int(correct == len(masked_pos))

            alpha_bar_val = float(alpha_bar.detach().cpu().item())
            z0_hat = (zt.detach().cpu().numpy() - np.sqrt(max(0.0, 1.0 - alpha_bar_val)) * eps_pred.detach().cpu().numpy()) / max(
                1.0e-6, np.sqrt(alpha_bar_val)
            )
            param_true.append(param_raw)
            param_pred.append(z0_hat * param_std + param_mean)

        batch_loss = torch.stack(losses).mean()
        if train:
            batch_loss.backward()
            if float(args.grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()
        total_loss += float(batch_loss.detach().cpu().item())
        batches += 1

    params_true = np.stack(param_true, axis=0) if param_true else np.zeros((0, 2), dtype=float)
    params_pred = np.stack(param_pred, axis=0) if param_pred else np.zeros((0, 2), dtype=float)
    param_r2 = []
    for dim in range(2):
        if params_true.shape[0] == 0:
            param_r2.append(float("nan"))
            continue
        y_true = params_true[:, dim]
        y_pred = params_pred[:, dim]
        denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if denom <= 1.0e-12:
            param_r2.append(1.0)
        else:
            resid = float(np.sum((y_true - y_pred) ** 2))
            param_r2.append(1.0 - resid / denom)

    return {
        "loss": total_loss / max(1, batches),
        "masked_token_acc": float(correct_token) / max(1, total_token),
        "exact_match_rate": float(exact_match) / max(1, len(records)),
        "coeff_r2": float(param_r2[0]),
        "lookahead_r2": float(param_r2[1]),
        "param_r2_mean": float(np.nanmean(param_r2)) if param_r2 else float("nan"),
    }


def main() -> None:
    args = _parse_args()
    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))

    dataset = load_diffusion_records(
        runs_csv=args.runs_csv,
        structs_jsonl=args.structs_jsonl,
        objective_weights=np.ones(len(OBJECTIVE_FIELDS), dtype=float),
        max_rows=int(args.max_rows),
    )
    records = dataset["records"]
    state_library = dataset["state_library"]
    train_keys, val_keys = split_state_keys([record.state_key for record in records], seed=int(args.seed), val_fraction=float(args.val_fraction))
    train_set = set(train_keys)
    train_records = [record for record in records if record.state_key in train_set]
    val_records = [record for record in records if record.state_key not in train_set]
    if not val_records:
        raise RuntimeError("Validation split is empty.")

    all_exprs = [expr for entry in state_library.values() for expr in entry["expressions"]]
    vocab = build_vocab(all_exprs)
    if "MASK" not in vocab:
        vocab = sorted(vocab + ["MASK"])

    cond_train = np.asarray([record.cond for record in train_records], dtype=float)
    cond_mean = cond_train.mean(axis=0)
    cond_std = np.where(cond_train.std(axis=0) > 0, cond_train.std(axis=0), 1.0)
    params_train = np.asarray([[record.coeff, record.lookahead] for record in train_records], dtype=float)
    param_mean = params_train.mean(axis=0)
    param_std = np.where(params_train.std(axis=0) > 0, params_train.std(axis=0), 1.0)

    config = HypergraphDenoiserConfig(cond_dim=3, seed=int(args.seed))
    model = HypergraphDenoiserTorch(vocab_size=len(vocab), config=config).to(_select_device(args.device))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    schedule = _noise_schedule(int(args.diffusion_steps), args.beta_start, args.beta_end)
    device = next(model.parameters()).device
    alpha_bars_t = torch.tensor(schedule["alpha_bars"], dtype=torch.float32, device=device)
    type_env = TypeEnv.from_json(args.physics_type_map) if args.physics_type_map else None

    best_val = None
    best_payload = None
    best_epoch = 0
    history: List[Dict[str, float]] = []
    wait = 0

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        train_metrics = _batch_step(
            records=train_records,
            state_library=state_library,
            model=model,
            optimizer=optimizer,
            vocab=vocab,
            cond_mean=cond_mean,
            cond_std=cond_std,
            param_mean=param_mean,
            param_std=param_std,
            alpha_bars_t=alpha_bars_t,
            args=args,
            type_env=type_env,
            device=device,
            rng=np.random.default_rng(int(args.seed) + epoch),
            train=True,
        )

        model.eval()
        with torch.no_grad():
            val_metrics = _batch_step(
                records=val_records,
                state_library=state_library,
                model=model,
                optimizer=optimizer,
                vocab=vocab,
                cond_mean=cond_mean,
                cond_std=cond_std,
                param_mean=param_mean,
                param_std=param_std,
                alpha_bars_t=alpha_bars_t,
                args=args,
                type_env=type_env,
                device=device,
                rng=np.random.default_rng(1000 + int(args.seed) + epoch),
                train=False,
            )

        summary = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_masked_token_acc": train_metrics["masked_token_acc"],
            "train_exact_match_rate": train_metrics["exact_match_rate"],
            "train_param_r2_mean": train_metrics["param_r2_mean"],
            "val_loss": val_metrics["loss"],
            "val_masked_token_acc": val_metrics["masked_token_acc"],
            "val_exact_match_rate": val_metrics["exact_match_rate"],
            "val_coeff_r2": val_metrics["coeff_r2"],
            "val_lookahead_r2": val_metrics["lookahead_r2"],
            "val_param_r2_mean": val_metrics["param_r2_mean"],
        }
        history.append(summary)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_metrics['loss']:.5f} val_loss={val_metrics['loss']:.5f} | "
            f"val_token_acc={val_metrics['masked_token_acc']:.4f} val_param_r2={val_metrics['param_r2_mean']:.4f}"
        )

        score = float(val_metrics["loss"]) - 0.05 * float(val_metrics["masked_token_acc"]) - 0.02 * float(val_metrics["param_r2_mean"])
        if best_val is None or score < best_val:
            best_val = score
            best_epoch = epoch
            best_payload = {
                "arch": "hypergraph_diffusion",
                "paper_mode": "pb_hypergraph_typed_coupled_diffusion",
                "mask_token": "MASK",
                "vocab": vocab,
                "cond_mean": cond_mean.tolist(),
                "cond_std": cond_std.tolist(),
                "param_mean": param_mean.tolist(),
                "param_std": param_std.tolist(),
                "betas": schedule["betas"].tolist(),
                "alphas": schedule["alphas"].tolist(),
                "alpha_bars": schedule["alpha_bars"].tolist(),
                "coeff_grid": list(dataset["coeff_grid"]),
                "lookahead_grid": list(dataset["lookahead_grid"]),
                "train_signatures": sorted({state_library[key]["signature"] for key in train_keys}),
                "state_library": {
                    key: {
                        "state_key": value["state_key"],
                        "control_law_id": value.get("control_law_id") or value.get("guidance_name"),
                        "coeff": value["coeff"],
                        "lookahead": value["lookahead"],
                        "expressions": value["expressions"],
                        "signature": value["signature"],
                        "state": state_to_dict(value["state"]),
                    }
                    for key, value in state_library.items()
                },
                "split": {
                    "train_state_keys": train_keys,
                    "val_state_keys": val_keys,
                },
                "model": model.to_payload(),
            }
            wait = 0
        else:
            wait += 1
            if wait >= int(args.patience):
                break

    if best_payload is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_model.write_text(json.dumps(best_payload, ensure_ascii=True), encoding="utf-8")

    out_summary = Path(args.out_summary)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "runs_csv": str(Path(args.runs_csv)),
        "structs_jsonl": str(Path(args.structs_jsonl)),
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "unique_states": len(state_library),
        "train_state_count": len(train_keys),
        "val_state_count": len(val_keys),
        "best_epoch": best_epoch,
        "best_checkpoint": str(out_model),
        "history": history,
    }
    out_summary.write_text(json.dumps(summary_payload, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"Saved diffusion model to {out_model}")
    print(f"Saved training summary to {out_summary}")


if __name__ == "__main__":
    main()
