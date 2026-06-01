from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import sys

import numpy as np

try:
    import torch
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OPEN_SOURCE_ROOT = ROOT / "open_source"
if str(OPEN_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPEN_SOURCE_ROOT))

from open_source.graph_physics.typing.grammar import build_node_label_mask, check_physics_valid
from open_source.graph_physics.typing.type_env import TypeEnv
from open_source.graph_physics_diffusion.hypergraph_denoiser import HypergraphDiffusionArtifact
from open_source.graph_physics_diffusion.hypergraph_noise import mask_state_positions, progressive_reveal_target, sample_mask_positions
from open_source.graph_physics_diffusion.paper_common import (
    SPECIAL_TOKENS,
    compute_state_signature,
    quantize_to_grid,
    replace_state_labels,
    role_token_mask,
    state_to_expressions,
)
from gradient_guided_generation_only.predictor_models import SoftGraphPredictor, SoftGraphPredictorConfig, node_probs_from_labels


def _select_device(requested: str) -> torch.device:
    req = (requested or "auto").lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


@dataclass
class ObjectivePredictorArtifact:
    model: SoftGraphPredictor
    vocab: List[str]
    vocab_index: Dict[str, int]
    cond_mean: np.ndarray
    cond_std: np.ndarray
    param_mean: np.ndarray
    param_std: np.ndarray
    target_names: List[str]
    target_weights: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    target_log: bool
    device: torch.device

    @classmethod
    def load(cls, path: str, device: str = "cuda") -> "ObjectivePredictorArtifact":
        resolved_device = _select_device(device)
        payload = torch.load(Path(path), map_location=resolved_device)
        config = SoftGraphPredictorConfig(**payload["config"])
        model = SoftGraphPredictor(config)
        model.load_state_dict(payload["state_dict"])
        model.to(resolved_device)
        model.eval()
        vocab = [str(v) for v in payload["vocab"]]
        target_names = [str(v) for v in payload.get("target_names", ["objective"])]
        target_mean = np.asarray(payload.get("target_mean", 0.0), dtype=float).reshape(-1)
        target_std = np.asarray(payload.get("target_std", 1.0), dtype=float).reshape(-1)
        if target_mean.size == 1 and len(target_names) > 1:
            target_mean = np.repeat(target_mean, len(target_names))
        if target_std.size == 1 and len(target_names) > 1:
            target_std = np.repeat(target_std, len(target_names))
        target_weights = np.asarray(payload.get("target_weights", np.ones(len(target_names))), dtype=float).reshape(-1)
        if target_weights.size == 1 and len(target_names) > 1:
            target_weights = np.repeat(target_weights, len(target_names))
        return cls(
            model=model,
            vocab=vocab,
            vocab_index={tok: idx for idx, tok in enumerate(vocab)},
            cond_mean=np.asarray(payload["cond_mean"], dtype=float),
            cond_std=np.asarray(payload["cond_std"], dtype=float),
            param_mean=np.asarray(payload["param_mean"], dtype=float),
            param_std=np.asarray(payload["param_std"], dtype=float),
            target_names=target_names,
            target_weights=target_weights,
            target_mean=target_mean,
            target_std=target_std,
            target_log=bool(payload.get("target_log", True)),
            device=resolved_device,
        )


def _combine_prediction_torch(pred_scaled: torch.Tensor, predictor: ObjectivePredictorArtifact) -> torch.Tensor:
    pred_vec = pred_scaled.reshape(-1)
    mean_t = torch.tensor(predictor.target_mean, dtype=pred_vec.dtype, device=pred_vec.device)
    std_t = torch.tensor(predictor.target_std, dtype=pred_vec.dtype, device=pred_vec.device)
    weights_t = torch.tensor(predictor.target_weights, dtype=pred_vec.dtype, device=pred_vec.device)
    components = pred_vec * std_t + mean_t
    if bool(predictor.target_log):
        components = torch.expm1(components)
    return torch.sum(components * weights_t)


def _predict_components_hard(
    predictor: ObjectivePredictorArtifact,
    state,
    coeff: float,
    lookahead: float,
    cond: Sequence[float],
) -> Dict[str, object]:
    with torch.no_grad():
        graph = state.to_graph_data(predictor.vocab)
        node_probs = node_probs_from_labels(state.nodes, predictor.vocab_index, device=predictor.device)
        cond_scaled = torch.tensor(
            (np.asarray(cond, dtype=float) - predictor.cond_mean) / predictor.cond_std,
            dtype=torch.float32,
            device=predictor.device,
        )
        params_scaled = torch.tensor(
            (np.asarray([coeff, lookahead], dtype=float) - predictor.param_mean) / predictor.param_std,
            dtype=torch.float32,
            device=predictor.device,
        )
        pred_scaled = (
            predictor.model(
                graph=graph,
                node_probs=node_probs,
                cond_scaled=cond_scaled,
                params_scaled=params_scaled,
            ).detach().cpu().numpy().reshape(-1)
        )
    components = pred_scaled * predictor.target_std + predictor.target_mean
    if bool(predictor.target_log):
        components = np.expm1(components)
    total = float(np.dot(predictor.target_weights, components))
    return {
        "objective": total,
        "components": {name: float(components[idx]) for idx, name in enumerate(predictor.target_names)},
    }


def _predict_objective_hard(
    predictor: ObjectivePredictorArtifact,
    state,
    coeff: float,
    lookahead: float,
    cond: Sequence[float],
) -> float:
    return float(_predict_components_hard(predictor, state, coeff, lookahead, cond)["objective"])


def _softmax_sample(
    logits: np.ndarray,
    valid_mask: np.ndarray,
    rng: np.random.Generator,
    temperature: float,
    topk: int,
) -> int:
    masked = np.array(logits, copy=True, dtype=float)
    masked[~valid_mask] = -1.0e9
    valid_idx = np.where(masked > -1.0e8)[0]
    if valid_idx.size == 0:
        valid_idx = np.where(valid_mask)[0]
        if valid_idx.size == 0:
            return 0
    if topk and valid_idx.size > int(topk):
        order = np.argsort(masked[valid_idx])[::-1]
        keep = set(valid_idx[order[: int(topk)]].tolist())
        for idx in valid_idx:
            if int(idx) not in keep:
                masked[int(idx)] = -1.0e9
        valid_idx = np.where(masked > -1.0e8)[0]
    temp = max(1.0e-3, float(temperature))
    score = masked[valid_idx] / temp
    score = score - np.max(score)
    prob = np.exp(score)
    prob = prob / max(1.0e-12, float(prob.sum()))
    return int(rng.choice(valid_idx, p=prob))


def _valid_mask(
    base_state,
    current_state,
    node_id: int,
    vocab: Sequence[str],
    mask_token: str,
    type_env: Optional[TypeEnv],
) -> np.ndarray:
    valid = np.array(role_token_mask(base_state, node_id, vocab, mask_token), copy=True)
    if type_env is not None:
        target_token = str(base_state.nodes[int(node_id)])
        valid &= np.asarray(build_node_label_mask(current_state, node_id, list(vocab), type_env), dtype=bool)
        target_idx = list(vocab).index(target_token) if target_token in vocab else -1
        if not np.any(valid) or (target_idx >= 0 and not bool(valid[target_idx])):
            valid = np.array(role_token_mask(base_state, node_id, vocab, mask_token), copy=True)
    vocab_index = {tok: idx for idx, tok in enumerate(vocab)}
    for special in SPECIAL_TOKENS:
        idx = vocab_index.get(special)
        if idx is not None:
            valid[int(idx)] = False
    return valid


def _predictor_guidance(
    predictor: ObjectivePredictorArtifact,
    current_state,
    base_state,
    logits: torch.Tensor,
    params_scaled: np.ndarray,
    cond: Sequence[float],
    diffusion_vocab: Sequence[str],
    type_env: Optional[TypeEnv],
    guidance_scale: float,
    param_step: float,
    temperature: float,
) -> tuple:
    masked_positions = [idx for idx, label in enumerate(current_state.nodes) if label == "MASK"]
    if not masked_positions:
        return logits.detach().cpu().numpy(), np.asarray(params_scaled, dtype=float)

    logits_var = logits.detach().clone().requires_grad_(True)
    params_var = torch.tensor(np.asarray(params_scaled, dtype=float), dtype=torch.float32, device=predictor.device, requires_grad=True)
    cond_scaled = torch.tensor(
        (np.asarray(cond, dtype=float) - predictor.cond_mean) / predictor.cond_std,
        dtype=torch.float32,
        device=predictor.device,
    )

    node_probs = torch.zeros((len(current_state.nodes), len(diffusion_vocab)), dtype=torch.float32, device=predictor.device)
    diff_index = {tok: idx for idx, tok in enumerate(diffusion_vocab)}
    for node_id, label in enumerate(current_state.nodes):
        if label != "MASK":
            node_probs[node_id, diff_index[str(label)]] = 1.0
            continue
        valid = _valid_mask(base_state, current_state, node_id, diffusion_vocab, "MASK", type_env)
        valid_t = torch.tensor(valid, dtype=torch.bool, device=predictor.device)
        masked_logits = logits_var[int(node_id)].masked_fill(~valid_t, -1.0e9)
        node_probs[node_id] = torch.softmax(masked_logits / max(1.0e-3, float(temperature)), dim=0)

    pred_scaled = predictor.model(
        graph=current_state.to_graph_data(diffusion_vocab),
        node_probs=node_probs,
        cond_scaled=cond_scaled,
        params_scaled=params_var,
    )
    pred_objective = _combine_prediction_torch(pred_scaled, predictor)
    grad_logits, grad_params = torch.autograd.grad(pred_objective, [logits_var, params_var], allow_unused=True)
    guided_logits = logits.detach().cpu().numpy()
    guided_params = np.asarray(params_scaled, dtype=float)
    if grad_logits is not None:
        guided_logits = guided_logits - float(guidance_scale) * grad_logits.detach().cpu().numpy()
    if grad_params is not None:
        guided_params = guided_params - float(param_step) * grad_params.detach().cpu().numpy()
    guided_params = np.clip(guided_params, -2.5, 2.5)
    return guided_logits, guided_params


def _decode_token(
    base_state,
    current_state,
    node_id: int,
    logits: np.ndarray,
    rng: np.random.Generator,
    vocab: Sequence[str],
    type_env: Optional[TypeEnv],
    temperature: float,
    topk: int,
) -> str:
    valid = _valid_mask(base_state, current_state, node_id, vocab, "MASK", type_env)
    token_idx = _softmax_sample(logits, valid, rng, temperature=float(temperature), topk=int(topk))
    return str(vocab[int(token_idx)])


def sample_gradient_guided_candidate(
    artifact: HypergraphDiffusionArtifact,
    cond: Sequence[float],
    rng: np.random.Generator,
    type_env: Optional[TypeEnv],
    predictor: ObjectivePredictorArtifact,
    guidance_scale: float = 0.4,
    param_step: float = 0.05,
    sample_steps: int = 12,
    temperature: float = 0.7,
    topk: int = 4,
    initial_mask_prob: float = 0.45,
) -> Dict[str, object]:
    chosen_key = str(rng.choice(artifact.train_template_keys))
    base_entry = artifact.state_library[chosen_key]
    base_state = base_entry["state"]
    mask_positions = sample_mask_positions(base_state, rng, mask_prob=float(initial_mask_prob))
    current_state = mask_state_positions(base_state, mask_positions, mask_token=artifact.mask_token)
    cond_scaled = artifact._cond_scaled(cond)
    total_steps = max(1, int(sample_steps))
    seed_params = np.asarray([float(base_entry["coeff"]), float(base_entry["lookahead"])], dtype=float)
    seed_scaled = (seed_params - artifact.param_mean) / np.where(artifact.param_std > 0, artifact.param_std, 1.0)
    z = (seed_scaled + rng.normal(0.0, 0.75, size=2)).astype(np.float32)
    total_maskable = len(mask_positions)

    for step_idx, t in enumerate(range(total_steps - 1, -1, -1), start=1):
        graph = current_state.to_graph_data(artifact.vocab)
        with torch.no_grad():
            logits_t, eps_t = artifact.model(
                graph,
                torch.tensor(cond_scaled, dtype=torch.float32, device=artifact.device),
                torch.tensor(z, dtype=torch.float32, device=artifact.device),
                torch.tensor([float(t) / float(max(1, total_steps - 1))], dtype=torch.float32, device=artifact.device),
            )
        logits_np, z_guided = _predictor_guidance(
            predictor=predictor,
            current_state=current_state,
            base_state=base_state,
            logits=logits_t,
            params_scaled=z,
            cond=cond,
            diffusion_vocab=artifact.vocab,
            type_env=type_env,
            guidance_scale=float(guidance_scale),
            param_step=float(param_step),
            temperature=float(temperature),
        )
        z = z_guided.astype(np.float32)

        eps_np = eps_t.detach().cpu().numpy()
        alpha_bar_t = float(artifact.alpha_bars[t])
        z0_hat = (z - np.sqrt(max(0.0, 1.0 - alpha_bar_t)) * eps_np) / max(1.0e-6, np.sqrt(alpha_bar_t))
        if t > 0:
            alpha_prev = float(artifact.alpha_bars[t - 1])
            z = (np.sqrt(alpha_prev) * z0_hat).astype(np.float32)
        else:
            z = z0_hat.astype(np.float32)

        masked_positions = [idx for idx, label in enumerate(current_state.nodes) if label == artifact.mask_token]
        if not masked_positions:
            continue
        reveal_target = progressive_reveal_target(total_maskable, step_idx, total_steps)
        already = total_maskable - len(masked_positions)
        reveal_now = max(1, reveal_target - already)
        scored = []
        for node_id in masked_positions:
            valid = _valid_mask(base_state, current_state, node_id, artifact.vocab, artifact.mask_token, type_env)
            conf = float(np.max(logits_np[int(node_id)][valid])) if np.any(valid) else -1.0e9
            scored.append((conf, int(node_id)))
        scored.sort(reverse=True)
        labels = list(current_state.nodes)
        for _, node_id in scored[:reveal_now]:
            labels[int(node_id)] = _decode_token(
                base_state=base_state,
                current_state=current_state,
                node_id=int(node_id),
                logits=logits_np[int(node_id)],
                rng=rng,
                vocab=artifact.vocab,
                type_env=type_env,
                temperature=temperature,
                topk=topk,
            )
        current_state = replace_state_labels(current_state, labels)

    remaining = [idx for idx, label in enumerate(current_state.nodes) if label == artifact.mask_token]
    if remaining:
        graph = current_state.to_graph_data(artifact.vocab)
        with torch.no_grad():
            logits_t, _ = artifact.model(
                graph,
                torch.tensor(cond_scaled, dtype=torch.float32, device=artifact.device),
                torch.tensor(z, dtype=torch.float32, device=artifact.device),
                torch.tensor([0.0], dtype=torch.float32, device=artifact.device),
            )
        logits_np = logits_t.detach().cpu().numpy()
        labels = list(current_state.nodes)
        for node_id in remaining:
            labels[int(node_id)] = _decode_token(
                base_state=base_state,
                current_state=current_state,
                node_id=int(node_id),
                logits=logits_np[int(node_id)],
                rng=rng,
                vocab=artifact.vocab,
                type_env=type_env,
                temperature=temperature,
                topk=topk,
            )
        current_state = replace_state_labels(current_state, labels)

    params = z * np.where(artifact.param_std > 0, artifact.param_std, 1.0) + artifact.param_mean
    coeff = quantize_to_grid(float(params[0]), artifact.coeff_grid)
    lookahead = quantize_to_grid(float(params[1]), artifact.lookahead_grid)
    signature = compute_state_signature(current_state)
    expressions = state_to_expressions(current_state, const_source=base_state)
    valid = True
    reasons: List[str] = []
    if type_env is not None:
        valid, reasons = check_physics_valid(current_state, type_env)
    pred_payload = _predict_components_hard(
        predictor=predictor,
        state=current_state,
        coeff=float(coeff),
        lookahead=float(lookahead),
        cond=cond,
    )
    return {
        "seed_state_key": chosen_key,
        "signature": signature,
        "expressions": expressions,
        "coeff": coeff,
        "lookahead": lookahead,
        "valid": bool(valid),
        "reasons": reasons,
        "novel": signature not in artifact.train_signatures,
        "cond": [float(v) for v in cond],
        "pred_objective": float(pred_payload["objective"]),
        "pred_components": pred_payload["components"],
        "rank_score": float(pred_payload["objective"]),
        "_state": current_state,
    }


def sample_gradient_guided_candidates(
    artifact: HypergraphDiffusionArtifact,
    cond: Sequence[float],
    num_samples: int,
    seed: int,
    type_env: Optional[TypeEnv],
    predictor: ObjectivePredictorArtifact,
    guidance_scale: float = 0.4,
    param_step: float = 0.05,
    sample_steps: int = 12,
    temperature: float = 0.7,
    topk: int = 4,
    initial_mask_prob: float = 0.45,
    proposal_multiplier: int = 3,
) -> List[Dict[str, object]]:
    rng = np.random.default_rng(int(seed))
    proposal_bank: List[Dict[str, object]] = []
    for _ in range(int(num_samples) * max(1, int(proposal_multiplier))):
        proposal_bank.append(
            sample_gradient_guided_candidate(
                artifact=artifact,
                cond=cond,
                rng=rng,
                type_env=type_env,
                predictor=predictor,
                guidance_scale=guidance_scale,
                param_step=param_step,
                sample_steps=sample_steps,
                temperature=temperature,
                topk=topk,
                initial_mask_prob=initial_mask_prob,
            )
        )
    proposal_bank.sort(
        key=lambda cand: (
            0 if bool(cand.get("valid", False)) else 1,
            float(cand.get("rank_score", cand.get("pred_objective", float("inf")))),
            str(cand.get("signature", "")),
        )
    )
    outputs: List[Dict[str, object]] = []
    seen = set()
    for cand in proposal_bank:
        key = (str(cand.get("signature", "")), float(cand.get("coeff", 0.0)), float(cand.get("lookahead", 0.0)))
        if key in seen:
            continue
        seen.add(key)
        outputs.append(cand)
        if len(outputs) >= int(num_samples):
            break
    return outputs
