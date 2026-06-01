import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import torch
except Exception as exc:
    raise SystemExit("PyTorch is required: pip install torch") from exc

from graph_physics.typing.grammar import build_node_label_mask, check_physics_valid
from graph_physics.typing.type_env import TypeEnv
from graph_physics_diffusion.hypergraph_model import HypergraphDenoiserTorch
from graph_physics_diffusion.hypergraph_noise import mask_state_positions, progressive_reveal_target, sample_mask_positions
from graph_physics_diffusion.paper_common import (
    SPECIAL_TOKENS,
    compute_state_signature,
    quantize_to_grid,
    role_token_mask,
    state_from_dict,
    state_to_expressions,
    replace_state_labels,
)


def _select_device(requested: str) -> torch.device:
    req = (requested or "auto").lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


def _softmax_sample(
    logits: np.ndarray,
    valid_mask: np.ndarray,
    rng: np.random.Generator,
    temperature: float,
    topk: int,
) -> int:
    masked = np.array(logits, copy=True, dtype=float)
    masked[~valid_mask] = -1.0e9
    if topk and topk > 0:
        valid_idx = np.where(valid_mask)[0]
        if valid_idx.size > int(topk):
            order = np.argsort(masked[valid_idx])[::-1]
            keep = set(valid_idx[order[: int(topk)]].tolist())
            for idx in valid_idx:
                if int(idx) not in keep:
                    masked[int(idx)] = -1.0e9
    temp = max(1.0e-3, float(temperature))
    valid_idx = np.where(masked > -1.0e8)[0]
    if valid_idx.size == 0:
        valid_idx = np.where(valid_mask)[0]
        if valid_idx.size == 0:
            return 0
    score = masked[valid_idx] / temp
    score = score - np.max(score)
    prob = np.exp(score)
    prob = prob / max(1.0e-12, float(prob.sum()))
    return int(rng.choice(valid_idx, p=prob))


class HypergraphDiffusionArtifact:
    def __init__(self, payload: Dict[str, object], device: str = "auto") -> None:
        self.payload = payload
        self.device = _select_device(device)
        self.vocab = [str(v) for v in payload.get("vocab", [])]
        self.vocab_index = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.mask_token = str(payload.get("mask_token", "MASK"))
        self.cond_mean = np.asarray(payload.get("cond_mean", [0.0, 0.0, 0.0]), dtype=float)
        self.cond_std = np.asarray(payload.get("cond_std", [1.0, 1.0, 1.0]), dtype=float)
        self.param_mean = np.asarray(payload.get("param_mean", [0.0, 0.0]), dtype=float)
        self.param_std = np.asarray(payload.get("param_std", [1.0, 1.0]), dtype=float)
        self.alpha_bars = np.asarray(payload.get("alpha_bars", [1.0]), dtype=float)
        self.coeff_grid = [float(v) for v in payload.get("coeff_grid", [])]
        self.lookahead_grid = [float(v) for v in payload.get("lookahead_grid", [])]
        self.train_template_keys = [str(v) for v in payload.get("split", {}).get("train_state_keys", [])]
        self.train_signatures = set(str(v) for v in payload.get("train_signatures", []))
        self.state_library = {
            str(key): {
                **dict(value),
                "state": state_from_dict(value.get("state", {})),
            }
            for key, value in payload.get("state_library", {}).items()
        }
        self.model = HypergraphDenoiserTorch.from_payload(payload.get("model", {}), vocab_size=len(self.vocab))
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def load(cls, path: str, device: str = "auto") -> "HypergraphDiffusionArtifact":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload=payload, device=device)

    def _cond_scaled(self, cond: Sequence[float]) -> np.ndarray:
        cond_arr = np.asarray(cond, dtype=float)
        return (cond_arr - self.cond_mean) / np.where(self.cond_std > 0, self.cond_std, 1.0)

    def _decode_position(
        self,
        base_state,
        current_state,
        node_id: int,
        logits: np.ndarray,
        rng: np.random.Generator,
        temperature: float,
        topk: int,
        type_env: Optional[TypeEnv],
    ) -> str:
        role_mask = role_token_mask(base_state, node_id, self.vocab, self.mask_token)
        valid_mask = np.array(role_mask, copy=True)
        for special in SPECIAL_TOKENS:
            special_idx = self.vocab_index.get(special)
            if special_idx is not None:
                valid_mask[int(special_idx)] = False
        if type_env is not None:
            type_mask = build_node_label_mask(current_state, node_id, self.vocab, type_env)
            valid_mask &= np.asarray(type_mask, dtype=bool)
            if not np.any(valid_mask):
                valid_mask = role_mask
        token_idx = _softmax_sample(logits, valid_mask, rng, temperature, topk)
        return str(self.vocab[int(token_idx)])

    def sample_candidate(
        self,
        cond: Sequence[float],
        rng: np.random.Generator,
        type_env: Optional[TypeEnv] = None,
        steps: Optional[int] = None,
        temperature: float = 0.7,
        topk: int = 4,
        initial_mask_prob: float = 0.45,
        seed_key: str = "",
    ) -> Dict[str, object]:
        if not self.train_template_keys:
            raise RuntimeError("The diffusion artifact does not contain train templates.")
        chosen_key = str(seed_key) if seed_key else str(rng.choice(self.train_template_keys))
        base_entry = self.state_library.get(chosen_key)
        if base_entry is None:
            chosen_key = str(self.train_template_keys[0])
            base_entry = self.state_library[chosen_key]
        base_state = base_entry["state"]
        mask_positions = sample_mask_positions(base_state, rng, mask_prob=float(initial_mask_prob))
        current_state = mask_state_positions(base_state, mask_positions, mask_token=self.mask_token)
        cond_scaled = self._cond_scaled(cond)
        total_steps = int(steps or len(self.alpha_bars))
        total_steps = max(1, min(total_steps, int(len(self.alpha_bars))))
        seed_params = np.asarray([float(base_entry["coeff"]), float(base_entry["lookahead"])], dtype=float)
        seed_scaled = (seed_params - self.param_mean) / np.where(self.param_std > 0, self.param_std, 1.0)
        z = (seed_scaled + rng.normal(0.0, 0.75, size=2)).astype(np.float32)
        total_maskable = len(mask_positions)

        for step_idx, t in enumerate(range(total_steps - 1, -1, -1), start=1):
            cond_t = torch.tensor(cond_scaled, dtype=torch.float32, device=self.device)
            z_t = torch.tensor(z, dtype=torch.float32, device=self.device)
            t_norm = torch.tensor([float(t) / float(max(1, total_steps - 1))], dtype=torch.float32, device=self.device)
            graph = current_state.to_graph_data(self.vocab)
            with torch.no_grad():
                logits_t, eps_t = self.model(graph, cond_t, z_t, t_norm)
            logits = logits_t.detach().cpu().numpy()
            eps = eps_t.detach().cpu().numpy()

            alpha_bar_t = float(self.alpha_bars[t])
            denom = max(1.0e-6, np.sqrt(alpha_bar_t))
            z0_hat = (z - np.sqrt(max(0.0, 1.0 - alpha_bar_t)) * eps) / denom
            if t > 0:
                alpha_bar_prev = float(self.alpha_bars[t - 1])
                z = np.sqrt(alpha_bar_prev) * z0_hat
            else:
                z = z0_hat

            masked_positions = [idx for idx, label in enumerate(current_state.nodes) if label == self.mask_token]
            if not masked_positions:
                continue
            reveal_target = progressive_reveal_target(total_maskable, step_idx, total_steps)
            already_revealed = total_maskable - len(masked_positions)
            reveal_now = max(1, reveal_target - already_revealed)

            scored: List[tuple] = []
            for node_id in masked_positions:
                role_mask = role_token_mask(base_state, node_id, self.vocab, self.mask_token)
                valid_mask = np.array(role_mask, copy=True)
                for special in SPECIAL_TOKENS:
                    special_idx = self.vocab_index.get(special)
                    if special_idx is not None:
                        valid_mask[int(special_idx)] = False
                if type_env is not None:
                    valid_mask &= np.asarray(build_node_label_mask(current_state, node_id, self.vocab, type_env), dtype=bool)
                    if not np.any(valid_mask):
                        valid_mask = role_mask
                node_logits = logits[int(node_id)]
                confidence = float(np.max(node_logits[valid_mask])) if np.any(valid_mask) else -1.0e9
                scored.append((confidence, int(node_id)))
            scored.sort(reverse=True)
            chosen_positions = [node_id for _, node_id in scored[:reveal_now]]
            labels = list(current_state.nodes)
            for node_id in chosen_positions:
                labels[int(node_id)] = self._decode_position(
                    base_state=base_state,
                    current_state=current_state,
                    node_id=int(node_id),
                    logits=logits[int(node_id)],
                    rng=rng,
                    temperature=temperature,
                    topk=topk,
                    type_env=type_env,
                )
            current_state = replace_state_labels(current_state, labels)

        remaining = [idx for idx, label in enumerate(current_state.nodes) if label == self.mask_token]
        if remaining:
            graph = current_state.to_graph_data(self.vocab)
            cond_t = torch.tensor(cond_scaled, dtype=torch.float32, device=self.device)
            z_t = torch.tensor(z, dtype=torch.float32, device=self.device)
            t_norm = torch.tensor([0.0], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                logits_t, _ = self.model(graph, cond_t, z_t, t_norm)
            logits = logits_t.detach().cpu().numpy()
            labels = list(current_state.nodes)
            for node_id in remaining:
                labels[int(node_id)] = self._decode_position(
                    base_state=base_state,
                    current_state=current_state,
                    node_id=int(node_id),
                    logits=logits[int(node_id)],
                    rng=rng,
                    temperature=temperature,
                    topk=topk,
                    type_env=type_env,
                )
            current_state = replace_state_labels(current_state, labels)

        params = z * np.where(self.param_std > 0, self.param_std, 1.0) + self.param_mean
        coeff = quantize_to_grid(float(params[0]), self.coeff_grid)
        lookahead = quantize_to_grid(float(params[1]), self.lookahead_grid)
        signature = compute_state_signature(current_state)
        expressions = state_to_expressions(current_state, const_source=base_state)
        valid = True
        reasons: List[str] = []
        if type_env is not None:
            valid, reasons = check_physics_valid(current_state, type_env)
        return {
            "seed_state_key": chosen_key,
            "signature": signature,
            "expressions": expressions,
            "coeff": coeff,
            "lookahead": lookahead,
            "valid": bool(valid),
            "reasons": reasons,
            "novel": signature not in self.train_signatures,
            "cond": [float(v) for v in cond],
        }

    def sample_candidates(
        self,
        cond: Sequence[float],
        num_samples: int,
        seed: int,
        type_env: Optional[TypeEnv] = None,
        steps: Optional[int] = None,
        temperature: float = 0.7,
        topk: int = 4,
        initial_mask_prob: float = 0.45,
    ) -> List[Dict[str, object]]:
        rng = np.random.default_rng(int(seed))
        return [
            self.sample_candidate(
                cond=cond,
                rng=rng,
                type_env=type_env,
                steps=steps,
                temperature=temperature,
                topk=topk,
                initial_mask_prob=initial_mask_prob,
            )
            for _ in range(int(num_samples))
        ]
