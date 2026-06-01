from typing import Iterable, List, Sequence, Tuple

import numpy as np

from graph_physics.graph.pb_quotient import PBQuotientState
from graph_physics_diffusion.paper_common import maskable_positions, replace_state_labels


def sample_mask_positions(
    state: PBQuotientState,
    rng: np.random.Generator,
    mask_prob: float,
) -> List[int]:
    candidates = maskable_positions(state)
    if not candidates:
        return []
    picked = [idx for idx in candidates if rng.random() < float(mask_prob)]
    if picked:
        return picked
    return [int(candidates[0])]


def mask_state_positions(
    state: PBQuotientState,
    positions: Iterable[int],
    mask_token: str = "MASK",
) -> PBQuotientState:
    labels = list(state.nodes)
    for pos in positions:
        if 0 <= int(pos) < len(labels) and labels[int(pos)] not in {"PHYS_N", "PHYS_T"}:
            labels[int(pos)] = str(mask_token)
    return replace_state_labels(state, labels)


def progressive_reveal_target(total_maskable: int, step_idx: int, total_steps: int) -> int:
    if total_maskable <= 0:
        return 0
    step = max(0, int(step_idx))
    steps = max(1, int(total_steps))
    frac = 1.0 - float(step) / float(steps)
    remaining = int(np.floor(total_maskable * max(0.0, frac)))
    return max(0, min(total_maskable, total_maskable - remaining))
