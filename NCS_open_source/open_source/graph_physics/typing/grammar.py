from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from graph_physics.typing.phys_types import (
    PhysType,
    UNKNOWN,
    can_apply_unary,
    compose_div,
    compose_mul,
    infer_op_type,
    make_dim,
    type_is_unknown,
    unify_add,
)
from graph_physics.typing.type_env import TypeEnv


@dataclass
class TypeErrorInfo:
    node_id: int
    label: str
    reason: str


def _children_map(num_nodes: int, edges: Iterable[Tuple[int, int]]) -> List[List[int]]:
    children = [[] for _ in range(num_nodes)]
    for src, dst in edges:
        if 0 <= src < num_nodes and 0 <= dst < num_nodes:
            children[src].append(dst)
    return children


def _infer_node_type(
    node_id: int,
    labels: List[str],
    children: List[List[int]],
    env: TypeEnv,
    cache: Dict[int, PhysType],
    errors: List[TypeErrorInfo],
) -> PhysType:
    if node_id in cache:
        return cache[node_id]

    label = labels[node_id]
    child_types = [_infer_node_type(ch, labels, children, env, cache, errors) for ch in children[node_id]]

    if label in ("PHYS_N", "PHYS_T"):
        cache[node_id] = PhysType(kind="scalar", dim=make_dim(), frame="NONE")
        return cache[node_id]
    if label == "CONST":
        cache[node_id] = PhysType(kind="scalar", dim=make_dim(), frame="NONE")
        return cache[node_id]
    if label.startswith("NAME_"):
        name = label[len("NAME_") :]
        cache[node_id] = env.get_type(name)
        return cache[node_id]
    if label.startswith("FEATURE_"):
        name = label[len("FEATURE_") :]
        cache[node_id] = env.get_type(name)
        return cache[node_id]

    if label.startswith("OP_"):
        out = infer_op_type(label, child_types)
        if out is None:
            errors.append(TypeErrorInfo(node_id=node_id, label=label, reason="op type mismatch"))
            cache[node_id] = UNKNOWN
        else:
            cache[node_id] = out
        return cache[node_id]

    if label.startswith("CALL_"):
        fn = label[len("CALL_") :].lower()
        out = _infer_call_type(fn, child_types, node_id, label, errors)
        cache[node_id] = out
        return cache[node_id]

    cache[node_id] = UNKNOWN
    return cache[node_id]


def _infer_call_type(
    fn: str,
    child_types: List[PhysType],
    node_id: int,
    label: str,
    errors: List[TypeErrorInfo],
) -> PhysType:
    if not child_types:
        return UNKNOWN
    if fn in ("dot", "cross"):
        if len(child_types) < 2:
            errors.append(TypeErrorInfo(node_id=node_id, label=label, reason="insufficient args"))
            return UNKNOWN
        t1, t2 = child_types[0], child_types[1]
        if type_is_unknown(t1) or type_is_unknown(t2):
            return UNKNOWN
        if t1.kind != "vec3" or t2.kind != "vec3":
            errors.append(TypeErrorInfo(node_id=node_id, label=label, reason="vector required"))
            return UNKNOWN
        if t1.frame != t2.frame:
            errors.append(TypeErrorInfo(node_id=node_id, label=label, reason="frame mismatch"))
            return UNKNOWN
        dim = None
        if t1.dim is not None and t2.dim is not None:
            dim = tuple(a + b for a, b in zip(t1.dim, t2.dim))
        if fn == "dot":
            return PhysType(kind="scalar", dim=dim, frame="NONE")
        return PhysType(kind="vec3", dim=dim, frame=t1.frame)

    if fn == "norm":
        t = child_types[0]
        if type_is_unknown(t):
            return UNKNOWN
        if t.kind != "vec3":
            errors.append(TypeErrorInfo(node_id=node_id, label=label, reason="vector required"))
            return UNKNOWN
        return PhysType(kind="scalar", dim=t.dim, frame="NONE")

    if fn in ("max", "min"):
        out = child_types[0]
        for t in child_types[1:]:
            out = unify_add(out, t)
            if out is None:
                errors.append(TypeErrorInfo(node_id=node_id, label=label, reason="scalar mismatch"))
                return UNKNOWN
        return out

    if fn in ("sin", "cos", "tan", "tanh", "clip", "abs", "sqrt", "arctan", "arctan2"):
        t = child_types[0]
        if not can_apply_unary(fn, t):
            errors.append(TypeErrorInfo(node_id=node_id, label=label, reason="unary type mismatch"))
            return UNKNOWN
        return t if not type_is_unknown(t) else UNKNOWN

    return UNKNOWN


def infer_types(state, env: TypeEnv) -> Tuple[Dict[int, PhysType], List[TypeErrorInfo]]:
    labels = getattr(state, "nodes", None)
    edges = getattr(state, "edges", None)
    if labels is None or edges is None:
        return {}, [TypeErrorInfo(node_id=-1, label="STATE", reason="missing nodes/edges")]
    children = _children_map(len(labels), edges)
    cache: Dict[int, PhysType] = {}
    errors: List[TypeErrorInfo] = []
    for node_id in range(len(labels)):
        _infer_node_type(node_id, labels, children, env, cache, errors)
    return cache, errors


def check_physics_valid(state, env: TypeEnv) -> Tuple[bool, List[str]]:
    _, errors = infer_types(state, env)
    if not errors:
        return True, []
    return False, [f"node {e.node_id} {e.label}: {e.reason}" for e in errors]


def _replace_label(state, node_id: int, new_label: str):
    labels = list(state.nodes)
    labels[node_id] = new_label
    return type(state)(
        nodes=labels,
        edges=list(state.edges),
        op_mask=list(state.op_mask),
        phys_nodes=dict(state.phys_nodes),
        roots=list(state.roots),
        root_sigs=list(state.root_sigs),
    )


def build_node_label_mask(state, node_id: int, labels: List[str], env: TypeEnv) -> np.ndarray:
    if node_id < 0 or node_id >= len(state.nodes):
        return np.ones(len(labels), dtype=bool)
    if state.nodes[node_id] in ("PHYS_N", "PHYS_T"):
        return np.zeros(len(labels), dtype=bool)
    mask = np.zeros(len(labels), dtype=bool)
    for i, lab in enumerate(labels):
        tmp = _replace_label(state, node_id, lab)
        ok, _ = check_physics_valid(tmp, env)
        mask[i] = ok
    if not np.any(mask):
        return np.ones(len(labels), dtype=bool)
    return mask


def reachable_action_mask(
    state,
    actions: Iterable[Tuple[int, str]],
    env: TypeEnv,
) -> List[bool]:
    mask: List[bool] = []
    for node_id, label in actions:
        tmp = _replace_label(state, node_id, label)
        ok, _ = check_physics_valid(tmp, env)
        mask.append(ok)
    return mask


def apply_reachable_mask(
    logits: np.ndarray,
    actions: List[Tuple[int, str]],
    state,
    env: TypeEnv,
    invalid_value: float = -1e9,
) -> np.ndarray:
    mask = np.array(reachable_action_mask(state, actions, env), dtype=bool)
    out = np.array(logits, copy=True)
    if out.shape[0] != mask.shape[0]:
        return out
    out[~mask] = float(invalid_value)
    return out
