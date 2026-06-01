import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from common.utils.noise import infer_noise_level
from graph_physics.data.loader import (
    MAX_ACCEL_MAG,
    MAX_CONTROL_EFFORT,
    MAX_CORR_MAG,
    MAX_DISTANCE_LIKE,
    MAX_FLIGHT_TIME,
    ACCEL_FIELDS,
    CORR_FIELDS,
    OBJECTIVE_FIELDS,
    SEGMENT_FIELDS,
)
from graph_physics.graph.pb_quotient import PBQuotientState, can


COMMUTATIVE_LABELS = {"OP_ADD", "OP_MUL", "CALL_max", "CALL_min"}
SPECIAL_TOKENS = {"PHYS_N", "PHYS_T", "MASK"}


@dataclass(frozen=True)
class DiffusionRecord:
    state_key: str
    signature: str
    control_law_id: str
    coeff: float
    lookahead: float
    cond: Tuple[float, float, float]
    condition_key: str
    objective: float
    metrics: Tuple[float, ...]


def _as_float(val: object, default: float = float("nan")) -> float:
    try:
        return float(val)
    except Exception:
        return default


def _as_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes", "y"}
    return False


def _unique_preserve(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _extract_expressions(control_law_config: Dict[str, object]) -> List[str]:
    terms = control_law_config.get("terms", []) if isinstance(control_law_config, dict) else []
    exprs: List[str] = []
    for term in terms:
        if not isinstance(term, dict):
            continue
        expr = term.get("expression")
        if isinstance(expr, str) and expr.strip():
            exprs.append(expr.strip())
            continue
        feature_name = term.get("feature_name")
        if isinstance(feature_name, str) and feature_name.strip():
            exprs.append(feature_name.strip())
    return _unique_preserve(exprs)


def load_struct_catalog(path: str) -> Dict[Tuple[str, float, float], Dict[str, object]]:
    out: Dict[Tuple[str, float, float], Dict[str, object]] = {}
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Missing structs file: {src}")
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            control_law_id = str(row.get("control_law_id") or row.get("guidance_name") or "").strip()
            coeff = _as_float(row.get("coeff"), 0.0)
            lookahead = _as_float(row.get("lookahead"), 0.0)
            control_law_config = row.get("control_law_config") or row.get("guidance_config") or {}
            exprs = _extract_expressions(control_law_config)
            if not control_law_id or not exprs:
                continue
            state = can(exprs)
            signature = compute_state_signature(state)
            state_key = make_state_key(control_law_id, coeff, lookahead)
            out[(control_law_id, coeff, lookahead)] = {
                "state_key": state_key,
                "control_law_id": control_law_id,
                "coeff": coeff,
                "lookahead": lookahead,
                "expressions": exprs,
                "state": state,
                "signature": signature,
            }
    return out


def make_state_key(control_law_id: str, coeff: float, lookahead: float) -> str:
    return f"{control_law_id}|coeff={coeff:.6g}|lookahead={lookahead:.6g}"


def condition_tuple(speed: float, pitch_deg: float, noise_level: float) -> Tuple[float, float, float]:
    return (float(speed), float(pitch_deg), float(noise_level))


def condition_key(cond: Sequence[float]) -> str:
    return "|".join(f"{float(v):.6g}" for v in cond)


def state_to_dict(state: PBQuotientState) -> Dict[str, object]:
    return {
        "nodes": list(state.nodes),
        "edges": [list(edge) for edge in state.edges],
        "op_mask": list(bool(v) for v in state.op_mask),
        "phys_nodes": {str(k): int(v) for k, v in state.phys_nodes.items()},
        "roots": list(int(v) for v in state.roots),
        "root_sigs": list(state.root_sigs),
    }


def state_from_dict(data: Dict[str, object]) -> PBQuotientState:
    return PBQuotientState(
        nodes=[str(v) for v in data.get("nodes", [])],
        edges=[(int(src), int(dst)) for src, dst in data.get("edges", [])],
        op_mask=[bool(v) for v in data.get("op_mask", [])],
        phys_nodes={str(k): int(v) for k, v in data.get("phys_nodes", {}).items()},
        roots=[int(v) for v in data.get("roots", [])],
        root_sigs=list(data.get("root_sigs", [])),
    )


def replace_state_labels(state: PBQuotientState, labels: Sequence[str]) -> PBQuotientState:
    return PBQuotientState(
        nodes=[str(v) for v in labels],
        edges=list(state.edges),
        op_mask=list(state.op_mask),
        phys_nodes=dict(state.phys_nodes),
        roots=list(state.roots),
        root_sigs=list(state.root_sigs),
    )


def _const_values_by_node(state: PBQuotientState) -> Dict[int, str]:
    children = _children_map(len(state.nodes), state.edges)
    root_sigs = list(getattr(state, "root_sigs", []))
    roots = list(getattr(state, "roots", []))
    out: Dict[int, str] = {}

    def walk(node_id: int, sig: object) -> None:
        if not isinstance(sig, (tuple, list)) or not sig:
            return
        label = str(sig[0])
        if label == "CONST" and len(sig) >= 2:
            out[int(node_id)] = str(sig[1])
            return
        child_ids = list(children[int(node_id)])
        if label in COMMUTATIVE_LABELS:
            child_sigs = list(sig[1]) if len(sig) >= 2 and isinstance(sig[1], (tuple, list)) else []
            aligned_ids: List[int] = []
            unused = list(child_ids)
            for child_sig in child_sigs:
                child_label = str(child_sig[0]) if isinstance(child_sig, (tuple, list)) and child_sig else ""
                match_pos = next(
                    (idx for idx, child_id in enumerate(unused) if str(state.nodes[int(child_id)]) == child_label),
                    0 if unused else -1,
                )
                if match_pos >= 0:
                    aligned_ids.append(int(unused.pop(match_pos)))
            child_ids = aligned_ids
        elif label.startswith("CALL_"):
            child_sigs = list(sig[1]) if len(sig) >= 2 and isinstance(sig[1], (tuple, list)) else []
        else:
            child_sigs = list(sig[1:])
        for child_id, child_sig in zip(child_ids, child_sigs):
            walk(int(child_id), child_sig)

    for root_id, root_sig in zip(roots, root_sigs):
        if 0 <= int(root_id) < len(state.nodes):
            walk(int(root_id), root_sig)
    return out


def state_to_expressions(state: PBQuotientState, const_source: Optional[PBQuotientState] = None) -> List[str]:
    """Best-effort reconstruction of executable expressions from a PB quotient state."""
    labels = list(state.nodes)
    children = _children_map(len(labels), state.edges)
    const_values = _const_values_by_node(const_source or state)

    def encode(node_id: int) -> str:
        label = labels[int(node_id)]
        child_ids = [int(ch) for ch in children[int(node_id)] if labels[int(ch)] not in {"PHYS_N", "PHYS_T"}]
        args = [encode(ch) for ch in child_ids]

        if label.startswith("NAME_"):
            return label[len("NAME_") :]
        if label.startswith("FEATURE_"):
            return label[len("FEATURE_") :]
        if label == "CONST":
            return str(const_values.get(int(node_id), "1.0"))
        if label == "OP_ADD":
            return "(" + " + ".join(args or ["0.0"]) + ")"
        if label == "OP_MUL":
            return "(" + " * ".join(args or ["1.0"]) + ")"
        if label == "OP_SUB":
            if len(args) >= 2:
                return f"({args[0]} - {args[1]})"
            return f"(-{args[0]})" if args else "0.0"
        if label == "OP_DIV":
            if len(args) >= 2:
                return f"({args[0]} / ({args[1]} + 1e-12))"
            return args[0] if args else "0.0"
        if label == "OP_POW":
            if len(args) >= 2:
                return f"({args[0]} ** {args[1]})"
            return args[0] if args else "1.0"
        if label == "OP_MOD":
            if len(args) >= 2:
                return f"({args[0]} % ({args[1]} + 1e-12))"
            return "0.0"
        if label == "OP_NEG":
            return f"(-{args[0]})" if args else "0.0"
        if label == "OP_POS":
            return f"(+{args[0]})" if args else "0.0"
        if label.startswith("CALL_"):
            return f"{label[len('CALL_') :]}(" + ", ".join(args) + ")"
        return args[0] if args else "0.0"

    expressions = []
    for root_id in getattr(state, "roots", []):
        if 0 <= int(root_id) < len(labels):
            expressions.append(encode(int(root_id)))
    return _unique_preserve(expressions)


def _children_map(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    children = [[] for _ in range(num_nodes)]
    for src, dst in edges:
        if 0 <= int(src) < num_nodes and 0 <= int(dst) < num_nodes:
            children[int(src)].append(int(dst))
    return children


def compute_state_signature(state: PBQuotientState) -> str:
    labels = list(state.nodes)
    children = _children_map(len(labels), state.edges)
    cache: Dict[int, str] = {}

    def encode(node_id: int) -> str:
        if node_id in cache:
            return cache[node_id]
        label = labels[node_id]
        child_ids = children[node_id]
        child_sigs = [encode(ch) for ch in child_ids]
        if label in COMMUTATIVE_LABELS:
            child_sigs = sorted(child_sigs)
        if child_sigs:
            sig = f"{label}({','.join(child_sigs)})"
        else:
            sig = label
        cache[node_id] = sig
        return sig

    roots = list(getattr(state, "roots", []))
    root_sigs = sorted(encode(root_id) for root_id in roots if 0 <= int(root_id) < len(labels))
    phys_t = state.phys_nodes.get("T", -1)
    feature_sigs: List[str] = []
    if 0 <= int(phys_t) < len(labels):
        feature_sigs = sorted(encode(ch) for ch in children[int(phys_t)])
    return f"roots=[{';'.join(root_sigs)}]|features=[{';'.join(feature_sigs)}]"


def role_token_mask(base_state: PBQuotientState, node_id: int, vocab: Sequence[str], mask_token: str = "MASK") -> np.ndarray:
    labels = list(base_state.nodes)
    if node_id < 0 or node_id >= len(labels):
        return np.ones(len(vocab), dtype=bool)
    label = labels[node_id]
    allow = np.zeros(len(vocab), dtype=bool)
    for tok_idx, tok in enumerate(vocab):
        if tok in {"PHYS_N", "PHYS_T", mask_token}:
            continue
        if label.startswith("OP_"):
            allow[tok_idx] = tok.startswith("OP_")
        elif label.startswith("CALL_"):
            allow[tok_idx] = tok.startswith("CALL_")
        elif label.startswith("FEATURE_"):
            allow[tok_idx] = tok.startswith("FEATURE_")
        elif label.startswith("NAME_"):
            allow[tok_idx] = tok.startswith("NAME_")
        elif label == "CONST":
            allow[tok_idx] = tok == "CONST"
        else:
            allow[tok_idx] = tok == label
    if np.any(allow):
        return allow
    allow[:] = True
    for tok_idx, tok in enumerate(vocab):
        if tok in {"PHYS_N", "PHYS_T", mask_token}:
            allow[tok_idx] = False
    return allow


def maskable_positions(state: PBQuotientState) -> List[int]:
    out: List[int] = []
    for idx, label in enumerate(state.nodes):
        if label in {"PHYS_N", "PHYS_T"}:
            continue
        out.append(idx)
    return out


def compute_objective(metrics: Sequence[float], weights: Optional[Sequence[float]] = None) -> float:
    weights_arr = np.ones(len(metrics), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    vals = np.asarray(metrics, dtype=float)
    return float(np.dot(weights_arr, vals))


def load_diffusion_records(
    runs_csv: str,
    structs_jsonl: str,
    objective_weights: Optional[Sequence[float]] = None,
    max_rows: int = 0,
) -> Dict[str, object]:
    struct_catalog = load_struct_catalog(structs_jsonl)
    fallback_by_id: Dict[str, Dict[str, object]] = {}
    for entry in struct_catalog.values():
        fallback_by_id.setdefault(str(entry["control_law_id"]), entry)

    records: List[DiffusionRecord] = []
    state_library: Dict[str, Dict[str, object]] = {}
    coeff_grid = set()
    lookahead_grid = set()
    condition_set = set()

    with Path(runs_csv).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            if max_rows and row_idx >= int(max_rows):
                break
            if _as_bool(row.get("failed")):
                continue
            control_law_id = str(row.get("control_law_id") or row.get("guidance_name") or "").strip()
            coeff = _as_float(row.get("coeff"))
            lookahead = _as_float(row.get("lookahead"))
            speed = _as_float(row.get("speed"))
            pitch = _as_float(row.get("pitch_deg"))
            npos = _as_float(row.get("noise_pos_std"))
            nvel = _as_float(row.get("noise_vel_std"))
            natt = _as_float(row.get("noise_att_std_rad"))
            if not control_law_id:
                continue
            if any(not np.isfinite(v) for v in (coeff, lookahead, speed, pitch, npos, nvel, natt)):
                continue
            metrics = [_as_float(row.get(name)) for name in OBJECTIVE_FIELDS]
            if any(not np.isfinite(v) for v in metrics):
                continue
            if any(v < 0 for v in metrics):
                continue
            extra_checks = {name: _as_float(row.get(name)) for name in SEGMENT_FIELDS + CORR_FIELDS + ACCEL_FIELDS}
            if any(not np.isfinite(v) for v in extra_checks.values()):
                continue
            if any(extra_checks[name] < 0 for name in SEGMENT_FIELDS):
                continue
            if metrics[0] > MAX_DISTANCE_LIKE or metrics[1] > MAX_DISTANCE_LIKE or metrics[2] > MAX_DISTANCE_LIKE:
                continue
            if metrics[3] > MAX_CONTROL_EFFORT:
                continue
            flight_time = _as_float(row.get("flight_time"))
            if np.isfinite(flight_time) and flight_time > MAX_FLIGHT_TIME:
                continue
            if any(extra_checks[name] > MAX_DISTANCE_LIKE for name in SEGMENT_FIELDS):
                continue
            if any(abs(extra_checks[name]) > MAX_CORR_MAG for name in CORR_FIELDS):
                continue
            if any(abs(extra_checks[name]) > MAX_ACCEL_MAG for name in ACCEL_FIELDS):
                continue

            struct_entry = struct_catalog.get((control_law_id, coeff, lookahead))
            if struct_entry is None:
                struct_entry = fallback_by_id.get(control_law_id)
            if struct_entry is None:
                continue

            noise_level = infer_noise_level(npos, nvel, natt)
            cond = condition_tuple(speed, pitch, noise_level)
            cond_key = condition_key(cond)
            objective = compute_objective(metrics, weights=objective_weights)
            record = DiffusionRecord(
                state_key=str(struct_entry["state_key"]),
                signature=str(struct_entry["signature"]),
                control_law_id=control_law_id,
                coeff=float(coeff),
                lookahead=float(lookahead),
                cond=cond,
                condition_key=cond_key,
                objective=objective,
                metrics=tuple(float(v) for v in metrics),
            )
            records.append(record)
            coeff_grid.add(float(coeff))
            lookahead_grid.add(float(lookahead))
            condition_set.add(cond_key)
            if record.state_key not in state_library:
                state_library[record.state_key] = {
                    "state_key": record.state_key,
                    "control_law_id": str(struct_entry["control_law_id"]),
                    "coeff": float(coeff),
                    "lookahead": float(lookahead),
                    "expressions": list(struct_entry["expressions"]),
                    "state": struct_entry["state"],
                    "signature": str(struct_entry["signature"]),
                }

    if not records:
        raise RuntimeError("No valid diffusion records loaded.")

    return {
        "records": records,
        "state_library": state_library,
        "coeff_grid": sorted(coeff_grid),
        "lookahead_grid": sorted(lookahead_grid),
        "conditions": sorted(condition_set),
    }


def split_state_keys(
    state_keys: Sequence[str],
    seed: int,
    val_fraction: float = 0.15,
) -> Tuple[List[str], List[str]]:
    keys = sorted({str(k) for k in state_keys})
    rng = np.random.default_rng(int(seed))
    rng.shuffle(keys)
    n_val = int(round(len(keys) * float(val_fraction)))
    n_val = min(max(1, n_val), max(1, len(keys) - 1))
    val_keys = sorted(keys[:n_val])
    train_keys = sorted(keys[n_val:])
    return train_keys, val_keys


def group_records_by_state(records: Sequence[DiffusionRecord]) -> Dict[str, List[DiffusionRecord]]:
    grouped: Dict[str, List[DiffusionRecord]] = {}
    for record in records:
        grouped.setdefault(record.state_key, []).append(record)
    return grouped


def group_records_by_condition(records: Sequence[DiffusionRecord]) -> Dict[str, List[DiffusionRecord]]:
    grouped: Dict[str, List[DiffusionRecord]] = {}
    for record in records:
        grouped.setdefault(record.condition_key, []).append(record)
    return grouped


def quantize_to_grid(value: float, grid: Sequence[float]) -> float:
    values = np.asarray(list(grid), dtype=float)
    if values.size == 0:
        return float(value)
    idx = int(np.argmin(np.abs(values - float(value))))
    return float(values[idx])


def build_condition_lookup(
    records: Sequence[DiffusionRecord],
    coeff_grid: Sequence[float],
    lookahead_grid: Sequence[float],
) -> Dict[str, Dict[Tuple[str, float, float], float]]:
    lookup: Dict[str, Dict[Tuple[str, float, float], float]] = {}
    for record in records:
        coeff_q = quantize_to_grid(record.coeff, coeff_grid)
        lookahead_q = quantize_to_grid(record.lookahead, lookahead_grid)
        lookup.setdefault(record.condition_key, {})[(record.signature, coeff_q, lookahead_q)] = float(record.objective)
    return lookup


def median_split_noise(records: Sequence[DiffusionRecord]) -> Tuple[float, List[str], List[str]]:
    noise_values = sorted({float(r.cond[2]) for r in records})
    if not noise_values:
        return 0.0, [], []
    if len(noise_values) == 1:
        return noise_values[0], [condition_key((0.0, 0.0, noise_values[0]))], []
    median_val = float(np.median(noise_values))
    low_keys = sorted({r.condition_key for r in records if float(r.cond[2]) <= median_val})
    high_keys = sorted({r.condition_key for r in records if float(r.cond[2]) > median_val})
    return median_val, low_keys, high_keys
