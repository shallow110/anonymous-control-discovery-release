from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

BASE_DIMS = ("L", "T", "M", "RAD")


def make_dim(dim_map: Optional[Dict[str, int]] = None) -> Tuple[int, ...]:
    dim_map = dim_map or {}
    return tuple(int(dim_map.get(name, 0)) for name in BASE_DIMS)


def add_dim(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(x + y for x, y in zip(a, b))


def sub_dim(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(x - y for x, y in zip(a, b))


@dataclass(frozen=True)
class PhysType:
    kind: str
    dim: Optional[Tuple[int, ...]]
    frame: str
    axis: str = "UNKNOWN"

    def is_dimensionless(self) -> bool:
        if self.dim is None:
            return False
        return all(v == 0 for v in self.dim)


UNKNOWN = PhysType(kind="unknown", dim=None, frame="UNKNOWN", axis="UNKNOWN")
TOP = UNKNOWN


def type_is_unknown(t: PhysType) -> bool:
    return t.dim is None or t.kind == "unknown" or t is TOP


def _merge_frame(a: str, b: str) -> Optional[str]:
    if a in ("UNKNOWN", "NONE") and b in ("UNKNOWN", "NONE"):
        return "UNKNOWN"
    if a in ("UNKNOWN", "NONE"):
        return b
    if b in ("UNKNOWN", "NONE"):
        return a
    if a == b:
        return a
    return None


def _merge_axis(a: str, b: str) -> Optional[str]:
    if a in ("UNKNOWN", "NONE") and b in ("UNKNOWN", "NONE"):
        return "UNKNOWN"
    if a in ("UNKNOWN", "NONE"):
        return b
    if b in ("UNKNOWN", "NONE"):
        return a
    if a == b:
        return a
    return None


def _merge_kind(a: str, b: str) -> Optional[str]:
    if a == b:
        return a
    return None


def unify_add(t1: PhysType, t2: PhysType) -> Optional[PhysType]:
    if type_is_unknown(t1) or type_is_unknown(t2):
        return UNKNOWN
    kind = _merge_kind(t1.kind, t2.kind)
    frame = _merge_frame(t1.frame, t2.frame)
    axis = _merge_axis(t1.axis, t2.axis)
    if kind is None or frame is None or axis is None:
        return None
    if t1.dim != t2.dim:
        if kind == "scalar":
            if t1.is_dimensionless() and t2.dim is not None:
                return PhysType(kind=kind, dim=t2.dim, frame=frame, axis=axis)
            if t2.is_dimensionless() and t1.dim is not None:
                return PhysType(kind=kind, dim=t1.dim, frame=frame, axis=axis)
        return None
    return PhysType(kind=kind, dim=t1.dim, frame=frame, axis=axis)


def compose_mul(t1: PhysType, t2: PhysType) -> PhysType:
    if type_is_unknown(t1) or type_is_unknown(t2):
        return UNKNOWN
    if t1.kind == "scalar" and t2.kind == "scalar":
        kind = "scalar"
    elif t1.kind == "scalar" and t2.kind == "vec3":
        kind = "vec3"
    elif t1.kind == "vec3" and t2.kind == "scalar":
        kind = "vec3"
    else:
        return UNKNOWN
    frame = _merge_frame(t1.frame, t2.frame)
    axis = _merge_axis(t1.axis, t2.axis)
    if frame is None or axis is None:
        return UNKNOWN
    dim = add_dim(t1.dim, t2.dim) if t1.dim is not None and t2.dim is not None else None
    return PhysType(kind=kind, dim=dim, frame=frame, axis=axis)


def compose_div(t1: PhysType, t2: PhysType) -> PhysType:
    if type_is_unknown(t1) or type_is_unknown(t2):
        return UNKNOWN
    if t2.kind != "scalar":
        return UNKNOWN
    kind = t1.kind
    frame = _merge_frame(t1.frame, t2.frame)
    axis = _merge_axis(t1.axis, t2.axis)
    if frame is None or axis is None:
        return UNKNOWN
    dim = sub_dim(t1.dim, t2.dim) if t1.dim is not None and t2.dim is not None else None
    return PhysType(kind=kind, dim=dim, frame=frame, axis=axis)


def can_apply_unary(fn: str, t: PhysType) -> bool:
    name = fn.lower()
    if type_is_unknown(t):
        return True
    if t.kind != "scalar":
        return False
    if name in ("sin", "cos", "tan", "tanh", "clip", "arctan", "arctan2"):
        return t.is_dimensionless()
    return True


def infer_op_type(op: str, child_types: Iterable[PhysType]) -> Optional[PhysType]:
    types = list(child_types)
    if not types:
        return UNKNOWN
    if op in ("OP_ADD", "OP_SUB"):
        out = types[0]
        for t in types[1:]:
            out = unify_add(out, t)
            if out is None:
                return None
        return out
    if op == "OP_MUL":
        out = types[0]
        for t in types[1:]:
            out = compose_mul(out, t)
        return out
    if op == "OP_DIV":
        if len(types) < 2:
            return UNKNOWN
        out = compose_div(types[0], types[1])
        return out
    if op == "OP_POW":
        if len(types) < 2:
            return UNKNOWN
        base, exp = types[0], types[1]
        if type_is_unknown(base) or type_is_unknown(exp):
            return UNKNOWN
        if exp.kind != "scalar" or not exp.is_dimensionless():
            return None
        return PhysType(kind=base.kind, dim=None, frame=base.frame)
    if op == "OP_MOD":
        if len(types) < 2:
            return UNKNOWN
        return unify_add(types[0], types[1])
    if op in ("OP_NEG", "OP_POS"):
        return types[0]
    return UNKNOWN
