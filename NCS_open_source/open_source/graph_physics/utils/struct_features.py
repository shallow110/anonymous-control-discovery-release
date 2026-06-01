import ast
import hashlib
from typing import Dict, Iterable, List, Tuple

import numpy as np

from graph_physics.graph.ast_graph import _call_name, _op_name, _unary_name


COMMUTATIVE = {"OP_ADD", "OP_MUL"}


def _hash_to_index(text: str, dim: int) -> int:
    digest = hashlib.md5(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % dim


def _collect_nary(node: ast.AST, op_type: type) -> List[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, op_type):
        return _collect_nary(node.left, op_type) + _collect_nary(node.right, op_type)
    return [node]


def _signature(node: ast.AST, seen: set, max_depth: int, depth: int) -> str:
    if max_depth > 0 and depth > max_depth:
        sig = "DEPTH"
        seen.add(sig)
        return sig

    if isinstance(node, ast.BinOp):
        op_label = _op_name(node.op)
        if op_label in COMMUTATIVE:
            operands = _collect_nary(node, type(node.op))
            child_sigs = [_signature(ch, seen, max_depth, depth + 1) for ch in operands]
            child_sigs = sorted(child_sigs)
            sig = f"{op_label}({','.join(child_sigs)})"
        else:
            left_sig = _signature(node.left, seen, max_depth, depth + 1)
            right_sig = _signature(node.right, seen, max_depth, depth + 1)
            sig = f"{op_label}({left_sig},{right_sig})"
        seen.add(sig)
        return sig

    if isinstance(node, ast.UnaryOp):
        op_label = _unary_name(node.op)
        child_sig = _signature(node.operand, seen, max_depth, depth + 1)
        sig = f"{op_label}({child_sig})"
        seen.add(sig)
        return sig

    if isinstance(node, ast.Call):
        label = _call_name(node.func)
        child_sigs = [_signature(arg, seen, max_depth, depth + 1) for arg in node.args]
        sig = f"{label}({','.join(child_sigs)})"
        seen.add(sig)
        return sig

    if isinstance(node, ast.Name):
        sig = f"NAME_{node.id}"
        seen.add(sig)
        return sig

    if isinstance(node, ast.Constant):
        sig = "CONST"
        seen.add(sig)
        return sig

    sig = "UNKNOWN"
    seen.add(sig)
    return sig


def _collect_op_paths(node: ast.AST, op_path: List[str], out: List[List[str]], max_len: int) -> None:
    label = None
    children: List[ast.AST] = []
    if isinstance(node, ast.BinOp):
        label = _op_name(node.op)
        if label in COMMUTATIVE:
            children = _collect_nary(node, type(node.op))
        else:
            children = [node.left, node.right]
    elif isinstance(node, ast.UnaryOp):
        label = _unary_name(node.op)
        children = [node.operand]
    elif isinstance(node, ast.Call):
        label = _call_name(node.func)
        children = list(node.args)

    if label is not None:
        new_path = op_path + [label]
    else:
        new_path = op_path

    if not children:
        if new_path:
            out.append(new_path)
        return

    for child in children:
        _collect_op_paths(child, new_path, out, max_len)


def build_struct_feature_map(
    guidance_exprs: Dict[str, List[str]],
    dim: int = 512,
    subtree_depth: int = 0,
    path_depth: int = 4,
) -> Dict[str, np.ndarray]:
    features: Dict[str, np.ndarray] = {}
    dim = int(max(8, dim))
    for gname, exprs in guidance_exprs.items():
        vec = np.zeros(dim, dtype=float)
        for expr in exprs:
            if not expr:
                continue
            try:
                tree = ast.parse(expr, mode="eval")
            except Exception:
                continue
            seen = set()
            _signature(tree.body, seen, subtree_depth, 0)
            for sig in seen:
                idx = _hash_to_index("SUB:" + sig, dim)
                vec[idx] += 1.0

            paths: List[List[str]] = []
            _collect_op_paths(tree.body, [], paths, path_depth)
            for path in paths:
                max_len = min(len(path), max(1, path_depth))
                for k in range(1, max_len + 1):
                    token = ">".join(path[-k:])
                    idx = _hash_to_index("PATH:" + token, dim)
                    vec[idx] += 1.0

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        features[gname] = vec
    return features


def build_struct_feature_batch(
    names: Iterable[str],
    feature_map: Dict[str, np.ndarray],
    dim: int,
) -> np.ndarray:
    name_list = [str(n) for n in names]
    out = np.zeros((len(name_list), dim), dtype=float)
    for i, name in enumerate(name_list):
        feat = feature_map.get(str(name))
        if feat is None:
            continue
        out[i] = feat
    return out
