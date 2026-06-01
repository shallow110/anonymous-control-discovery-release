import ast
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ProgramGraph:
    nodes: List[str]
    edges: List[Tuple[int, int]]


def _op_name(node: ast.AST) -> str:
    if isinstance(node, ast.Add):
        return "OP_ADD"
    if isinstance(node, ast.Sub):
        return "OP_SUB"
    if isinstance(node, ast.Mult):
        return "OP_MUL"
    if isinstance(node, ast.Div):
        return "OP_DIV"
    if isinstance(node, ast.Pow):
        return "OP_POW"
    if isinstance(node, ast.Mod):
        return "OP_MOD"
    return "OP_UNKNOWN"


def _unary_name(node: ast.AST) -> str:
    if isinstance(node, ast.USub):
        return "OP_NEG"
    if isinstance(node, ast.UAdd):
        return "OP_POS"
    return "OP_UNARY"


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return f"CALL_{node.id}"
    return "CALL_UNKNOWN"


def _walk(node: ast.AST, nodes: List[str], edges: List[Tuple[int, int]], parent: int, depth: int, depths: List[int]) -> int:
    idx = len(nodes)
    label = "UNKNOWN"

    if isinstance(node, ast.BinOp):
        label = _op_name(node.op)
    elif isinstance(node, ast.UnaryOp):
        label = _unary_name(node.op)
    elif isinstance(node, ast.Call):
        label = _call_name(node.func)
    elif isinstance(node, ast.Name):
        label = f"NAME_{node.id}"
    elif isinstance(node, ast.Constant):
        label = "CONST"

    nodes.append(label)
    depths.append(depth)
    if parent >= 0:
        edges.append((parent, idx))

    if isinstance(node, ast.BinOp):
        _walk(node.left, nodes, edges, idx, depth + 1, depths)
        _walk(node.right, nodes, edges, idx, depth + 1, depths)
    elif isinstance(node, ast.UnaryOp):
        _walk(node.operand, nodes, edges, idx, depth + 1, depths)
    elif isinstance(node, ast.Call):
        for arg in node.args:
            _walk(arg, nodes, edges, idx, depth + 1, depths)

    return idx


def parse_expression(expr: str) -> Tuple[ProgramGraph, List[int]]:
    tree = ast.parse(expr, mode="eval")
    nodes: List[str] = []
    edges: List[Tuple[int, int]] = []
    depths: List[int] = []
    _walk(tree.body, nodes, edges, -1, 0, depths)
    return ProgramGraph(nodes=nodes, edges=edges), depths
