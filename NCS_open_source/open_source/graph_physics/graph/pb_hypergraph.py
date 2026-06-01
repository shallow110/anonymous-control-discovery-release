from typing import Dict, Iterable, List, Tuple

import ast
import numpy as np

from graph_physics.graph.ast_graph import _call_name, _op_name, _unary_name
from graph_physics.graph.graph_data import GraphData, build_neighbors


COMMUTATIVE = {"OP_ADD", "OP_MUL"}


def _const_key(val: object) -> str:
    if isinstance(val, (int, float)):
        return repr(float(val))
    return str(val)


def _collect_nary(node: ast.AST, op_type: type) -> List[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, op_type):
        return _collect_nary(node.left, op_type) + _collect_nary(node.right, op_type)
    return [node]


class _PBDagBuilder:
    def __init__(self, nodes: List[str] = None, op_mask: List[bool] = None) -> None:
        self.nodes: List[str] = nodes if nodes is not None else []
        self.op_mask: List[bool] = op_mask if op_mask is not None else []
        self.edges: List[Tuple[int, int]] = []
        self.sig_to_node: Dict[Tuple[object, ...], int] = {}
        self.name_nodes: Dict[str, int] = {}

    def _add_node(self, sig: Tuple[object, ...], label: str, is_op: bool) -> int:
        if sig in self.sig_to_node:
            return self.sig_to_node[sig]
        idx = len(self.nodes)
        self.nodes.append(label)
        self.op_mask.append(bool(is_op))
        self.sig_to_node[sig] = idx
        return idx

    def _add_edges(self, parent: int, child_ids: List[int]) -> None:
        for child in child_ids:
            self.edges.append((parent, child))

    def build_from_ast(self, node: ast.AST) -> Tuple[int, Tuple[object, ...]]:
        if isinstance(node, ast.BinOp):
            op_label = _op_name(node.op)
            if op_label in COMMUTATIVE:
                operands = _collect_nary(node, type(node.op))
                children = [self.build_from_ast(ch) for ch in operands]
                child_ids = [c[0] for c in children]
                child_sigs = [c[1] for c in children]
                ordered = sorted(child_sigs, key=lambda s: repr(s))
                sig = (op_label, tuple(ordered))
                idx = self._add_node(sig, op_label, is_op=True)
                self._add_edges(idx, child_ids)
                return idx, sig
            left_id, left_sig = self.build_from_ast(node.left)
            right_id, right_sig = self.build_from_ast(node.right)
            sig = (op_label, left_sig, right_sig)
            idx = self._add_node(sig, op_label, is_op=False)
            self._add_edges(idx, [left_id, right_id])
            return idx, sig

        if isinstance(node, ast.UnaryOp):
            op_label = _unary_name(node.op)
            child_id, child_sig = self.build_from_ast(node.operand)
            sig = (op_label, child_sig)
            idx = self._add_node(sig, op_label, is_op=False)
            self._add_edges(idx, [child_id])
            return idx, sig

        if isinstance(node, ast.Call):
            label = _call_name(node.func)
            children = [self.build_from_ast(arg) for arg in node.args]
            child_ids = [c[0] for c in children]
            child_sigs = [c[1] for c in children]
            sig = (label, tuple(child_sigs))
            idx = self._add_node(sig, label, is_op=False)
            self._add_edges(idx, child_ids)
            return idx, sig

        if isinstance(node, ast.Name):
            label = f"NAME_{node.id}"
            sig = (label,)
            idx = self._add_node(sig, label, is_op=False)
            self.name_nodes[node.id] = idx
            return idx, sig

        if isinstance(node, ast.Constant):
            label = "CONST"
            sig = (label, _const_key(node.value))
            idx = self._add_node(sig, label, is_op=False)
            return idx, sig

        label = "UNKNOWN"
        sig = (label,)
        idx = self._add_node(sig, label, is_op=False)
        return idx, sig


def build_vocab(expressions: Iterable[str]) -> List[str]:
    vocab = {"UNK", "PHYS_N", "PHYS_T"}
    for expr in expressions:
        if not expr:
            continue
        builder = _PBDagBuilder()
        tree = ast.parse(expr, mode="eval")
        builder.build_from_ast(tree.body)
        vocab.update(builder.nodes)
        for name in builder.name_nodes:
            vocab.add(f"FEATURE_{name}")
    return sorted(vocab)


def build_pb_graph(expressions: List[str], vocab: List[str]) -> GraphData:
    nodes: List[str] = ["PHYS_N", "PHYS_T"]
    op_mask: List[bool] = [False, False]
    phys_nodes = {"N": 0, "T": 1}
    builder = _PBDagBuilder(nodes=nodes, op_mask=op_mask)

    for expr in expressions:
        if not expr:
            continue
        tree = ast.parse(expr, mode="eval")
        root_id, _ = builder.build_from_ast(tree.body)
        builder.edges.append((phys_nodes["N"], root_id))

    feature_nodes: Dict[str, int] = {}
    for name, ast_idx in builder.name_nodes.items():
        feat_label = f"FEATURE_{name}"
        feat_idx = len(builder.nodes)
        builder.nodes.append(feat_label)
        builder.op_mask.append(False)
        feature_nodes[name] = feat_idx
        builder.edges.append((phys_nodes["T"], feat_idx))
        builder.edges.append((feat_idx, ast_idx))

    index: Dict[str, int] = {tok: i for i, tok in enumerate(vocab)}
    unk = index.get("UNK", 0)
    node_idx = np.array([index.get(tok, unk) for tok in builder.nodes], dtype=int)
    neighbors = build_neighbors(len(builder.nodes), builder.edges)
    op_mask_arr = np.array(builder.op_mask, dtype=bool)
    return GraphData(node_idx=node_idx, neighbors=neighbors, phys_nodes=phys_nodes, op_mask=op_mask_arr)


def build_guidance_graphs(
    guidance_exprs: Dict[str, List[str]],
    vocab: List[str],
) -> Dict[str, GraphData]:
    graphs: Dict[str, GraphData] = {}
    for gname, exprs in guidance_exprs.items():
        graph = build_pb_graph(exprs, vocab)
        graphs[gname] = graph
    return graphs
