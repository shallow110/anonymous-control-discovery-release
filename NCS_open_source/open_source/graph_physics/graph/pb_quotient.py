from dataclasses import dataclass
from typing import Dict, List, Tuple

import ast

import numpy as np

from graph_physics.graph.graph_data import GraphData, build_neighbors
from graph_physics.graph.pb_hypergraph import _PBDagBuilder


@dataclass
class PBQuotientState:
    nodes: List[str]
    edges: List[Tuple[int, int]]
    op_mask: List[bool]
    phys_nodes: Dict[str, int]
    roots: List[int]
    root_sigs: List[Tuple[object, ...]]

    def signature(self) -> str:
        ordered = sorted(self.root_sigs, key=lambda s: repr(s))
        return repr(ordered)

    def to_graph_data(self, vocab: List[str]) -> GraphData:
        index = {tok: i for i, tok in enumerate(vocab)}
        unk = index.get("UNK", 0)
        node_idx = np.array([index.get(tok, unk) for tok in self.nodes], dtype=int)
        neighbors = build_neighbors(len(self.nodes), self.edges)
        op_mask = np.array(self.op_mask, dtype=bool)
        return GraphData(node_idx=node_idx, neighbors=neighbors, phys_nodes=self.phys_nodes, op_mask=op_mask)


def can(expressions: List[str]) -> PBQuotientState:
    nodes: List[str] = ["PHYS_N", "PHYS_T"]
    op_mask: List[bool] = [False, False]
    phys_nodes = {"N": 0, "T": 1}
    builder = _PBDagBuilder(nodes=nodes, op_mask=op_mask)
    roots: List[int] = []
    root_sigs: List[Tuple[object, ...]] = []

    for expr in expressions:
        if not expr:
            continue
        tree = ast.parse(expr, mode="eval")
        root_id, root_sig = builder.build_from_ast(tree.body)
        roots.append(root_id)
        root_sigs.append(root_sig)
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

    return PBQuotientState(
        nodes=builder.nodes,
        edges=builder.edges,
        op_mask=builder.op_mask,
        phys_nodes=phys_nodes,
        roots=roots,
        root_sigs=root_sigs,
    )


def canonicalize_expressions(expressions: List[str]) -> PBQuotientState:
    return can(expressions)
