from typing import Dict, Iterable, List, Tuple

import numpy as np

from graph_baseline.graph.ast_graph import ProgramGraph, parse_expression


STAT_NAMES: Tuple[str, ...] = (
    "num_nodes",
    "num_edges",
    "max_depth",
    "mean_depth",
    "num_ops",
    "num_calls",
    "num_names",
    "num_consts",
)


def build_vocab(expressions: Iterable[str]) -> List[str]:
    vocab = set()
    for expr in expressions:
        if not expr:
            continue
        graph, _ = parse_expression(expr)
        for label in graph.nodes:
            vocab.add(label)
    return sorted(vocab)


def _graph_stats(graph: ProgramGraph, depths: List[int]) -> np.ndarray:
    num_nodes = len(graph.nodes)
    num_edges = len(graph.edges)
    max_depth = max(depths) if depths else 0
    mean_depth = float(np.mean(depths)) if depths else 0.0

    num_ops = sum(1 for n in graph.nodes if n.startswith("OP_"))
    num_calls = sum(1 for n in graph.nodes if n.startswith("CALL_"))
    num_names = sum(1 for n in graph.nodes if n.startswith("NAME_"))
    num_consts = sum(1 for n in graph.nodes if n == "CONST")

    return np.array(
        [
            num_nodes,
            num_edges,
            max_depth,
            mean_depth,
            num_ops,
            num_calls,
            num_names,
            num_consts,
        ],
        dtype=float,
    )


def featurize_expression(expr: str, vocab: List[str]) -> np.ndarray:
    graph, depths = parse_expression(expr)
    counts = np.zeros(len(vocab), dtype=float)
    index = {token: i for i, token in enumerate(vocab)}
    for label in graph.nodes:
        idx = index.get(label)
        if idx is not None:
            counts[idx] += 1.0
    stats = _graph_stats(graph, depths)
    return np.hstack([counts, stats])


def featurize_expression_set(exprs: List[str], vocab: List[str]) -> np.ndarray:
    if not exprs:
        return np.zeros(len(vocab) + len(STAT_NAMES), dtype=float)
    feats = [featurize_expression(expr, vocab) for expr in exprs]
    return np.mean(np.stack(feats, axis=0), axis=0)
