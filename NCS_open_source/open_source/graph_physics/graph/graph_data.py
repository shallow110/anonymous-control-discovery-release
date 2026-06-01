from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class GraphData:
    node_idx: np.ndarray
    neighbors: List[List[int]]
    phys_nodes: Dict[str, int]
    op_mask: np.ndarray


def build_neighbors(num_nodes: int, edges: List[Tuple[int, int]]) -> List[List[int]]:
    neighbors: List[List[int]] = [[] for _ in range(num_nodes)]
    for src, dst in edges:
        if src < 0 or dst < 0:
            continue
        if src >= num_nodes or dst >= num_nodes:
            continue
        neighbors[src].append(dst)
        neighbors[dst].append(src)
    return neighbors
