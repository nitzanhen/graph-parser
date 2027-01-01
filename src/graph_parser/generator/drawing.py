"""The data that the stages of the generator pass to each other.

All lengths and positions are in pixels of the finished 512 x 512 image.
"""
from dataclasses import dataclass

import networkx as nx
import numpy as np

from ..storage import IMAGE_SIZE

type Color = tuple[int, int, int]  # blue, green, red: the order OpenCV uses


@dataclass(frozen=True)
class Style:
    """The values drawn once per image. An effect that does not apply has strength 0."""
    radius: float
    thickness: float
    vertex_color: Color
    edge_color: Color
    swap_share: float  # share of the edges that are swapped
    wobble: float      # w in SPEC.md


@dataclass
class Drawing:
    """The final graph and its geometry. Vertices are 0, ..., n-1 and index the rows of the arrays."""
    edges: np.ndarray  # (m, 2) vertex pairs, the smaller one first
    pos: np.ndarray    # (n, 2) vertex centres
    radii: np.ndarray  # (n,)
    paths: np.ndarray  # (m, k, 2) every edge as k points, from its smaller vertex to its larger

    def to_graph(self) -> nx.Graph:
        """The answer, in the form that storage.py saves."""
        graph = nx.Graph()
        for v, (p, r) in enumerate(zip(self.pos, self.radii)):
            graph.add_node(v, pos=p, radius=float(r))
        graph.add_edges_from(self.edges.tolist())
        return graph


def edge_array(graph: nx.Graph) -> np.ndarray:
    """The edges as an (m, 2) array, smaller vertex first, sorted."""
    edges = sorted((min(e), max(e)) for e in graph.edges)
    return np.array(edges, dtype=int).reshape(-1, 2)
