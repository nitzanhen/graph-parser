"""Effects on the graph and on the shapes that are drawn."""
import networkx as nx
import numpy as np

from .drawing import edge_array
from .layout import edges_clear

PATH_POINTS = 40


def swap_edges(graph: nx.Graph, pos: np.ndarray, radii: np.ndarray, thickness: float,
               share: float, rng: np.random.Generator) -> nx.Graph:
    """Replace a share of the edges with as many non-edges that are clear of other vertices.

    If there are too few such non-edges, fewer edges are swapped.
    """
    edges = edge_array(graph)
    non_edges = edge_array(nx.complement(graph))
    non_edges = non_edges[edges_clear(non_edges, pos[non_edges], pos, radii, thickness)]
    k = min(round(share * len(edges)), len(non_edges))

    swapped = nx.Graph()
    swapped.add_nodes_from(range(len(graph)))
    swapped.add_edges_from(edges[rng.choice(len(edges), len(edges) - k, replace=False)].tolist())
    swapped.add_edges_from(non_edges[rng.choice(len(non_edges), k, replace=False)].tolist())
    return swapped


def edge_path(p: np.ndarray, q: np.ndarray, wobble: float, rng: np.random.Generator) -> np.ndarray:
    """The edge from p to q as a (PATH_POINTS, 2) array of points. With wobble 0 it is straight.

    The curve is a cubic Bezier curve whose inner control points are moved sideways.
    """
    a, b = rng.uniform(-wobble, wobble, 2) if wobble else (0, 0)
    d = q - p
    normal = np.array([-d[1], d[0]])
    c1 = p + d / 3 + a * normal
    c2 = p + 2 * d / 3 + b * normal
    t = np.linspace(0, 1, PATH_POINTS)[:, None]
    return (1 - t)**3 * p + 3 * t * (1 - t)**2 * c1 + 3 * t**2 * (1 - t) * c2 + t**3 * q
