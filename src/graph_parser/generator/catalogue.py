"""Base graphs: the fixed catalogue, and random graphs. No positions yet."""
from functools import cache

import networkx as nx
import numpy as np

MAX_VERTICES = 15
RANDOM_KINDS = ("random tree", "random bipartite", "random gnm")


def _candidates():
    """Yield (family, name, graph). Of isomorphic graphs, the first is kept."""
    N = MAX_VERTICES
    for n in range(3, 9):
        yield "complete", f"K{n}", nx.complete_graph(n)
    for n in range(3, N + 1):
        yield "cycle", f"C{n}", nx.cycle_graph(n)
    for n in range(2, N + 1):
        yield "path", f"P{n}", nx.path_graph(n)
    for leaves in range(3, N):
        yield "star", f"K1,{leaves}", nx.star_graph(leaves)
    for n in range(4, N + 1):
        yield "wheel", f"W{n}", nx.wheel_graph(n)
    for a in range(2, 6):
        for b in range(a, 11 - a):
            yield "complete bipartite", f"K{a},{b}", nx.complete_bipartite_graph(a, b)
    for a in range(2, N):
        for b in range(a, N // a + 1):
            yield "grid", f"grid {a}x{b}", nx.grid_2d_graph(a, b)
    for n in range(5, 9):
        for i, tree in enumerate(nx.nonisomorphic_trees(n)):
            yield "tree", f"tree {n}.{i}", tree
    yield "named", "Petersen", nx.petersen_graph()
    yield "named", "cube", nx.cubical_graph()
    yield "named", "octahedron", nx.octahedral_graph()
    yield "named", "icosahedron", nx.icosahedral_graph()


@cache
def catalogue() -> list[tuple[str, str, nx.Graph]]:
    """All catalogue graphs as (family, name, graph), without isomorphic duplicates."""
    kept = []
    for family, name, graph in _candidates():
        if not any(nx.faster_could_be_isomorphic(graph, other) and nx.is_isomorphic(graph, other)
                   for _, _, other in kept):
            kept.append((family, name, nx.convert_node_labels_to_integers(graph)))
    return kept


def random_graph(kind: str, rng: np.random.Generator) -> nx.Graph:
    n = int(rng.integers(4, 15))
    m = int(rng.integers(n - 1, 2 * n))
    seed = int(rng.integers(2**32))
    if kind == "random tree":
        return nx.random_labeled_tree(n, seed=seed)
    if kind == "random bipartite":
        a = int(rng.integers(max(2, n // 3), n // 2 + 1))  # NetworkX returns no edges for a = 1
        return nx.Graph(nx.bipartite.gnmk_random_graph(a, n - a, min(m, a * (n - a)), seed=seed))
    if kind == "random gnm":
        return nx.gnm_random_graph(n, min(m, n * (n - 1) // 2), seed=seed)
    raise ValueError(f"unknown kind of random graph: {kind}")
