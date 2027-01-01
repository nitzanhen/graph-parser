"""Vertex positions, and the readability checks. Geometry only."""
import networkx as nx
import numpy as np

from .drawing import IMAGE_SIZE

MARGIN = 0.1 * IMAGE_SIZE  # kept free on each side
VERTEX_GAP = 6             # least distance between the outlines of two vertices


# ---------- Layouts ----------

def possible_layouts(graph: nx.Graph) -> list[str]:
    names = ["spring", "kamada-kawai", "circular", "random"]
    if nx.is_bipartite(graph):
        names.append("bipartite")
    if nx.is_connected(graph):
        names.append("bfs")
    return names


def place_vertices(graph: nx.Graph, layout: str, rng: np.random.Generator) -> np.ndarray:
    """Positions as an (n, 2) array; row v is vertex v."""
    align = str(rng.choice(["vertical", "horizontal"]))
    if layout == "spring":
        pos = nx.spring_layout(graph, method="energy", seed=int(rng.integers(2**32)))
    elif layout == "kamada-kawai":
        pos = nx.kamada_kawai_layout(graph)
    elif layout == "circular":
        pos = nx.circular_layout(rng.permutation(len(graph)).tolist())
    elif layout == "bipartite":
        pos = nx.bipartite_layout(graph, _one_side(graph, rng), align=align)
    elif layout == "bfs":
        pos = nx.bfs_layout(graph, int(rng.integers(len(graph))), align=align)
    elif layout == "random":
        pos = _random_positions(len(graph), rng)
    else:
        raise ValueError(f"unknown layout: {layout}")

    # NetworkX puts the vertices in [-1, 1] x [-1, 1].
    unit = np.array([pos[v] for v in range(len(graph))])
    return IMAGE_SIZE / 2 + (IMAGE_SIZE / 2 - MARGIN) * unit


def _one_side(graph: nx.Graph, rng: np.random.Generator) -> list[int]:
    """One side of a bipartite graph. Each component has two, and either may be the one."""
    side = []
    for component in nx.connected_components(graph):
        start = min(component)
        parity = int(rng.integers(2))
        distance = nx.single_source_shortest_path_length(graph, start)
        side += [v for v in sorted(component) if distance[v] % 2 == parity]
    return side


def _random_positions(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Uniform points in [-1, 1] x [-1, 1], each redrawn until it keeps its distance from the others."""
    spacing = 1 / np.sqrt(n)  # low enough that there is always plenty of room left
    points: list[np.ndarray] = []
    while len(points) < n:
        candidate = rng.uniform(-1, 1, 2)
        if all(np.linalg.norm(candidate - p) >= spacing for p in points):
            points.append(candidate)
    return points


# ---------- Readability ----------

def path_vertex_distances(paths: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """The (m, n) distances from m polylines, given as an (m, k, 2) array, to n points."""
    start = paths[:, :-1, None]                     # (m, k-1, 1, 2)
    step = paths[:, 1:, None] - start
    to_vertex = pos - start                         # (m, k-1, n, 2)
    # t is where on each segment the nearest point lies: 0 at its start, 1 at its end.
    t = (to_vertex * step).sum(-1) / np.maximum((step**2).sum(-1), 1e-12)
    nearest = t.clip(0, 1)[..., None] * step
    return np.linalg.norm(to_vertex - nearest, axis=-1).min(axis=1)


def vertices_apart(pos: np.ndarray, radii: np.ndarray) -> bool:
    distance = np.linalg.norm(pos[:, None] - pos, axis=-1)
    np.fill_diagonal(distance, np.inf)
    return bool((distance >= radii[:, None] + radii + VERTEX_GAP).all())


def edges_clear(edges: np.ndarray, paths: np.ndarray, pos: np.ndarray, radii: np.ndarray,
                thickness: float) -> np.ndarray:
    """For each edge, whether it stays clear of every vertex other than its own two."""
    distance = path_vertex_distances(paths, pos)
    np.put_along_axis(distance, edges, np.inf, axis=1)
    return (distance >= radii + thickness / 2).all(axis=1)
