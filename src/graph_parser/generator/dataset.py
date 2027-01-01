"""Makes a dataset: the config, the generation loop, and the command line.

    uv run python -m graph_parser.generator.dataset --copies 1 --random 50 --seed 0
"""
import argparse
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import cv2 as cv
import networkx as nx
import numpy as np

from ..storage import contact_sheet, draw_overlay, load_example, save_example
from .catalogue import RANDOM_KINDS, catalogue, random_graph
from .drawing import Color, Drawing, Style, edge_array
from .effects import edge_path, swap_edges
from .layout import edges_clear, place_vertices, possible_layouts, vertices_apart
from .render import render_ink

MAX_ATTEMPTS = 50
MAX_REDRAWS = 10
TEMP = Path("data/temp")

type Range = tuple[float, float]

# Blue, green, red.
INKS: tuple[Color, ...] = (
    (35, 30, 30),     # black
    (150, 60, 25),    # blue
    (45, 40, 185),    # red
    (60, 115, 30),    # green
    (95, 90, 90),     # pencil grey
)


@dataclass(frozen=True)
class Config:
    seed: int = 0
    copies: int = 1             # drawings of each catalogue graph
    random_per_kind: int = 50   # drawings of random graphs, for each of RANDOM_KINDS

    radius: Range = (6, 14)
    thickness: Range = (2, 4)
    inks: tuple[Color, ...] = INKS
    ink_variation: float = 15   # each colour channel is moved by up to this much
    same_ink: float = 0.7       # probability that vertices and edges have the same colour

    swap_probability: float = 0.3
    swap_share: Range = (0.1, 0.7)
    wobble_probability: float = 0.8
    wobble: Range = (0.02, 0.10)


@dataclass
class Record:
    """What happened while one image was made, for the statistics."""
    kind: str
    tried: list[str]        # the layout of each attempt; the last one was accepted
    vertices: int
    edges: int
    redrawn: int            # edges that needed more than one try
    straightened: int       # edges that fell back to a straight line
    seconds: float


# ---------- One image ----------

def draw_style(config: Config, rng: np.random.Generator) -> Style:
    def effect(probability: float, strength: Range) -> float:
        # Both numbers are always drawn, so that a change of one effect does not alter the others.
        applies, value = rng.random() < probability, float(rng.uniform(*strength))
        return value if applies else 0.0

    def ink() -> Color:
        base = np.array(config.inks[rng.integers(len(config.inks))])
        shifted = base + rng.uniform(-config.ink_variation, config.ink_variation, 3)
        b, g, r = shifted.round().clip(0, 255).astype(int).tolist()
        return b, g, r

    vertex_color, other_color = ink(), ink()
    return Style(
        radius=float(rng.uniform(*config.radius)),
        thickness=float(rng.uniform(*config.thickness)),
        vertex_color=vertex_color,
        edge_color=vertex_color if rng.random() < config.same_ink else other_color,
        swap_share=effect(config.swap_probability, config.swap_share),
        wobble=effect(config.wobble_probability, config.wobble),
    )


def arrange(base: nx.Graph, style: Style, radii: np.ndarray,
            rng: np.random.Generator) -> tuple[nx.Graph, np.ndarray, list[str]]:
    """Find a layout that is readable with straight edges.

    Returns the graph after edge swaps, the positions, and the layouts that were tried.
    """
    layouts = possible_layouts(base)
    tried = []
    for _ in range(MAX_ATTEMPTS):
        tried.append(str(rng.choice(layouts)))
        pos = place_vertices(base, tried[-1], rng)
        if not vertices_apart(pos, radii):
            continue
        graph = base
        if style.swap_share:
            graph = swap_edges(base, pos, radii, style.thickness, style.swap_share, rng)
        edges = edge_array(graph)
        if edges_clear(edges, pos[edges], pos, radii, style.thickness).all():
            return graph, pos, tried
    raise RuntimeError(f"no readable arrangement in {MAX_ATTEMPTS} attempts, tried {Counter(tried)}")


def draw_edges(edges: np.ndarray, pos: np.ndarray, radii: np.ndarray, style: Style,
               rng: np.random.Generator) -> tuple[np.ndarray, int, int]:
    """Draw every edge with its effects, and redraw only the unreadable ones.

    Returns the paths, how many edges were redrawn, and how many ended up straight.
    """
    paths = np.array([edge_path(pos[u], pos[v], style.wobble, rng) for u, v in edges])

    def unreadable(among: np.ndarray) -> np.ndarray:
        return among[~edges_clear(edges[among], paths[among], pos, radii, style.thickness)]

    def redraw(which: np.ndarray, wobble: float) -> None:
        for i in which:
            u, v = edges[i]
            paths[i] = edge_path(pos[u], pos[v], wobble, rng)

    bad = unreadable(np.arange(len(edges)))
    redrawn = len(bad)
    for _ in range(MAX_REDRAWS):
        if len(bad) == 0:
            break
        redraw(bad, style.wobble)
        bad = unreadable(bad)
    redraw(bad, wobble=0)  # straight edges are readable, because the arrangement was accepted
    return paths, redrawn, len(bad)


def make_drawing(config: Config, index: int, kind: str, base: nx.Graph | None) -> tuple[Drawing, Style, Record]:
    """Make the drawing with the given index. If base is None, make a random graph of this kind first."""
    # Each stage has its own random stream, so that a change in one does not alter the others.
    # Add new streams at the end.
    streams = np.random.SeedSequence([config.seed, index]).spawn(4)
    graph_rng, style_rng, arrange_rng, edge_rng = (np.random.default_rng(s) for s in streams)

    if base is None:
        base = random_graph(kind, graph_rng)
    style = draw_style(config, style_rng)
    radii = np.full(len(base), style.radius)

    try:
        graph, pos, tried = arrange(base, style, radii, arrange_rng)
    except RuntimeError as error:
        raise RuntimeError(f"seed {config.seed}, index {index}, {kind}: {error}") from None
    edges = edge_array(graph)
    paths, redrawn, straightened = draw_edges(edges, pos, radii, style, edge_rng)

    assert len(edges) == base.number_of_edges(), "swaps changed the number of edges"
    assert vertices_apart(pos, radii) and edges_clear(edges, paths, pos, radii, style.thickness).all()

    record = Record(kind, tried, len(pos), len(edges), redrawn, straightened, seconds=0)
    return Drawing(edges, pos, radii, paths), style, record


def make_example(config: Config, folder: Path, job: tuple[int, str, nx.Graph | None]) -> Record:
    """Make one example and save it."""
    start = time.perf_counter()
    index, kind, base = job
    drawing, style, record = make_drawing(config, index, kind, base)
    save_example(folder, example_name(index), render_ink(drawing, style), drawing.to_graph())
    record.seconds = time.perf_counter() - start
    return record


# ---------- The whole dataset ----------

def example_name(index: int) -> str:
    return f"{index:06d}"


def list_jobs(config: Config) -> list[tuple[int, str, nx.Graph | None]]:
    """What to draw: (index, kind, base graph). Random graphs have no base graph yet."""
    jobs = [(f"catalogue: {family}", graph) for _ in range(config.copies) for family, _, graph in catalogue()]
    jobs += [(kind, None) for kind in RANDOM_KINDS for _ in range(config.random_per_kind)]
    return [(i, kind, graph) for i, (kind, graph) in enumerate(jobs)]


def prepare_folder(folder: Path, overwrite: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if not any(folder.iterdir()):
        return
    if not overwrite:
        raise FileExistsError(f"{folder} is not empty")
    if TEMP.resolve() not in folder.resolve().parents:
        raise PermissionError(f"only folders inside {TEMP} can be overwritten, not {folder}")
    for path in folder.iterdir():  # only files that this program wrote
        if re.fullmatch(r"\d{6}\.(png|json)|overlays\.png", path.name):
            path.unlink()


def make_dataset(config: Config, folder: Path, overwrite: bool = False) -> list[Record]:
    prepare_folder(folder, overwrite)
    # The images are made in parallel, so each process should use a single thread.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(initializer=cv.setNumThreads, initargs=(1,)) as pool:
        return list(pool.map(partial(make_example, config, folder), list_jobs(config), chunksize=8))


def print_statistics(records: list[Record]) -> None:
    n = len(records)
    edges = sum(r.edges for r in records)
    print(f"{n} images, on average {np.mean([r.vertices for r in records]):.1f} vertices and {edges / n:.1f} edges")
    print("\nmix")
    for kind, count in Counter(r.kind for r in records).most_common():
        print(f"  {kind:30} {count:6} {count / n:6.1%}")

    attempts = [len(r.tried) for r in records]
    print(f"\nattempts per image: {np.mean(attempts):.2f} on average, at most {max(attempts)}")
    print(f"  {'layout':14} {'accepted':>8} {'share of images':>16} {'acceptance rate':>16}")
    tried = Counter(layout for r in records for layout in r.tried)
    accepted = Counter(r.tried[-1] for r in records)
    for layout, count in tried.most_common():
        print(f"  {layout:14} {accepted[layout]:8} {accepted[layout] / n:16.1%} {accepted[layout] / count:16.1%}")

    print(f"\nedges redrawn: {sum(r.redrawn for r in records) / edges:.2%}")
    print(f"edges that fell back to straight: {sum(r.straightened for r in records) / edges:.2%}")
    print(f"time per image and process: {1000 * np.mean([r.seconds for r in records]):.0f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate drawings of graphs in a folder inside data/temp.")
    parser.add_argument("--name", default="preview", help="name of the folder; its old examples are replaced")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--copies", type=int, default=1, help="drawings of each catalogue graph")
    parser.add_argument("--random", type=int, default=50, help="drawings of each kind of random graph")
    parser.add_argument("--overlays", type=int, default=20, help="number of overlays to put in overlays.png")
    args = parser.parse_args()

    folder = TEMP / args.name
    start = time.perf_counter()
    records = make_dataset(Config(args.seed, args.copies, args.random), folder, overwrite=True)
    print_statistics(records)
    print(f"total time: {time.perf_counter() - start:.1f} s")

    # The overlays are made from the saved files, so that they also test saving and loading.
    chosen = np.random.default_rng(args.seed).permutation(len(records))[:args.overlays]
    if len(chosen):
        sheet = contact_sheet([draw_overlay(*load_example(folder, example_name(i))) for i in sorted(chosen)])
        cv.imwrite(str(folder / "overlays.png"), sheet)
        print(f"wrote {folder / 'overlays.png'}")


if __name__ == "__main__":
    main()
