"""Saving and loading examples, and overlays that show an example's answer on its image.

In memory, the vertex attributes `pos` and `radius` are in pixels of a 512 x 512 image.
In the files they are fractions of the image size. This module converts between the two.
"""
import json
from pathlib import Path

import cv2 as cv
import networkx as nx
import numpy as np

IMAGE_SIZE = 512
OVERLAY_SIZE = 1024
OVERLAY_COLOR = (255, 0, 255)


def save_example(folder: Path, name: str, image: np.ndarray, graph: nx.Graph) -> None:
    saved = nx.Graph()
    for v, data in graph.nodes(data=True):
        saved.add_node(v, pos=[float(x) / IMAGE_SIZE for x in data["pos"]],
                       radius=float(data["radius"]) / IMAGE_SIZE)
    saved.add_edges_from(graph.edges)

    (folder / f"{name}.json").write_text(json.dumps(nx.node_link_data(saved), indent=2), encoding="utf-8")
    if not cv.imwrite(str(folder / f"{name}.png"), image):
        raise OSError(f"could not write {folder / name}.png")


def load_example(folder: Path, name: str) -> tuple[np.ndarray, nx.Graph]:
    """The image as saved (with its alpha channel, if it has one) and the answer."""
    image = cv.imread(str(folder / f"{name}.png"), cv.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(folder / f"{name}.png")
    graph = nx.node_link_graph(json.loads((folder / f"{name}.json").read_text(encoding="utf-8")))
    for data in graph.nodes.values():
        data["pos"] = np.array(data["pos"]) * IMAGE_SIZE
        data["radius"] *= IMAGE_SIZE
    return image, graph


def on_white(image: np.ndarray) -> np.ndarray:
    """Put a transparent image on a white background. Other images are returned as they are."""
    if image.shape[2] == 3:
        return image
    alpha = image[..., 3:].astype(np.float32) / 255
    return np.round(image[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)


def draw_overlay(image: np.ndarray, graph: nx.Graph) -> np.ndarray:
    """The image, faded, with the answer drawn over it in thin lines."""
    canvas = cv.resize(on_white(image), (OVERLAY_SIZE, OVERLAY_SIZE), interpolation=cv.INTER_AREA)
    canvas = cv.addWeighted(canvas, 0.6, np.full_like(canvas, 255), 0.4, 0)
    scale = OVERLAY_SIZE / IMAGE_SIZE
    center = {v: np.round(data["pos"] * scale - 0.5).astype(int).tolist() for v, data in graph.nodes(data=True)}

    for u, v in graph.edges:
        cv.line(canvas, center[u], center[v], OVERLAY_COLOR, 1, cv.LINE_AA)
    for v, data in graph.nodes(data=True):
        radius = round(data["radius"] * scale)
        cv.circle(canvas, center[v], radius, OVERLAY_COLOR, 2, cv.LINE_AA)
        corner = (center[v][0] + radius, center[v][1] - radius)
        cv.putText(canvas, str(v), corner, cv.FONT_HERSHEY_SIMPLEX, 0.8, OVERLAY_COLOR, 2, cv.LINE_AA)
    return canvas


def contact_sheet(tiles: list[np.ndarray], columns: int = 5, tile_size: int = 480) -> np.ndarray:
    """Several images as one grid, with grey lines between them."""
    small = [cv.copyMakeBorder(cv.resize(t, (tile_size, tile_size), interpolation=cv.INTER_AREA),
                               2, 2, 2, 2, cv.BORDER_CONSTANT, value=(150, 150, 150)) for t in tiles]
    small += [np.full_like(small[0], 255)] * (-len(small) % columns)
    return np.vstack([np.hstack(small[i:i + columns]) for i in range(0, len(small), columns)])
