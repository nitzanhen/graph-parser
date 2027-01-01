"""Draws the finished geometry as ink on a transparent background."""
import cv2 as cv
import numpy as np

from .drawing import IMAGE_SIZE, Drawing, Style

INK_SCALE = 2  # the ink is drawn at twice the size of the finished image
INK_SIZE = INK_SCALE * IMAGE_SIZE

# OpenCV takes whole numbers. With `shift`, they count 1/16 of a pixel.
SHIFT = 4


def _to_ink(points: np.ndarray) -> np.ndarray:
    # A position is measured from the image's corner, but OpenCV counts from the centre of the
    # corner pixel, half a pixel further in.
    return np.round((points * INK_SCALE - 0.5) * 2**SHIFT).astype(np.int32)


def render_ink(drawing: Drawing, style: Style) -> np.ndarray:
    """The drawing as a 1024 x 1024 image with channels blue, green, red, alpha.

    Fully transparent pixels are black. So blend the ink onto a background before resizing it,
    or the black would bleed into the edges of the strokes.
    """
    edge_ink = np.zeros((INK_SIZE, INK_SIZE), np.uint8)
    thickness = max(1, round(style.thickness * INK_SCALE))
    cv.polylines(edge_ink, list(_to_ink(drawing.paths)), False, 255, thickness, cv.LINE_AA, SHIFT)

    vertex_ink = np.zeros_like(edge_ink)
    for center, radius in zip(_to_ink(drawing.pos), drawing.radii):
        cv.circle(vertex_ink, center.tolist(), round(radius * INK_SCALE * 2**SHIFT), 255, -1,
                  cv.LINE_AA, SHIFT)

    # Alpha compositing, vertices over edges. Only a few percent of the pixels hold ink.
    image = np.zeros((INK_SIZE, INK_SIZE, 4), np.uint8)
    inked = (edge_ink | vertex_ink) > 0
    v = vertex_ink[inked, None] / 255
    e = (1 - v) * edge_ink[inked, None] / 255  # what still shows of the edges
    color = (v * style.vertex_color + e * style.edge_color) / (v + e)
    image[inked] = np.round(np.hstack([color, 255 * (v + e)]))
    return image
