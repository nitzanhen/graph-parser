"""Prototype: photo_effects.py plus a cast shadow (see cast_shadow below).

The same seed gives the same image as photo_effects.py, apart from the shadow.

Run:  uv run python prototypes/photo_effects_shadow.py [seed]
Writes data/temp/photo-effects-shadow-<seed>.png, which shows the image after each step.

For reading and experimenting. The real version will live in render.py and pixels.py (see SPEC.md).
It does not check readability, so an edge may touch a vertex that it does not belong to.
"""
import sys
from pathlib import Path

import cv2 as cv
import networkx as nx
import numpy as np

PAGE = 1024   # the page is drawn large ...
OUT = 512     # ... and scaled down at the end, which makes the lines smoother


# ---------- 1. Ink ----------
# The ink is one grey image: 0 = no ink, 255 = full ink. Colour is added in step 2.

def draw_stroke(ink, points, thickness, rng):
    """Draw a path as many short segments, whose width and darkness change slowly along it."""
    n = len(points)
    # Pick a few random values and interpolate between them. This gives slow, smooth changes,
    # unlike a new random value for each segment, which would look like static.
    width = thickness * (1 + np.interp(np.arange(n), np.linspace(0, n - 1, 6), rng.normal(0, 0.15, 6)))
    darkness = np.interp(np.arange(n), np.linspace(0, n - 1, 8), rng.normal(0.92, 0.07, 8)).clip(0.6, 1)

    stroke = np.zeros_like(ink)
    pixels = np.round(points * 16).astype(int)   # shift=4 below: coordinates in 1/16 of a pixel
    for i in range(n - 1):
        cv.line(stroke, pixels[i].tolist(), pixels[i + 1].tolist(), int(255 * darkness[i]),
                max(1, round(width[i])), cv.LINE_AA, shift=4)
    np.maximum(ink, stroke, out=ink)             # crossing strokes do not add up


def edge_path(p, q, wobble, rng, n=40):
    """A cubic Bezier curve from p to q (wobble), plus a sine wave (ripple)."""
    t = np.linspace(0, 1, n)[:, None]
    d = q - p
    normal = np.array([-d[1], d[0]])             # perpendicular to the edge, same length
    a, b = rng.uniform(-wobble, wobble, 2)
    c1, c2 = p + d / 3 + a * normal, p + 2 * d / 3 + b * normal
    curve = (1-t)**3 * p + 3*t*(1-t)**2 * c1 + 3*t**2*(1-t) * c2 + t**3 * q

    length = np.linalg.norm(d)
    phase = 2 * np.pi * t * length / rng.uniform(90, 200) + rng.uniform(0, 2 * np.pi)
    return curve + normal / length * rng.uniform(0, 3) * np.sin(phase)


def cut_ends(path, start, end, n=40):
    """Remove the given lengths from both ends of a path."""
    travelled = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    keep = np.linspace(start, travelled[-1] - end, n)
    return np.c_[np.interp(keep, travelled, path[:, 0]), np.interp(keep, travelled, path[:, 1])]


def circle_path(centre, radius, rng, n=36):
    """A hand-drawn circle: slightly oval, and its end does not quite meet its start."""
    turn = 2 * np.pi + rng.uniform(-0.5, 0.5)    # stops early, or overlaps itself
    angle = rng.uniform(0, 2 * np.pi) + np.linspace(0, turn, n)
    r = radius * (1 + 0.07 * np.sin(2 * angle + rng.uniform(0, 2 * np.pi))   # oval
                  + np.linspace(0, rng.uniform(-0.12, 0.12), n))             # drifts in or out
    return centre + np.c_[r * np.cos(angle), r * np.sin(angle)]


def draw_ink(graph, pos, rng):
    ink = np.zeros((PAGE, PAGE), np.uint8)
    radius, thickness, wobble = rng.uniform(17, 26), rng.uniform(3, 6), rng.uniform(0.02, 0.08)
    filled = rng.random() < 0.35

    for u, v in graph.edges:
        path = edge_path(pos[u], pos[v], wobble, rng)
        # Cut about one radius from each end: sometimes a small gap, sometimes a small overlap.
        path = cut_ends(path, *(radius * rng.uniform(0.8, 1.3, 2)))
        draw_stroke(ink, path, thickness, rng)
    for p in pos.values():
        circle = circle_path(p, radius * rng.uniform(0.85, 1.15), rng)
        cv.fillPoly(ink, [circle.astype(int)], 235 if filled else 0, cv.LINE_AA)
        draw_stroke(ink, circle, thickness, rng)
    return ink


# ---------- 2. Paper ----------

def draw_paper(rng):
    """A tinted page: plain, ruled or squared."""
    tint = rng.uniform(205, 245) + rng.uniform(-10, 8, 3)
    paper = np.full((PAGE, PAGE, 3), tint, np.uint8)
    line = (tint - np.array([25, 45, 60]) * rng.uniform(0.5, 1.1)).tolist()   # bluish (BGR order)
    kind, spacing = rng.choice(["plain", "ruled", "squared"]), int(rng.integers(36, 60))
    for k in range(spacing // 2, PAGE, spacing):
        if kind != "plain":
            cv.line(paper, (0, k), (PAGE, k), line, 2, cv.LINE_AA)
        if kind == "squared":
            cv.line(paper, (k, 0), (k, PAGE), line, 2, cv.LINE_AA)
    return paper


def put_ink_on_paper(ink, paper, colour):
    """Alpha blending: where there is 90% ink, show 90% ink colour and 10% paper."""
    alpha = ink[..., None].astype(np.float32) / 255
    return paper * (1 - alpha) + np.float32(colour) * alpha


# ---------- 3. Camera ----------

def tilt_matrix(rng):
    """Move the four corners of the page a little. A photo taken at an angle does the same."""
    corners = np.float32([[0, 0], [PAGE, 0], [PAGE, PAGE], [0, PAGE]])
    moved = corners + rng.uniform(-70, 70, (4, 2)).astype(np.float32)
    # The 3x3 matrix (a homography) that sends the old corners to the new ones, scaled to OUT.
    # The same matrix must be applied to the vertex positions, or the answer would be wrong.
    return cv.getPerspectiveTransform(corners, moved * np.float32(OUT / PAGE))


def uneven_light(image, rng):
    """Multiply by a smooth random surface: a 3x3 grid of random numbers, enlarged to full size."""
    grid = rng.normal(1, 0.13, (3, 3)).astype(np.float32)
    light = cv.resize(grid, (OUT, OUT), interpolation=cv.INTER_CUBIC)
    colour_cast = rng.uniform(0.9, 1.05, 3).astype(np.float32)
    return image * light[..., None] * colour_cast


def cast_shadow(rng):
    """The light left at each pixel (1 = all of it) when a hand or phone blocks part of it."""
    # The object: a rough rectangle, centred near a random side of the image so that it runs off it.
    along, inward = rng.uniform(0.15, 0.85) * OUT, rng.uniform(-0.05, 0.15) * OUT
    centre = [(along, inward), (along, OUT - inward), (inward, along), (OUT - inward, along)][rng.integers(4)]
    half_width, half_height = rng.uniform(0.15, 0.4, 2) * OUT
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [half_width, half_height]
    corners = corners + rng.uniform(-0.06, 0.06, (4, 2)) * OUT       # not a perfect rectangle
    turn = rng.uniform(0, 2 * np.pi)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    polygon = corners @ rotation.T + centre

    # The mask is 1 inside the shadow and 0 outside. Blurring it makes the change gradual:
    # little blur looks like an object close to the page, more blur like one further away.
    mask = np.zeros((OUT, OUT), np.float32)
    cv.fillPoly(mask, [polygon.round().astype(np.int32)], 1.0)
    mask = cv.GaussianBlur(mask, (0, 0), rng.uniform(2, 15))

    light_inside = rng.uniform(0.5, 0.85)
    return 1 - (1 - light_inside) * mask


def lens_and_sensor(image, rng):
    """Slight blur, grain, and JPEG compression."""
    image = cv.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.1))
    image = image + rng.normal(0, rng.uniform(2, 7), (OUT, OUT, 1))
    image = image.clip(0, 255).astype(np.uint8)  # clip first: uint8 wraps around (260 becomes 4)
    _, jpeg = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 90))])
    return cv.imdecode(jpeg, cv.IMREAD_COLOR)


# ---------- All steps ----------

def draw_plain(graph, pos):
    """The graph without any effects: straight lines and perfect dots. Only for comparison."""
    image = np.full((PAGE, PAGE, 3), 255, np.uint8)
    where = {v: p.round().astype(int).tolist() for v, p in pos.items()}
    for u, v in graph.edges:
        cv.line(image, where[u], where[v], (0, 0, 0), 4, cv.LINE_AA)
    for p in where.values():
        cv.circle(image, p, 21, (0, 0, 0), -1, cv.LINE_AA)
    return image


def main(seed):
    rng = np.random.default_rng(seed)
    graph = nx.gnm_random_graph(9, 12, seed=seed)
    pos = {v: PAGE * (0.5 + 0.38 * p) for v, p in nx.kamada_kawai_layout(nx.cycle_graph(9)).items()}

    ink = draw_ink(graph, pos, rng)
    paper = draw_paper(rng)
    page = put_ink_on_paper(ink, paper, colour=[(120, 60, 30), (50, 45, 45), (40, 40, 170)][rng.integers(3)])

    matrix = tilt_matrix(rng)
    table = (70, 85, 100)                        # what shows around the page
    tilted = cv.warpPerspective(page, matrix, (OUT, OUT), flags=cv.INTER_AREA, borderValue=table)
    points = cv.perspectiveTransform(np.float32([list(pos.values())]), matrix)[0]
    lit = uneven_light(tilted, rng)
    # The shadow has its own random stream, so the other steps match photo_effects.py.
    # The real generator will add a shadow to only some images. Here it is always on.
    shadow = cast_shadow(np.random.default_rng([seed, 1]))
    shaded = lit * shadow[..., None]
    photo = lens_and_sensor(shaded, rng)

    # The check: the known answer, moved by the same matrix, drawn over the finished photo.
    answer = photo.copy()
    where = dict(zip(pos, points.round().astype(int).tolist()))
    for u, v in graph.edges:
        cv.line(answer, where[u], where[v], (255, 0, 255), 1, cv.LINE_AA)
    for p in where.values():
        cv.circle(answer, p, 4, (255, 0, 255), -1, cv.LINE_AA)

    steps = {"0. base graph": draw_plain(graph, pos), "1. ink": cv.cvtColor(255 - ink, cv.COLOR_GRAY2BGR), "2. on paper": page, "3a. tilted": tilted,
             "3b. uneven light": lit, "3c. cast shadow": shaded,
             "3d. blur, grain, JPEG": photo, "check: known answer": answer}
    tiles = []
    for name, image in steps.items():
        tile = cv.resize(np.clip(image, 0, 255).astype(np.uint8), (OUT, OUT), interpolation=cv.INTER_AREA)
        bar = np.full((36, OUT, 3), 40, np.uint8)
        cv.putText(bar, name, (12, 25), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv.LINE_AA)
        tiles.append(np.vstack([bar, tile]))

    out = Path("data/temp") / f"photo-effects-shadow-{seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(out), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
    print(f"wrote {out}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
