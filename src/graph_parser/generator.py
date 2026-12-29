import networkx as nx
import random
import numpy as np
import cv2 as cv
import json
from os import path

image_dim = 512
background   = (246, 249, 250)  # #FAF9F6
vertex_color = (165, 110, 58)   # #3A6EA5
edge_color   = (100, 178, 200)  # #A8B2C8

vertex_radius = 8
edge_thickness = 2

overlay_radius = vertex_radius + 2
overlay_color = (255, 0, 255)
overlay_thickness = 1

margin = 0.1

data_path = './data/temp'

# Converts a point (x,y) in [0, 1] to a pixel in the image.
def to_pixel(point) -> tuple[int, int]:
    return (
        int(point[0] * image_dim),
        int(point[1] * image_dim),
    )

def generate(seed: int):
    rng = np.random.default_rng(seed)
    def nx_seed() -> int:
        return int(rng.integers(2 ** 32))

    n = rng.integers(3, 15)
    m = rng.integers(n - 1, 2*n)
    m = min(m, n * (n-1) // 2)

    graph = nx.gnm_random_graph(n, m, seed=nx_seed())

    pos = nx.spring_layout(graph, seed=nx_seed())
    # pos = nx.forceatlas2_layout(graph, seed=nx_seed(), gravity=5)
    # pos = nx.rescale_layout_dict(pos, 1)

    # Normalize coordinate -- [-1, 1] to [margin, 1 - margin]
    for node, p in pos.items():
        p = (p + 1) / 2
        p = margin + (1 - 2 * margin) * p
        pos[node] = p.tolist()

    nx.set_node_attributes(
        graph, 
        { node: p for node, p in pos.items() },
        'pos'
    )

    with open(path.join(data_path, f'{seed}.json'), 'w', encoding='utf-8') as file:
        file.write(json.dumps(
            nx.readwrite.node_link_data(graph),
            indent=4
        ))

    # Draw the graph
    image = np.full((image_dim, image_dim, 3), background, np.uint8)

    for (v, u) in graph.edges:
        pos1 = to_pixel(graph.nodes[v]['pos'])
        pos2 = to_pixel(graph.nodes[u]['pos'])
        cv.line(image, pos1, pos2, edge_color, edge_thickness, lineType=cv.LINE_AA)

    for _, data in graph.nodes(data=True):
        cv.circle(image, to_pixel(data['pos']), vertex_radius, vertex_color, -1, lineType=cv.LINE_AA)

    # cv.imshow('image', image)
    # cv.waitKey(0)

    cv.imwrite(path.join(data_path, f'{seed}.png'), image)



def overlay(seed: int):
    graph = None
    with open(path.join(data_path, f'{seed}.json')) as file:
        graph = json.loads(file.read())
    image = cv.imread(path.join(data_path, f'{seed}.png'))
    if image is None:
        raise Exception('image is None')

    positions = { node['id']: to_pixel(node['pos']) for node in graph['nodes'] }
    for edge in graph['edges']:
        pos1 = positions[edge['source']]
        pos2 = positions[edge['target']]
        cv.line(image, pos1, pos2, overlay_color, 1, lineType=cv.LINE_AA)

    for id, (x, y) in positions.items():
        cv.circle(image, (x,y), overlay_radius, overlay_color, overlay_thickness, lineType=cv.LINE_AA)
        cv.putText(
            image, 
            f'id={id},x={x},y={y}', 
            org=(x + overlay_radius,y - overlay_radius), 
            fontFace=cv.FONT_HERSHEY_SIMPLEX,
            fontScale=0.4,
            color=overlay_color,
            lineType=cv.LINE_AA
        )

    # cv.imshow('image', image)
    # cv.waitKey(0)
    cv.imwrite(path.join(data_path, f'{seed}-overlay.png'), image)

if __name__ == '__main__':
    for _ in range(20):
        seed = random.randrange(2**32 - 1)
        generate(seed)
        overlay(seed)