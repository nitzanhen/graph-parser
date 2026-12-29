import networkx as nx
import random
import numpy as np
import numpy.typing as npt
import cv2 as cv
import json
from os import path
import math

image_dim = 512
background   = (246, 249, 250)  # #FAF9F6
vertex_color = (165, 110, 58)   # #3A6EA5
edge_color   = (100, 178, 200)  # #C8B264

vertex_radius = 8
edge_thickness = 2

overlay_radius = vertex_radius + 2
overlay_color = (255, 0, 255)
overlay_thickness = 1

margin = 0.1

data_path = './data/temp'

RNG = np.random.Generator


# Converts a point (x,y) in [0, 1] to a pixel in the image.
def to_pixel(point) -> tuple[int, int]:
    return (
        int(point[0] * image_dim),
        int(point[1] * image_dim),
    )

def nx_seed(rng: RNG) -> int:
    return int(rng.integers(2 ** 32))

# Creates a random graph
def sample_graph(n: int, m: int, rng: RNG):
    graph = nx.gnm_random_graph(n, m, seed=nx_seed(rng))

    return graph
    

def layout_graph(graph, rng: RNG):
    pos = nx.spring_layout(graph, seed=nx_seed(rng), method='energy')
    # pos = nx.forceatlas2_layout(graph, seed=nx_seed(), gravity=5)
    # pos = nx.rescale_layout_dict(pos, 1)

    # Normalize coordinate -- [-1, 1] to [margin, 1 - margin]
    for node, p in pos.items():
        p = (p + 1) / 2
        p = margin + (1 - 2 * margin) * p
        pos[node] = p

    nx.set_node_attributes(
        graph, 
        { node: p for node, p in pos.items() },
        'pos'
    )

NPVertex = npt.NDArray[np.float64]
def distance_node_edge(node: NPVertex, edge: tuple[NPVertex, NPVertex]) -> float:
    u,v = edge
    d = v - u
    t = np.inner(node - u, d) / np.inner(d, d)
    t = np.clip(t, 0, 1)
    proj = u + t * d

    return np.linalg.norm(node - proj)
    
# Checks whether the line segment between two nodes u,v intersects any other nodes.
# "Intersection" here is not strict, but rather means that the node is sufficiently close to the segment.
def segment_intersects_nodes(u: str, v: str, graph) -> bool:
    positions = nx.get_node_attributes(graph, 'pos')
    x = positions[u]
    y = positions[v]
    for node_id in graph.nodes:
        node = positions[node_id]
        if node_id == u or node_id == v:
            continue

        dist = distance_node_edge(node, (x,y))
        if dist < (vertex_radius + 1) / image_dim:
            return True

    return False
            
# Check that the graph is readable, and can't be sensibly interpreted in more than one way.
def is_ambiguous(graph) -> bool:
    positions = nx.get_node_attributes(graph, 'pos')

    # Checks for nodes which are too close
    for id1 in graph.nodes:
        for id2 in graph.nodes:
            if id1 == id2:
                continue

            node1 = positions[id1]
            node2 = positions[id2]
            if np.linalg.norm(node1 - node2) < 2 * (vertex_radius + 3) / image_dim:
                return True

    # Checks for nodes which are drawn over unrelated edges
    for source, target in graph.edges:
        if segment_intersects_nodes(source, target, graph):
            return True

    return False

# Swaps some edges of the graph at random, 
# to prevent the data from biasing towards "vertices are connected iff they're close"
def swap_edges(graph, rng: RNG):
    clear_non_edges = []
    for (u, v) in nx.non_edges(graph):
        if u != v and not segment_intersects_nodes(u, v, graph):
            clear_non_edges.append((u,v))

    k = round(rng.uniform(0, 0.7) * graph.number_of_edges())
    k = min(k, len(clear_non_edges))

    edges = list(graph.edges())
    edges_to_remove = rng.choice(len(edges), size=k, replace=False)
    edges_to_add = rng.choice(len(clear_non_edges), size=k, replace=False)

    graph.remove_edges_from([edges[i] for i in edges_to_remove])
    graph.add_edges_from([clear_non_edges[i] for i in edges_to_add])

    return graph
            

# Draws the graph onto an image
def render(graph):
    image = np.full((image_dim, image_dim, 3), background, np.uint8)

    for (v, u) in graph.edges:
        pos1 = to_pixel(graph.nodes[v]['pos'])
        pos2 = to_pixel(graph.nodes[u]['pos'])
        cv.line(image, pos1, pos2, edge_color, edge_thickness, lineType=cv.LINE_AA)

    for _, data in graph.nodes(data=True):
        cv.circle(image, to_pixel(data['pos']), vertex_radius, vertex_color, -1, lineType=cv.LINE_AA)

    # cv.imshow('image', image)
    # cv.waitKey(0)

    return image


def save(graph, image, seed):
    with open(path.join(data_path, f'{seed}.json'), 'w', encoding='utf-8') as file:
        positions = {
            id: pos.tolist() for id, pos in nx.get_node_attributes(graph, 'pos').items()
        }
        nx.set_node_attributes(graph, positions, 'pos')
        file.write(json.dumps(
            nx.readwrite.node_link_data(graph),
            indent=4
        ))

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
    for seed in range(40):
        # seed = random.randrange(2**32 - 1)
        rng = np.random.default_rng(seed)
        n = int(rng.integers(4, 15))
        m = int(rng.integers(n - 1, 2*n))
        m = min(m, n * (n-1) // 2)
        graph = None
        for _ in range(50):
            graph = sample_graph(n, m, rng)
            layout_graph(graph, rng)
            if not is_ambiguous(graph):
                break
        else:
            raise Exception('max retries')
        
        swap_edges(graph, rng)
        assert graph.number_of_edges() == m
        assert not is_ambiguous(graph)

        image = render(graph)
        save(graph, image, seed)

        overlay(seed)