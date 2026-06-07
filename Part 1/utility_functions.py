"""
assignment_utils.py

Utility functions for the Graph-Based Treasure Hunt assignment.
- get_mazes(): returns a fixed list of 3 connected grid mazes (reproducible).
- visualize_mazes(mazes): plots the mazes for inspection.
"""

import networkx as nx
import random
import numpy as np
import math
from heapq import heappush, heappop
import matplotlib.pyplot as plt

def grid_maze(rows, cols, p_remove=0.3, seed=None):
    """
    Generate a connected grid maze:
    - rows, cols: dimensions
    - p_remove: probability to remove each wall (edge)
    - seed: for reproducibility

    Returns:
      G (nx.Graph) with:
        - nodes 0…N-1
        - node attribute 'coord': (row, col)
        - edge attribute 'weight' = 1
        - graph attributes 'start', 'treasure', 'rows', 'cols'
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    while True:
        G = nx.grid_2d_graph(rows, cols)
        for u, v in list(G.edges()):
            if random.random() < p_remove:
                G.remove_edge(u, v)
        if nx.has_path(G, (0, 0), (rows-1, cols-1)):
            mapping = {n: i for i, n in enumerate(G.nodes())}
            coords = {mapping[n]: n for n in G.nodes()}
            G = nx.relabel_nodes(G, mapping)
            nx.set_node_attributes(G, coords, 'coord')
            G.graph['rows'] = rows
            G.graph['cols'] = cols
            nx.set_edge_attributes(G, 1, 'weight')
            G.graph['start'] = mapping[(0, 0)]
            G.graph['treasure'] = mapping[(rows-1, cols-1)]
            return G

def get_mazes():
    """Generate three fixed mazes for the assignment."""
    return [
        grid_maze(5, 5, p_remove=0.2, seed=0),
        grid_maze(8, 8, p_remove=0.3, seed=1),
        grid_maze(10, 10, p_remove=0.35, seed=2),
    ]

def visualize_mazes(mazes):
    """Plot each maze for visual inspection."""
    n = len(mazes)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 4))
    if n == 1:
        axes = [axes]
    for ax, G, idx in zip(axes, mazes, range(1, n+1)):
        pos = {node: coord for node, coord in nx.get_node_attributes(G, 'coord').items()}
        nx.draw(G, pos=pos, ax=ax, with_labels=True, node_size=300,
                node_color='lightblue', edge_color='gray')
        ax.set_title(f'Maze {idx}: {G.graph["rows"]}×{G.graph["cols"]}')
    plt.tight_layout()
    plt.show()

def dijkstra(G,s,t):
    dist,par={s:0},{}
    pq=[(0,s)]
    while pq:
        d,u=heappop(pq)
        if u==t: break
        for v in G.neighbors(u):
            nd=d+1
            if v not in dist or nd<dist[v]:
                dist[v],par[v]=nd,u; heappush(pq,(nd,v))
    path=[t]
    while path[-1]!=s: path.append(par[path[-1]])
    return path[::-1]