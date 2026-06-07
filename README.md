# Graph Neural Networks — A Three-Part Exploration

A hands-on journey through Graph Neural Networks (GNNs), from classical shortest-path algorithms to spectral graph theory and spatio-temporal forecasting. This repository contains three self-contained Jupyter notebook modules that progressively build intuition and implementation skill on graph-structured data.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [How to Navigate This Project](#how-to-navigate-this-project)
4. [Setup & Installation](#setup--installation)
5. [Part 1 — Treasure Hunt: GNN vs. Dijkstra](#part-1--treasure-hunt-gnn-vs-dijkstra)
6. [Part 2 — Graph Laplacian & Spectral Regularization](#part-2--graph-laplacian--spectral-regularization)
7. [Part 3 — Spatio-Temporal Traffic Prediction](#part-3--spatio-temporal-traffic-prediction)
8. [Core Theory Reference](#core-theory-reference)
9. [Key Results & Observations](#key-results--observations)
10. [Dependencies](#dependencies)
11. [License & Acknowledgments](#license--acknowledgments)

---

## Project Overview

Graph Neural Networks extend deep learning to **non-Euclidean data** — data where entities (nodes) are connected by relationships (edges). Unlike images or text sequences, graphs have no fixed spatial ordering, so standard convolution and recurrence do not apply directly. GNNs solve this by **message passing**: each node aggregates information from its neighbors to update its representation.

This project explores GNNs across three distinct problem domains:

| Part | Problem | Core Technique | Key Libraries |
|:----:|:--------|:---------------|:--------------|
| **1** | Maze path-finding (imitation learning) | GraphSAGE policy network vs. Dijkstra | NetworkX, PyTorch Geometric |
| **2** | Graph classification with smoothness regularization | Spectral filtering + Laplacian-regularized GCN | SciPy, PyTorch Geometric |
| **3** | Traffic forecasting on a sensor grid | Spatio-Temporal GCN (ST-GCN) | PyTorch |

Each part moves from **theory → implementation → evaluation**, with visualizations and written analysis throughout.

---

## Repository Structure

```
Graph Neural Networks/
│
├── README.md                          ← You are here
│
├── Part 1/
│   ├── Path_Finding_GNN_vs_Djikstra.ipynb   ← Main notebook: maze navigation
│   └── utility_functions.py                 ← Maze generation, Dijkstra, visualization
│
├── Part 2/
│   └── GNN_Laplacian.ipynb                  ← Spectral filtering + regularized GCN
│
└── Part 3/
    └── GNN_Traffic_Prediction.ipynb         ← ST-GCN for traffic forecasting
```

### File-by-File Guide

| File | Purpose | Start Here If… |
|:-----|:--------|:---------------|
| `Part 1/utility_functions.py` | Reusable maze and path-finding utilities | You want to understand how mazes are generated and how Dijkstra works |
| `Part 1/Path_Finding_GNN_vs_Djikstra.ipynb` | Full pipeline: dataset → GraphSAGE training → greedy rollout | You want to see a GNN learn a navigation policy from scratch |
| `Part 2/GNN_Laplacian.ipynb` | Spectral graph theory + Laplacian regularization on MUTAG | You want to understand the math behind graph convolutions |
| `Part 3/GNN_Traffic_Prediction.ipynb` | ST-GCN architecture for time-series prediction on a grid | You want to combine spatial and temporal modeling |

---

## How to Navigate This Project

### Recommended Reading Order

```
Part 1  →  Part 2  →  Part 3
  │           │           │
  │           │           └── Most advanced: spatio-temporal modeling
  │           └── Builds on Part 1's GNN intuition with spectral theory
  └── Best entry point: intuitive graph + supervised learning
```

### Within Each Notebook

Every notebook follows a consistent structure:

1. **Introduction & Learning Outcomes** — What you will build and why
2. **Environment Setup** — `pip install` cells for required packages
3. **Theory / Background** — Markdown explanations of the concepts
4. **Task Sections** — Numbered tasks with deliverables
5. **Implementation Cells** — Your code (models, training loops, evaluation)
6. **Analysis & Discussion** — Written observations and answers to discussion questions

### Quick-Start by Goal

| I want to… | Go to… |
|:-----------|:-------|
| Understand how a GNN navigates a maze | `Part 1/Path_Finding_GNN_vs_Djikstra.ipynb` → Task 2 & 3 |
| See Dijkstra's algorithm in action | `Part 1/utility_functions.py` → `dijkstra()` |
| Learn what the Graph Laplacian is | `Part 2/GNN_Laplacian.ipynb` → Task 1 |
| See Laplacian regularization in a training loop | `Part 2/GNN_Laplacian.ipynb` → Task 2 → `RegGCN` class |
| Build a spatio-temporal model | `Part 3/GNN_Traffic_Prediction.ipynb` → `STGCN` class |
| Understand the full GNN theory stack | [Core Theory Reference](#core-theory-reference) below |

---

## Setup & Installation

### Prerequisites

- Python ≥ 3.8
- Jupyter Notebook or JupyterLab

### Install Dependencies

```bash
# Core scientific stack
pip install numpy scipy matplotlib networkx

# PyTorch (CPU version shown; adjust for your CUDA version)
pip install torch

# PyTorch Geometric (required for Parts 1 & 2)
pip install torch-geometric torch-scatter torch-sparse torch-cluster torch-spline-conv \
  -f https://data.pyg.org/whl/torch-2.3.0+cpu.html
```

### Running the Notebooks

```bash
# Clone the repository
git clone https://github.com/<your-username>/Graph-Neural-Networks.git
cd "Graph Neural Networks"

# Launch Jupyter
jupyter notebook
```

> **Note for Part 1:** The notebook imports `utility_functions` from a local path. When running locally, ensure the import reads:
> ```python
> from utility_functions import get_mazes, visualize_mazes, dijkstra
> ```
> (Remove or update any Kaggle-specific `sys.path.append(...)` lines.)

> **Note for Part 2:** The MUTAG dataset is downloaded automatically on first run via `TUDataset(root='data', name='MUTAG')`.

---

## Part 1 — Treasure Hunt: GNN vs. Dijkstra

**Notebook:** `Part 1/Path_Finding_GNN_vs_Djikstra.ipynb`  
**Utilities:** `Part 1/utility_functions.py`

### What This Part Does

Trains a small **GraphSAGE policy network** to navigate grid mazes by imitating Dijkstra's shortest-path decisions. The GNN sees only a **local neighborhood** (radius-2 ego-graph) at each step — it never has a global view of the maze — yet learns to replicate near-optimal navigation.

### The Problem in Plain Language

Imagine a checkerboard where each square is a **node** and passages between squares are **edges**. Some passages are randomly removed to form walls, but a path from the top-left (start) to the bottom-right (treasure) always exists. We:

1. Compute the **optimal path** with Dijkstra's algorithm (ground truth).
2. Teach a GNN to pick the **next best move** using only a small local view.
3. Let the GNN **walk the maze** greedily and compare its path to the optimal one.

### Theory Applied

#### Graph Representation of a Maze

A maze is modeled as an undirected graph \( G = (V, E) \):

- **Nodes** \( V \): grid cells, relabeled as integers \( 0, 1, \ldots, N-1 \)
- **Edges** \( E \): connections between adjacent cells (up/down/left/right), each with weight 1
- **Node attributes**: `coord = (row, col)` for visualization and feature construction
- **Graph attributes**: `start`, `treasure`, `rows`, `cols`

Walls are created by randomly removing edges with probability \( p_{\text{remove}} \), while ensuring connectivity between start and treasure.

#### Dijkstra's Algorithm (Ground Truth)

Dijkstra's algorithm finds the shortest path in a weighted graph using a **min-heap priority queue**:

```
dist[start] = 0
while heap is not empty:
    pop node u with smallest dist
    for each neighbor v of u:
        if dist[u] + weight(u,v) < dist[v]:
            dist[v] = dist[u] + weight(u,v)
            parent[v] = u
```

Implemented in `utility_functions.py` → `dijkstra(G, s, t)`.

#### GraphSAGE — Learning a Local Policy

**GraphSAGE** (Graph Sample and Aggregate) learns node representations by sampling and aggregating features from a node's neighborhood:

\[
h_v^{(k)} = \sigma\!\left(W^{(k)} \cdot \text{CONCAT}\!\left(h_v^{(k-1)},\; \text{AGG}\!\left(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\}\right)\right)\right)
\]

**How it was applied:**

1. **Dataset construction**: For every consecutive pair `(current → next)` along each Dijkstra path across three mazes, extract the radius-2 **ego-graph** around `current`.
2. **Node features**: Normalized grid coordinates \((r/\text{rows},\; c/\text{cols})\).
3. **Label**: Index of the `next` node within the ego-graph's node list.
4. **Model** (`PolicyNet`):
   - 2× `SAGEConv` layers (2 → 32 → 32 channels)
   - Linear head → `log_softmax` over nodes
   - Trained with `nll_loss` (negative log-likelihood)
5. **Inference** (`gnn_path`): Greedy rollout — at each step, pick the highest-probability unvisited neighbor; fall back to Dijkstra's second move if stuck in a loop.

#### Training Configuration

| Hyperparameter | Value |
|:---------------|:------|
| Optimizer | Adam, lr = 0.01 |
| Scheduler | StepLR, step_size = 20, gamma = 0.8 |
| Epochs | 200 |
| Batch size | 1 (one ego-graph per batch) |
| Hidden channels | 32 |

### Tasks Completed

| Task | Description | Key Output |
|:-----|:------------|:-----------|
| **Task 1** | Load & visualize 3 mazes; compute optimal path for Maze 1 | Side-by-side maze plots; optimal path node list |
| **Task 2** | Build supervised dataset; train GraphSAGE policy | Loss curve showing decrease; correct argmax on sample |
| **Task 3** | Greedy rollout on all 3 mazes; compare to Dijkstra | Overlaid path visualizations (red = optimal, blue = GNN) |

### Key Functions to Explore

```python
# utility_functions.py
get_mazes()          # Returns 3 fixed mazes (5×5, 8×8, 10×10)
visualize_mazes()    # Plots all mazes side-by-side
dijkstra(G, s, t)    # Shortest-path via min-heap

# Notebook
PolicyNet            # 2-layer GraphSAGE policy network
gnn_path(G)          # Greedy GNN-based maze solver
plot_paths(G, ...)   # Overlays optimal vs. GNN paths
```

---

## Part 2 — Graph Laplacian & Spectral Regularization

**Notebook:** `Part 2/GNN_Laplacian.ipynb`

### What This Part Does

Bridges **classical spectral graph theory** with modern GNNs. First, implements spectral filtering from scratch on toy graphs. Then, trains a **Laplacian-regularized GCN** on the MUTAG molecular graph classification dataset to study how smoothness constraints affect learning.

### Theory Applied

#### The Graph Laplacian

Given an adjacency matrix \( A \) and degree matrix \( D = \text{diag}(A\mathbf{1}) \), the **normalized Laplacian** is:

\[
\hat{L} = I - D^{-1/2} A D^{-1/2}
\]

The Laplacian measures how much a signal **varies across edges**. Its eigenvectors form a graph Fourier basis, analogous to sinusoids in classical signal processing.

#### Spectral Filtering

A graph signal \( x \in \mathbb{R}^N \) is filtered in the spectral domain:

\[
y = U \cdot \text{diag}(\theta) \cdot U^\top x
\]

where \( U \) and \( \Lambda \) come from the eigendecomposition \( \hat{L} = U \Lambda U^\top \), and \( \theta \) is a learnable filter.

**Implemented functions:**

| Function | Formula / Behavior |
|:---------|:-------------------|
| `compute_laplacian(A)` | Returns \( \hat{L} = I - D^{-1/2} A D^{-1/2} \) |
| `eigendecompose(L, k)` | Returns eigenvectors \( U \) and eigenvalues \( \Lambda \) |
| `spectral_filter(x, U, Λ, θ)` | Applies \( y = U \cdot \text{diag}(\theta) \cdot U^\top x \) |

Validated on three toy graphs (4-node path, 5-node cycle, star graph) with identity filter \( \theta = [1,1,\ldots,1] \), confirming the filter preserves the input signal.

#### Laplacian Smoothing Regularization

The regularization term penalizes large differences between connected node embeddings:

\[
\mathcal{R}(H) = \text{Tr}(H^\top L H) = \sum_{(i,j) \in E} \| h_i - h_j \|^2
\]

This encourages **smooth** representations — neighboring nodes should have similar embeddings — which helps denoise signals and improve generalization.

**Total training loss:**

\[
\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda \cdot \mathcal{R}(H)
\]

#### GCN Architecture (`RegGCN`)

```
Input features → GCNConv(→32) → ReLU → [store embeddings H]
              → GCNConv(32→num_classes) → global_mean_pool → logits
```

**Training on MUTAG dataset:**
- 188 molecular graphs, 2 classes (mutagenic vs. non-mutagenic)
- 80/20 train/test split (150 / 38 graphs)
- Laplacian penalty computed per-edge: mean of \(\|h_i - h_j\|^2\) across all edges

| Hyperparameter | Value |
|:---------------|:------|
| Hidden channels | 32 |
| Regularization λ | 0.01 |
| Optimizer | Adam, lr = 0.001 |
| Epochs | 100 |
| Batch size | 16 |

### Tasks Completed

| Task | Description | Key Output |
|:-----|:------------|:-----------|
| **Task 1** | Spectral filtering on 3 toy graphs | Filtered signals match ground truth |
| **Task 2** | Train regularized GCN on MUTAG | Loss, accuracy, and penalty curves |
| **Discussion** | Trade-offs of smoothness regularization | Written answers on over-smoothing, λ tuning, annealing |

### Discussion Insights

1. **Over-smoothing trade-off**: Too much regularization makes all node embeddings similar, blurring class boundaries.
2. **Hyperparameter tuning**: Lower λ, reduce learning rate, or increase network capacity to balance smoothness and expressiveness.
3. **Regularizer annealing**: Starting with λ = 0 lets the model learn task-relevant features first; gradually increasing λ refines smoothness later.

---

## Part 3 — Spatio-Temporal Traffic Prediction

**Notebook:** `Part 3/GNN_Traffic_Prediction.ipynb`

### What This Part Does

Builds a **Spatio-Temporal Graph Convolutional Network (ST-GCN)** to predict short-term traffic at 100 sensor nodes arranged on a 10×10 grid. The model takes a 24-step history window and predicts the next time step across all nodes simultaneously.

### Theory Applied

#### Problem Formulation

- **Graph**: 10×10 grid → 100 nodes, edges between adjacent cells
- **Signal**: Simulated traffic time series (sinusoidal + Gaussian noise), z-score normalized
- **Input** \( X \): Sliding windows of shape `[batch, 24 timesteps, 100 nodes]`
- **Target** \( Y \): Next timestep, shape `[batch, 100 nodes]`
- **Adjacency**: Normalized adjacency matrix with self-loops:

\[
\hat{A} = D^{-1/2} (A + I) D^{-1/2}
\]

#### ST-GCN Architecture

The model combines **temporal convolution** (across time steps) with **graph convolution** (across spatial neighbors):

```
Input [B, 24, 100]
    │
    ▼
Conv1d(24→32, kernel=3)  ← Temporal feature extraction
    │
    ▼
BatchNorm1d → ReLU
    │
    ▼
Temporal mean pooling    ← [B, 100]
    │
    ▼
GCN layer: H @ Âᵀ       ← Spatial message passing
    │
    ▼
ReLU → Linear(100→100) → Dropout(0.2)
    │
    ▼
GCN layer: H @ Âᵀ
    │
    ▼
Linear(100→100)          ← Output [B, 100]
```

**Key design choices:**
- `Conv1d` captures temporal patterns in the 24-step window
- Matrix multiplication with \( \hat{A}^\top \) performs one-hop spatial aggregation (each node receives weighted signals from neighbors)
- Two GCN layers allow information to propagate two hops across the grid

#### Training Configuration

| Hyperparameter | Value |
|:---------------|:------|
| Optimizer | Adam, lr = 0.001 |
| Scheduler | CyclicLR (base_lr=1e-3, max_lr=3e-3, step_size_up=60) |
| Loss | MSELoss |
| Epochs | 201 |
| Train / Test split | 400 / 76 samples |
| Dropout | 0.2 |

### Tasks Completed

| Deliverable | Description |
|:------------|:------------|
| ST-GCN model | `STGCN` class with temporal Conv1D + 2 GCN layers |
| Training loop | MSE printed every 30 epochs |
| Test evaluation | Final test MSE reported |
| Node 50 visualization | True vs. predicted traffic, rescaled to original units |
| Analysis | Commentary on prediction lag |

### Key Observation

The model captures the **general oscillatory structure** of traffic but exhibits a **temporal lag** — predicted peaks and valleys appear slightly delayed. This is expected because the architecture uses simple temporal averaging and graph convolution without recurrent (LSTM/GRU) or attention mechanisms, limiting its ability to anticipate rapid changes.

---

## Core Theory Reference

### What Is a Graph Neural Network?

A GNN is a neural network that operates on graph-structured data. The fundamental operation is **message passing**:

```
For each node v:
    1. COLLECT messages from neighbors u ∈ N(v)
    2. AGGREGATE collected messages (sum, mean, max, attention)
    3. UPDATE node representation: h_v ← σ(W · AGG({h_u}))
```

After \( K \) layers, each node's representation encodes information from its \( K \)-hop neighborhood.

### GNN Variants Used in This Project

| Architecture | Used In | Core Idea |
|:-------------|:--------|:----------|
| **GraphSAGE** | Part 1 | Sample & aggregate neighbor features; inductive (works on unseen graphs) |
| **GCN** | Part 2 | Spectral convolution via normalized Laplacian; semi-supervised |
| **ST-GCN** | Part 3 | Conv1D (temporal) + adjacency multiplication (spatial) |

### The Graph Laplacian — Why It Matters

The Laplacian \( L \) is the graph analog of the second derivative. Key properties:

- **Smooth signals** have small \( x^\top L x \) (low "graph frequency")
- **Eigenvectors of L** form a Fourier basis for the graph
- **GCN convolution** can be understood as low-pass filtering on this basis
- **Regularization** \( \text{Tr}(H^\top L H) \) penalizes high-frequency noise in embeddings

### Spatio-Temporal Modeling

Real-world graph data often has a **time dimension** (traffic, weather, financial networks). ST-GCNs handle this by:

1. **Temporal module**: Extract patterns from historical windows (Conv1D, RNN, or Transformer)
2. **Spatial module**: Propagate information across the graph structure (GCN, GraphSAGE)
3. **Fusion**: Combine temporal and spatial features to predict future values

---

## Key Results & Observations

### Part 1 — Path Finding

- Training NLL loss **decreased significantly** over 200 epochs with StepLR scheduling
- The policy network correctly predicts the optimal next move on sample ego-graphs (argmax matches Dijkstra's choice)
- GNN greedy rollout produces paths **close to optimal** on all three mazes, with occasional deviations on the hardest 10×10 maze where fallback to Dijkstra prevents infinite loops

### Part 2 — Laplacian Regularization

- Spectral filter implementation **passed all three sanity checks** on toy graphs
- On MUTAG: accuracy was flat for ~40 epochs (possible local minimum or strong early regularization), then improved
- Total loss decreased steadily; Laplacian penalty slightly increased as the model prioritized classification accuracy over smoothness

### Part 3 — Traffic Prediction

- Model learned the **general traffic pattern** on the 10×10 sensor grid
- Test MSE demonstrates reasonable forecasting capability
- Node 50 visualization shows **structural match with temporal lag** — the model reacts to changes rather than anticipating them

---

## Dependencies

| Package | Version | Used In |
|:--------|:--------|:--------|
| Python | ≥ 3.8 | All |
| NumPy | — | All |
| NetworkX | — | Parts 1, 2, 3 |
| Matplotlib | — | All |
| PyTorch | ≥ 1.10 | All |
| PyTorch Geometric | ≥ 2.0 | Parts 1, 2 |
| SciPy | — | Part 2 |

---

## License & Acknowledgments

This project was developed as a hands-on exploration of Graph Neural Networks, covering foundational algorithms (Dijkstra), modern GNN architectures (GraphSAGE, GCN), spectral graph theory (Laplacian regularization), and spatio-temporal modeling (ST-GCN).

**References & Further Reading:**

- [GraphSAGE — Hamilton et al., 2017](https://arxiv.org/abs/1706.02216)
- [GCN — Kipf & Welling, 2017](https://arxiv.org/abs/1609.02907)
- [ST-GCN — Yu et al., 2018](https://arxiv.org/abs/1709.04875)
- [PyTorch Geometric Documentation](https://pytorch-geometric.readthedocs.io/)
- [A Gentle Introduction to Graph Spectral Filtering](https://medium.com/@n.rajadhyaksha/a-gentle-introduction-to-graph-spectral-filtering-df03ddc9d3f7)

---

<p align="center">
  <i>Built with curiosity about how neural networks can learn on graphs.</i>
</p>
