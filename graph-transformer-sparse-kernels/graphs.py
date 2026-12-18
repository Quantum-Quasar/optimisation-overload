"""Deterministic graph generators for Graph Transformer SpMM / SDDMM benchmarks.

Generates realistic CSR graphs with fixed seeds:
1. Power-Law Community Graph (power-law hubs + modular communities, shuffled node IDs)
2. Citation SBM Graph (stochastic block model with dense communities + sparse bridges, shuffled)
3. 3D Molecular / Geometric Radius Graph (clustered 3D spatial coordinates, k-NN/radius edges, shuffled)
4. Adversarial Random Erdos-Renyi Graph (no community/spatial locality -> tests BSR density-gate fallback)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class GraphSpec:
    name: str
    csr: sp.csr_matrix
    num_nodes: int
    num_edges: int
    avg_degree: float
    max_degree: int
    degree_p99: float


def _finalize_csr(
    rows: np.ndarray,
    cols: np.ndarray,
    num_nodes: int,
    rng: np.random.Generator,
    shuffle_nodes: bool = True,
    name: str = "graph",
) -> GraphSpec:
    """Deduplicate edges, assign deterministic positive weights, optionally shuffle node IDs."""
    # Remove self-loops or keep them? Keep self-loops (standard in Graph Transformers/GNNs)
    # Deduplicate (row, col) pairs via CSR sum_duplicates with ones, then assign deterministic weights
    ones = np.ones(rows.shape[0], dtype=np.float64)
    mat = sp.csr_matrix((ones, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float64)
    mat.sum_duplicates()
    mat.sort_indices()

    if shuffle_nodes:
        perm = rng.permutation(num_nodes)
        P = sp.csr_matrix(
            (np.ones(num_nodes, dtype=np.float64), (perm, np.arange(num_nodes))),
            shape=(num_nodes, num_nodes),
        )
        mat = (P @ mat @ P.T).tocsr()
        mat.sort_indices()

    # Deterministic non-trivial FP64 edge weights in [0.1, 1.0]
    nnz = mat.nnz
    mat.data = rng.uniform(0.1, 1.0, size=nnz).astype(np.float64)

    degrees = np.diff(mat.indptr)
    return GraphSpec(
        name=name,
        csr=mat,
        num_nodes=num_nodes,
        num_edges=int(nnz),
        avg_degree=float(nnz / num_nodes),
        max_degree=int(degrees.max()) if num_nodes > 0 else 0,
        degree_p99=float(np.percentile(degrees, 99)) if num_nodes > 0 else 0.0,
    )


def make_powerlaw_community_graph(
    num_nodes: int = 4096,
    num_communities: int = 128,
    num_hubs: int = 12,
    hub_degree: int = 1024,
    intra_edges_per_node: int = 16,
    inter_edges_per_node: int = 2,
    seed: int = 42,
) -> GraphSpec:
    """Power-law + modular community graph (mimics ogbn-products / social-citation hybrids).

    Features:
    - `num_hubs` heavy-tail hub vertices with degree ~`hub_degree` (creating severe warp imbalance)
    - `num_communities` dense local communities (size ~32) where intra-community edges pack tightly
      into 16x8 BSR blocks once reordered
    - Random node-ID permutation at creation (representing raw un-reordered input graphs)
    """
    rng = np.random.default_rng(seed)
    comm_size = num_nodes // num_communities
    rows_list = []
    cols_list = []

    # 1. Self-loops
    arange_n = np.arange(num_nodes, dtype=np.int32)
    rows_list.append(arange_n)
    cols_list.append(arange_n)

    # 2. Dense intra-community edges
    for c in range(num_communities):
        start = c * comm_size
        end = num_nodes if c == num_communities - 1 else (c + 1) * comm_size
        sz = end - start
        k = min(intra_edges_per_node, sz - 1)
        src = np.repeat(np.arange(start, end, dtype=np.int32), k)
        # Pick random neighbors inside the same community
        offsets = rng.integers(1, sz, size=src.shape[0], dtype=np.int32)
        dst = start + ((src - start + offsets) % sz)
        rows_list.append(src)
        cols_list.append(dst)

    # 3. Sparse inter-community bridges
    if inter_edges_per_node > 0:
        src = np.repeat(arange_n, inter_edges_per_node)
        dst = rng.integers(0, num_nodes, size=src.shape[0], dtype=np.int32)
        rows_list.append(src)
        cols_list.append(dst)

    # 4. Heavy-tail power-law hubs (symmetric edges so both in/out degree are large)
    hub_ids = np.linspace(0, num_nodes - 1, num_hubs, dtype=np.int32)
    for idx, h in enumerate(hub_ids):
        # Power-law decay across hubs: top hub gets hub_degree, others decay smoothly
        deg_h = max(128, int(hub_degree / (1.0 + 0.35 * idx)))
        deg_h = min(deg_h, num_nodes - 1)
        targets = rng.choice(num_nodes, size=deg_h, replace=False).astype(np.int32)
        h_arr = np.full(deg_h, h, dtype=np.int32)
        rows_list.append(h_arr)
        cols_list.append(targets)
        rows_list.append(targets)
        cols_list.append(h_arr)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    return _finalize_csr(rows, cols, num_nodes, rng, shuffle_nodes=True, name="powerlaw_community")


def make_citation_sbm_graph(
    num_nodes: int = 4096,
    num_communities: int = 160,
    intra_edges_per_node: int = 18,
    inter_edges_per_node: int = 2,
    seed: int = 101,
) -> GraphSpec:
    """Modular citation network (Stochastic Block Model with moderate degree skew, shuffled)."""
    rng = np.random.default_rng(seed)
    comm_size = num_nodes // num_communities
    rows_list = [np.arange(num_nodes, dtype=np.int32)]
    cols_list = [np.arange(num_nodes, dtype=np.int32)]

    for c in range(num_communities):
        start = c * comm_size
        end = num_nodes if c == num_communities - 1 else (c + 1) * comm_size
        sz = end - start
        k = min(intra_edges_per_node, sz - 1)
        src = np.repeat(np.arange(start, end, dtype=np.int32), k)
        offsets = rng.integers(1, sz, size=src.shape[0], dtype=np.int32)
        dst = start + ((src - start + offsets) % sz)
        rows_list.append(src)
        cols_list.append(dst)
        # Symmetrize
        rows_list.append(dst)
        cols_list.append(src)

    # Sparse cross-community citations
    src = np.repeat(np.arange(num_nodes, dtype=np.int32), inter_edges_per_node)
    dst = rng.integers(0, num_nodes, size=src.shape[0], dtype=np.int32)
    rows_list.append(src)
    cols_list.append(dst)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    return _finalize_csr(rows, cols, num_nodes, rng, shuffle_nodes=True, name="citation_sbm")


def make_molecular_3d_graph(
    num_nodes: int = 4096,
    atoms_per_molecule: int = 32,
    k_neighbors: int = 16,
    seed: int = 202,
) -> GraphSpec:
    """3D Molecular / Protein-Pocket Geometric Graph (batched molecular graphs with 3D k-NN edges).

    Each molecule/pocket has `atoms_per_molecule` atoms in 3D space; edges connect each atom to
    its `k_neighbors` nearest spatial neighbors (representing 3D cutoff/radius interactions).
    Node IDs are globally shuffled to simulate unsorted input tensors.
    """
    rng = np.random.default_rng(seed)
    num_mols = num_nodes // atoms_per_molecule
    rows_list = [np.arange(num_nodes, dtype=np.int32)]
    cols_list = [np.arange(num_nodes, dtype=np.int32)]

    for m in range(num_mols):
        start = m * atoms_per_molecule
        end = num_nodes if m == num_mols - 1 else (m + 1) * atoms_per_molecule
        sz = end - start
        # Generate 3D chain-like folded coordinates (protein/molecule backbone + noise)
        t = np.linspace(0.0, 4.0 * np.pi, sz)
        coords = np.stack(
            [
                np.cos(t) * 2.0 + rng.normal(0, 0.35, sz),
                np.sin(t) * 2.0 + rng.normal(0, 0.35, sz),
                0.5 * t + rng.normal(0, 0.35, sz),
            ],
            axis=1,
        )
        diff = coords[:, None, :] - coords[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        k = min(k_neighbors, sz - 1)
        nbrs = np.argpartition(dist2, kth=k, axis=1)[:, : k + 1]
        src = np.repeat(np.arange(start, end, dtype=np.int32), k + 1)
        dst = (start + nbrs.reshape(-1)).astype(np.int32)
        rows_list.append(src)
        cols_list.append(dst)
        rows_list.append(dst)
        cols_list.append(src)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    return _finalize_csr(rows, cols, num_nodes, rng, shuffle_nodes=True, name="molecular_3d")


def make_random_er_graph(
    num_nodes: int = 2048,
    avg_degree: int = 16,
    seed: int = 303,
) -> GraphSpec:
    """Adversarial Erdos-Renyi random graph with zero community/spatial structure.

    Used to probe the breaks_at boundary of BSR packing: no permutation can create dense 16x8
    blocks, so naive BSR explodes while density-gated Hybrid-BSR-CSR gracefully falls back to CSR.
    """
    rng = np.random.default_rng(seed)
    num_edges = num_nodes * avg_degree
    rows = rng.integers(0, num_nodes, size=num_edges, dtype=np.int32)
    cols = rng.integers(0, num_nodes, size=num_edges, dtype=np.int32)
    return _finalize_csr(rows, cols, num_nodes, rng, shuffle_nodes=False, name="random_er")
