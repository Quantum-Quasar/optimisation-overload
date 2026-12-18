"""Locality-preserving graph reordering (Hub-Aware Community-First + RCM) and 16x8 BSR analysis.

Key insight:
- On power-law and citation graphs, running standard RCM directly on the full graph fails for two
  reasons: (1) degree-10^4 hubs collapse graph diameter to ~2, and (2) sparse random inter-community
  bridges pull unrelated communities into the same BFS frontier.
- Hub-Aware Community-First + Intra-Community RCM (used in HubSplit-BSR-GraphTC):
  1. Temporarily mask out high-degree hub vertices (degree > hub_threshold).
  2. Run deterministic synchronous Label Propagation (LPA) on the symmetrized body graph to recover
     dense communities despite random inter-community bridges.
  3. Within each detected community, run Reverse Cuthill-McKee (RCM) to minimize local bandwidth so
     intra-community edges pack densely into 16x8 BSR Tensor Core tiles.
  4. Place hub vertices in a contiguous tail partition for load-balanced HubSplit execution.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee


@dataclass(frozen=True)
class BSRBlockStats:
    block_r: int
    block_c: int
    num_nodes: int
    nnz_total: int
    num_nonempty_blocks: int
    mean_block_density: float
    padded_entries: int
    zero_fill_inflation: float
    # Density-gated hybrid stats
    density_gate_min_nnz: int
    bsr_blocks_kept: int
    bsr_nnz: int
    bsr_padded_entries: int
    bsr_kept_density: float
    csr_residual_nnz: int
    bsr_edge_coverage: float
    hybrid_storage_entries: int
    bandwidth_p95: float


def compute_bandwidth_p95(csr: sp.csr_matrix) -> float:
    """95th percentile of |row - col| across all nonzeros (robust locality metric)."""
    if csr.nnz == 0:
        return 0.0
    coo = csr.tocoo()
    diffs = np.abs(coo.row.astype(np.int64) - coo.col.astype(np.int64))
    return float(np.percentile(diffs, 95))


def reorder_rcm_raw(csr: sp.csr_matrix) -> np.ndarray:
    """Standard Reverse Cuthill-McKee on the full graph (vulnerable to hub short-circuiting)."""
    sym = (csr + csr.T).tocsr()
    perm = reverse_cuthill_mckee(sym, symmetric_mode=True)
    return perm.astype(np.int32)


def _deterministic_lpa(sym_csr: sp.csr_matrix, max_iters: int = 8) -> np.ndarray:
    """Deterministic Gauss-Seidel Label Propagation for community detection on unweighted body graph."""
    n = sym_csr.shape[0]
    labels = np.arange(n, dtype=np.int32)
    indptr = sym_csr.indptr
    indices = sym_csr.indices

    for _ in range(max_iters):
        changed = 0
        for u in range(n):
            s, e = int(indptr[u]), int(indptr[u + 1])
            if s == e:
                continue
            nbr_labels = labels[indices[s:e]]
            # Find smallest label with maximum frequency (deterministic tie-break)
            uniq, counts = np.unique(nbr_labels, return_counts=True)
            best_idx = int(np.argmax(counts))
            best_label = int(uniq[best_idx])
            if best_label != labels[u]:
                labels[u] = best_label
                changed += 1
        if changed == 0:
            break
    return labels


def reorder_hub_aware_rcm(
    csr: sp.csr_matrix,
    hub_threshold: int = 128,
    use_community_first: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Hub-Aware Community-First + Intra-Community RCM reordering for HubSplit-BSR-GraphTC.

    Returns:
        perm: array of old vertex IDs in new order (so A_new = A[perm][:, perm]).
        hub_mask_old: boolean mask of hub vertices in original indexing.
    """
    n = csr.shape[0]
    degrees = np.diff(csr.indptr)
    hub_mask = degrees > hub_threshold
    body_ids = np.flatnonzero(~hub_mask)
    hub_ids = np.flatnonzero(hub_mask)

    if body_ids.size == 0:
        order = np.argsort(-degrees, kind="stable").astype(np.int32)
        return order, hub_mask

    body_sub = csr[body_ids][:, body_ids].tocsr()
    body_sym = (body_sub + body_sub.T).tocsr()
    body_sym.data[:] = 1.0

    if use_community_first and body_ids.size > 64:
        labels = _deterministic_lpa(body_sym, max_iters=8)
        uniq_labels, counts = np.unique(labels, return_counts=True)
        # Sort communities by descending size (stable) so dense blocks stay aligned
        comm_order = np.argsort(-counts, kind="stable")
        ordered_parts = []
        for idx in comm_order:
            lbl = uniq_labels[idx]
            members = np.flatnonzero(labels == lbl)
            if members.size > 2:
                sub = body_sym[members][:, members].tocsr()
                local_rcm = reverse_cuthill_mckee(sub, symmetric_mode=True)
                ordered_parts.append(body_ids[members[local_rcm]].astype(np.int32))
            else:
                ordered_parts.append(body_ids[members].astype(np.int32))
        ordered_body = np.concatenate(ordered_parts)
    else:
        body_local_perm = reverse_cuthill_mckee(body_sym, symmetric_mode=True)
        ordered_body = body_ids[body_local_perm].astype(np.int32)

    if hub_ids.size > 0:
        hub_order = hub_ids[np.argsort(-degrees[hub_ids], kind="stable")].astype(np.int32)
        perm = np.concatenate([ordered_body, hub_order])
    else:
        perm = ordered_body

    return perm, hub_mask


def apply_permutation(csr: sp.csr_matrix, perm: np.ndarray) -> sp.csr_matrix:
    """Return P A P^T where (P A P^T)[i, j] = A[perm[i], perm[j]]."""
    out = csr[perm][:, perm].tocsr()
    out.sort_indices()
    return out


def analyze_bsr_blocks(
    csr: sp.csr_matrix,
    block_r: int = 16,
    block_c: int = 8,
    density_gate_min_nnz: int = 16,
) -> BSRBlockStats:
    """Analyze 16x8 BSR block occupancy, zero-fill inflation, and density-gated hybrid split."""
    n = csr.shape[0]
    nnz_total = int(csr.nnz)
    block_elems = block_r * block_c

    if nnz_total == 0:
        return BSRBlockStats(
            block_r=block_r,
            block_c=block_c,
            num_nodes=n,
            nnz_total=0,
            num_nonempty_blocks=0,
            mean_block_density=0.0,
            padded_entries=0,
            zero_fill_inflation=1.0,
            density_gate_min_nnz=density_gate_min_nnz,
            bsr_blocks_kept=0,
            bsr_nnz=0,
            bsr_padded_entries=0,
            bsr_kept_density=0.0,
            csr_residual_nnz=0,
            bsr_edge_coverage=0.0,
            hybrid_storage_entries=0,
            bandwidth_p95=0.0,
        )

    coo = csr.tocoo()
    br = (coo.row // block_r).astype(np.int64)
    bc = (coo.col // block_c).astype(np.int64)
    n_bcols = (n + block_c - 1) // block_c
    block_keys = br * n_bcols + bc

    _, counts = np.unique(block_keys, return_counts=True)
    num_nonempty = int(counts.size)
    padded_entries = num_nonempty * block_elems
    mean_density = float(nnz_total / padded_entries)
    zero_fill_inflation = float(padded_entries / nnz_total)

    kept_mask = counts >= density_gate_min_nnz
    bsr_blocks_kept = int(np.sum(kept_mask))
    bsr_nnz = int(np.sum(counts[kept_mask]))
    bsr_padded_entries = bsr_blocks_kept * block_elems
    bsr_kept_density = float(bsr_nnz / bsr_padded_entries) if bsr_padded_entries > 0 else 0.0
    csr_residual_nnz = nnz_total - bsr_nnz
    bsr_edge_coverage = float(bsr_nnz / nnz_total)
    hybrid_storage_entries = bsr_padded_entries + csr_residual_nnz

    return BSRBlockStats(
        block_r=block_r,
        block_c=block_c,
        num_nodes=n,
        nnz_total=nnz_total,
        num_nonempty_blocks=num_nonempty,
        mean_block_density=mean_density,
        padded_entries=padded_entries,
        zero_fill_inflation=zero_fill_inflation,
        density_gate_min_nnz=density_gate_min_nnz,
        bsr_blocks_kept=bsr_blocks_kept,
        bsr_nnz=bsr_nnz,
        bsr_padded_entries=bsr_padded_entries,
        bsr_kept_density=bsr_kept_density,
        csr_residual_nnz=csr_residual_nnz,
        bsr_edge_coverage=bsr_edge_coverage,
        hybrid_storage_entries=hybrid_storage_entries,
        bandwidth_p95=compute_bandwidth_p95(csr),
    )
