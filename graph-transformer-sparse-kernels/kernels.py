"""Exact FP64 Graph Transformer SpMM & Fused SDDMM-Softmax-SpMM Kernels.

Implements:
1. Reference baselines:
   - csr_spmm_ref: exact FP64 CSR SpMM (Y = A @ X)
   - csr_sddmm_softmax_spmm_ref: exact unfused FP64 SDDMM -> edge-wise Softmax -> SpMM
2. Novel Algorithm 1 (`HubSplitBSRGraphTC`):
   - Hub-Aware Community/RCM reordering (P A P^T)
   - Adaptive density-gated 16x8 BSR packing (Tensor Core path) + balanced CSR-Split residual
   - Hub-split row-tile chunking (max work per warp <= split_chunk_size)
   - Exact FP64 parity (< 1e-12) with csr_spmm_ref
3. Novel Algorithm 2 (`FusedGraphTCAttn`):
   - Tile-fused 16x8 BSR SDDMM + Flash-style online row-max Softmax + SpMM
   - Exact LogSumExp merge across hub-split residual chunks
   - Eliminates O(E) intermediate attention-logit HBM materialization
   - Exact FP64 parity (< 1e-12) with csr_sddmm_softmax_spmm_ref
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import scipy.sparse as sp

from reordering import (
    BSRBlockStats,
    analyze_bsr_blocks,
    apply_permutation,
    reorder_hub_aware_rcm,
)


def csr_spmm_ref(csr: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    """Exact FP64 reference CSR SpMM: Y = A @ X."""
    return np.asarray(csr @ x, dtype=np.float64)


def csr_sddmm_softmax_spmm_ref(
    csr: sp.csr_matrix,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Exact unfused FP64 SDDMM -> edge-wise Softmax -> SpMM reference.

    For each row i with neighbors N(i):
        s_ij = <Q_i, K_j> / sqrt(d)
        alpha_ij = exp(s_ij - max_{l in N(i)} s_il) / sum_{l in N(i)} exp(s_il - max_l s_il)
        Y_i = sum_{j in N(i)} alpha_ij * V_j
    Rows with degree 0 produce zeros.
    """
    n, d = q.shape
    d_v = v.shape[1]
    scale = 1.0 / math.sqrt(d)
    indptr = csr.indptr
    indices = csr.indices
    out = np.zeros((n, d_v), dtype=np.float64)

    for i in range(n):
        start, end = indptr[i], indptr[i + 1]
        if start == end:
            continue
        nbrs = indices[start:end]
        logits = (k[nbrs] @ q[i]) * scale
        m = np.max(logits)
        w = np.exp(logits - m)
        w /= np.sum(w)
        out[i] = w @ v[nbrs]
    return out


@dataclass
class CSRSplitTile:
    """Balanced work tile for HubSplit CSR residual execution."""

    row_id: int
    edge_start: int
    edge_end: int


@dataclass
class HubSplitBSRGraphTC:
    """Algorithm 1: Hub-Aware RCM + Density-Gated 16x8 BSR + Hub-Split CSR Residual.

    Partition invariant:
        P A P^T = A_bsr + A_csr_res  (disjoint edge sets, bit-exact partition)
    So for any feature matrix X:
        P^T (A_bsr (P X) + A_csr_res (P X)) == A X  (exact to FP64 rounding < 1e-12).
    """

    num_nodes: int
    block_r: int
    block_c: int
    density_gate_min_nnz: int
    hub_threshold: int
    split_chunk_size: int
    perm: np.ndarray          # new_idx -> old_idx
    inv_perm: np.ndarray      # old_idx -> new_idx
    a_perm: sp.csr_matrix     # P A P^T
    # Packed 16x8 BSR storage
    num_block_rows: int
    bsr_row_ptr: np.ndarray   # (num_block_rows + 1,)
    bsr_col_idx: np.ndarray   # (num_bsr_blocks,)
    bsr_values: np.ndarray    # (num_bsr_blocks, block_r, block_c) FP64
    bsr_mask: np.ndarray      # (num_bsr_blocks, block_r, block_c) bool (active edges for SDDMM)
    # Balanced CSR-Split residual storage
    csr_res: sp.csr_matrix
    split_tiles: list[CSRSplitTile]
    stats: BSRBlockStats

    @classmethod
    def build(
        cls,
        csr: sp.csr_matrix,
        block_r: int = 16,
        block_c: int = 8,
        density_gate_min_nnz: int = 16,
        hub_threshold: int = 128,
        split_chunk_size: int = 64,
    ) -> "HubSplitBSRGraphTC":
        n = csr.shape[0]
        perm, _ = reorder_hub_aware_rcm(csr, hub_threshold=hub_threshold)
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(n, dtype=np.int32)

        a_perm = apply_permutation(csr, perm)
        stats = analyze_bsr_blocks(
            a_perm,
            block_r=block_r,
            block_c=block_c,
            density_gate_min_nnz=density_gate_min_nnz,
        )

        # Partition edges into BSR (>= density_gate_min_nnz) and CSR-Split residual (< gate)
        coo = a_perm.tocoo()
        br = (coo.row // block_r).astype(np.int64)
        bc = (coo.col // block_c).astype(np.int64)
        n_bcols = (n + block_c - 1) // block_c
        n_brows = (n + block_r - 1) // block_r
        block_keys = br * n_bcols + bc

        uniq_keys, inv_idx, counts = np.unique(block_keys, return_inverse=True, return_counts=True)
        kept_block_mask = counts >= density_gate_min_nnz
        kept_edge_mask = kept_block_mask[inv_idx]

        # Build packed BSR tensors
        kept_keys = uniq_keys[kept_block_mask]
        num_bsr_blocks = int(kept_keys.size)

        if num_bsr_blocks > 0:
            # Map kept_keys -> dense block id in [0, num_bsr_blocks)
            # kept_keys are already sorted in (br, bc) row-major order because np.unique sorts!
            key_to_bid = np.full(uniq_keys.size, -1, dtype=np.int32)
            key_to_bid[kept_block_mask] = np.arange(num_bsr_blocks, dtype=np.int32)

            edge_bids = key_to_bid[inv_idx[kept_edge_mask]]
            edge_lr = coo.row[kept_edge_mask] % block_r
            edge_lc = coo.col[kept_edge_mask] % block_c
            edge_val = coo.data[kept_edge_mask]

            bsr_values = np.zeros((num_bsr_blocks, block_r, block_c), dtype=np.float64)
            bsr_mask = np.zeros((num_bsr_blocks, block_r, block_c), dtype=bool)
            bsr_values[edge_bids, edge_lr, edge_lc] = edge_val
            bsr_mask[edge_bids, edge_lr, edge_lc] = True

            kept_br = (kept_keys // n_bcols).astype(np.int32)
            bsr_col_idx = (kept_keys % n_bcols).astype(np.int32)
            bsr_row_ptr = np.zeros(n_brows + 1, dtype=np.int32)
            np.add.at(bsr_row_ptr[1:], kept_br, 1)
            np.cumsum(bsr_row_ptr, out=bsr_row_ptr)
        else:
            bsr_values = np.zeros((0, block_r, block_c), dtype=np.float64)
            bsr_mask = np.zeros((0, block_r, block_c), dtype=bool)
            bsr_col_idx = np.zeros(0, dtype=np.int32)
            bsr_row_ptr = np.zeros(n_brows + 1, dtype=np.int32)

        # Build residual CSR matrix from unkept edges
        res_mask = ~kept_edge_mask
        csr_res = sp.csr_matrix(
            (coo.data[res_mask], (coo.row[res_mask], coo.col[res_mask])),
            shape=(n, n),
            dtype=np.float64,
        )
        csr_res.sort_indices()

        # Build Hub-Split balanced work tiles over csr_res (each tile <= split_chunk_size edges)
        split_tiles: list[CSRSplitTile] = []
        indptr = csr_res.indptr
        for r in range(n):
            s, e = int(indptr[r]), int(indptr[r + 1])
            if s == e:
                continue
            pos = s
            while pos < e:
                nxt = min(pos + split_chunk_size, e)
                split_tiles.append(CSRSplitTile(row_id=r, edge_start=pos, edge_end=nxt))
                pos = nxt

        return cls(
            num_nodes=n,
            block_r=block_r,
            block_c=block_c,
            density_gate_min_nnz=density_gate_min_nnz,
            hub_threshold=hub_threshold,
            split_chunk_size=split_chunk_size,
            perm=perm,
            inv_perm=inv_perm,
            a_perm=a_perm,
            num_block_rows=n_brows,
            bsr_row_ptr=bsr_row_ptr,
            bsr_col_idx=bsr_col_idx,
            bsr_values=bsr_values,
            bsr_mask=bsr_mask,
            csr_res=csr_res,
            split_tiles=split_tiles,
            stats=stats,
        )

    def spmm(self, x: np.ndarray) -> np.ndarray:
        """Execute exact HubSplit-BSR-GraphTC SpMM: Y = P^T (A_bsr (P X) + A_csr_res (P X))."""
        n, d = x.shape
        x_perm = x[self.perm]
        y_perm = np.zeros((n, d), dtype=np.float64)

        # 1. Packed 16x8 BSR Tensor Core path (padded to block multiples)
        pad_n = self.num_block_rows * self.block_r
        pad_c = ((n + self.block_c - 1) // self.block_c) * self.block_c
        if self.bsr_values.shape[0] > 0:
            if pad_c > n:
                x_pad = np.zeros((pad_c, d), dtype=np.float64)
                x_pad[:n] = x_perm
            else:
                x_pad = x_perm
            x_blocks = x_pad.reshape(-1, self.block_c, d)

            # Vectorized batched matmul over all BSR blocks: (B, 16, 8) @ (B, 8, D) -> (B, 16, D)
            x_gathered = x_blocks[self.bsr_col_idx]
            block_out = np.matmul(self.bsr_values, x_gathered)

            # Accumulate per block-row strip
            y_pad = np.zeros((pad_n, d), dtype=np.float64)
            y_strips = y_pad.reshape(self.num_block_rows, self.block_r, d)
            counts = np.diff(self.bsr_row_ptr)
            block_rows = np.repeat(np.arange(self.num_block_rows, dtype=np.int32), counts)
            np.add.at(y_strips, block_rows, block_out)
            y_perm += y_pad[:n]

        # 2. Balanced Hub-Split CSR residual path (deterministic chunked accumulation)
        if self.csr_res.nnz > 0:
            indices = self.csr_res.indices
            data = self.csr_res.data
            for tile in self.split_tiles:
                nbrs = indices[tile.edge_start : tile.edge_end]
                vals = data[tile.edge_start : tile.edge_end]
                y_perm[tile.row_id] += vals @ x_perm[nbrs]

        # 3. Unpermute back to original node ordering
        return y_perm[self.inv_perm]


def _online_softmax_merge(
    m1: np.ndarray,
    l1: np.ndarray,
    o1: np.ndarray,
    m2: np.ndarray,
    l2: np.ndarray,
    o2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact associative online-softmax (LogSumExp) merge for Flash/GraphTC attention.

    Handles empty tiles (m = -inf, l = 0, o = 0) cleanly without NaNs.
    """
    m_new = np.maximum(m1, m2)
    # Avoid (-inf) - (-inf) = NaN when both tiles are empty
    safe_m = np.where(np.isfinite(m_new), m_new, 0.0)
    alpha1 = np.where(np.isfinite(m1), np.exp(m1 - safe_m), 0.0)
    alpha2 = np.where(np.isfinite(m2), np.exp(m2 - safe_m), 0.0)
    l_new = alpha1 * l1 + alpha2 * l2
    o_new = alpha1[:, None] * o1 + alpha2[:, None] * o2
    return m_new, l_new, o_new


class FusedGraphTCAttn:
    """Algorithm 2: Tile-Fused 16x8 BSR SDDMM + Online Row-Max Softmax + SpMM.

    Eliminates O(E) intermediate edge-logit HBM materialization by fusing SDDMM, online
    Flash-style row-max Softmax, and SpMM across 16x8 BSR row-strips and merging hub-split
    residual chunks with exact LogSumExp accumulation.
    """

    def __init__(self, structure: HubSplitBSRGraphTC) -> None:
        self.s = structure

    def forward(self, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = self.s
        n, d = q.shape
        d_v = v.shape[1]
        scale = 1.0 / math.sqrt(d)

        q_perm = q[s.perm]
        k_perm = k[s.perm]
        v_perm = v[s.perm]

        # Online softmax state in permuted node order: (m, l, O)
        m_state = np.full(n, -np.inf, dtype=np.float64)
        l_state = np.zeros(n, dtype=np.float64)
        o_state = np.zeros((n, d_v), dtype=np.float64)

        # 1. Tile-fused 16x8 BSR pass (one SRAM row-strip of 16 rows at a time)
        if s.bsr_values.shape[0] > 0:
            pad_c = ((n + s.block_c - 1) // s.block_c) * s.block_c
            k_pad = np.zeros((pad_c, d), dtype=np.float64)
            v_pad = np.zeros((pad_c, d_v), dtype=np.float64)
            k_pad[:n] = k_perm
            v_pad[:n] = v_perm
            k_blocks = k_pad.reshape(-1, s.block_c, d)
            v_blocks = v_pad.reshape(-1, s.block_c, d_v)

            for br in range(s.num_block_rows):
                b_start = int(s.bsr_row_ptr[br])
                b_end = int(s.bsr_row_ptr[br + 1])
                if b_start == b_end:
                    continue

                r0 = br * s.block_r
                r1 = min(r0 + s.block_r, n)
                rlen = r1 - r0
                q_strip = q_perm[r0:r1]  # (rlen, d)

                m_strip = m_state[r0:r1]
                l_strip = l_state[r0:r1]
                o_strip = o_state[r0:r1]

                # Stream 16x8 blocks in SRAM without ever writing edge logits to HBM
                for bid in range(b_start, b_end):
                    bc = int(s.bsr_col_idx[bid])
                    mask_tile = s.bsr_mask[bid, :rlen, :]  # (rlen, 8)
                    # SDDMM tile: (rlen, d) @ (d, 8) -> (rlen, 8)
                    logits = (q_strip @ k_blocks[bc].T) * scale
                    logits = np.where(mask_tile, logits, -np.inf)

                    # Local tile row-max, exp sum, and weighted V accumulation
                    m_tile = np.max(logits, axis=1)
                    safe_mt = np.where(np.isfinite(m_tile), m_tile, 0.0)
                    w_tile = np.where(mask_tile, np.exp(logits - safe_mt[:, None]), 0.0)
                    l_tile = np.sum(w_tile, axis=1)
                    o_tile = w_tile @ v_blocks[bc]

                    m_strip, l_strip, o_strip = _online_softmax_merge(
                        m_strip, l_strip, o_strip, m_tile, l_tile, o_tile
                    )

                m_state[r0:r1] = m_strip
                l_state[r0:r1] = l_strip
                o_state[r0:r1] = o_strip

        # 2. Balanced Hub-Split CSR residual tiles merged with exact LogSumExp
        if s.csr_res.nnz > 0:
            indices = s.csr_res.indices
            for tile in s.split_tiles:
                r = tile.row_id
                nbrs = indices[tile.edge_start : tile.edge_end]
                logits = (k_perm[nbrs] @ q_perm[r]) * scale
                m_t = float(np.max(logits))
                w_t = np.exp(logits - m_t)
                l_t = float(np.sum(w_t))
                o_t = w_t @ v_perm[nbrs]

                m_old = m_state[r]
                m_new = max(m_old, m_t)
                a1 = math.exp(m_old - m_new) if math.isfinite(m_old) else 0.0
                a2 = math.exp(m_t - m_new)
                l_state[r] = a1 * l_state[r] + a2 * l_t
                o_state[r] = a1 * o_state[r] + a2 * o_t
                m_state[r] = m_new

        # 3. Single final normalization + unpermute
        out_perm = np.zeros((n, d_v), dtype=np.float64)
        valid = l_state > 0.0
        out_perm[valid] = o_state[valid] / l_state[valid, None]
        return out_perm[s.inv_perm]
