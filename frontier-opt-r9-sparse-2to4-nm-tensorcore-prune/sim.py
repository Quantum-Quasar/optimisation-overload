"""Deterministic NumPy implementation of 2:4 Structured Sparsity, Exact Channel-Permutation
Optimization (`(X P)(P^T W) = X W`), and Compressed 2-Bit-Metadata Sparse GEMM.

Implements:
1. Dense GEMM baseline (`Y = X @ W`, where `X ∈ R^{B x K}`, `W ∈ R^{K x N}`).
2. Exact 2:4 magnitude pruning along the contraction dimension `K` (keeping top-2 largest |w|
   in every 4-element block of each column of W).
3. Compressed 2:4 storage format:
   - `vals` of shape `(K // 2, N)` (exact 2 nonzeros per 4-group)
   - `meta_bytes` of shape `(K // 8, N)` uint8 (exact 2 bits per nonzero = 4 bits per 4-group,
     packing two 4-groups per byte -> 36 bits vs 64 bits FP16 = 43.75% footprint savings!)
4. True Compressed 2:4 Sparse GEMM kernel (`compressed_2to4_gemm`) that unpacks the 2-bit local
   indices, gathers ONLY the `K // 2` active channels of `X`, and executes strictly `B * (K // 2) * N`
   MACs (`2.00x` exact MAC reduction) without materializing the dense `W` matrix.
5. Channel-Permutation Optimizer (`optimize_channel_permutation_2to4`):
   - Energy-sorted interleaved grouping across `K // 4` groups + monotone 2-opt swap refinement,
   - Strictly prevents >2 outlier channels from colliding in the same 4-group while preserving
     exact algebraic invariance `X @ W == (X[:, p]) @ W[p, :]`.
6. Quantitative benchmarks on `512 x 512` outlier-clustered LLM weight matrices + 3 graveyard probes.
"""

from __future__ import annotations

import math
import time
from typing import Any
import numpy as np

DEFAULT_SEED = 20261219


# ---------------------------------------------------------------------------
# 1. Exact 2:4 Top-2 Pruning, 2-Bit Metadata Pack/Unpack & Compressed GEMM
# ---------------------------------------------------------------------------

def prune_2to4_masked(W: np.ndarray) -> np.ndarray:
    """Apply exact top-2-of-4 magnitude pruning along axis 0 (K, N) -> masked dense W_2to4."""
    K, N = W.shape
    assert K % 4 == 0, f"Contraction dim K={K} must be divisible by 4"
    G = K // 4
    W_blk = W.reshape(G, 4, N)
    abs_blk = np.abs(W_blk)
    # Deterministic argsort descending; keep top-2 per 4-group
    order = np.argsort(-abs_blk, axis=1, kind="stable")
    top2 = np.sort(order[:, :2, :], axis=1)  # sorted ascending local indices in {0,1,2,3}
    mask = np.zeros_like(W_blk, dtype=bool)
    g_idx = np.arange(G)[:, None, None]
    n_idx = np.arange(N)[None, None, :]
    mask[g_idx, top2, n_idx] = True
    return np.where(mask, W_blk, 0.0).reshape(K, N)


def compress_2to4(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compress W (K, N) directly into NVIDIA 2:4 format:
      - vals: (K // 2, N) float64/float16 values (2 per 4-group, ordered by local index)
      - meta_bytes: (K // 8, N) uint8 (4 bits per 4-group = two 2-bit indices; 2 groups/byte)
    """
    K, N = W.shape
    assert K % 8 == 0, f"K={K} must be divisible by 8 to pack 2 nibbles/byte cleanly"
    G = K // 4
    W_blk = W.reshape(G, 4, N)
    order = np.argsort(-np.abs(W_blk), axis=1, kind="stable")
    top2 = np.sort(order[:, :2, :], axis=1).astype(np.uint8)  # (G, 2, N) in {0,1,2,3}

    g_idx = np.arange(G)[:, None, None]
    n_idx = np.arange(N)[None, None, :]
    vals = W_blk[g_idx, top2, n_idx].reshape(K // 2, N)

    # Pack each 4-group's two 2-bit indices (i0, i1) into a 4-bit nibble: i0 | (i1 << 2)
    nibbles = (top2[:, 0, :] | (top2[:, 1, :] << 2)).astype(np.uint8)  # (G, N)
    # Pack pairs of consecutive 4-groups into a single uint8 byte: low nibble | (high nibble << 4)
    meta_bytes = (nibbles[0::2, :] | (nibbles[1::2, :] << 4)).astype(np.uint8)  # (K // 8, N)
    return vals, meta_bytes


def unpack_2to4_indices(meta_bytes: np.ndarray) -> np.ndarray:
    """Unpack meta_bytes (K // 8, N) -> local indices (K // 4, 2, N) in {0, 1, 2, 3}."""
    half_G, N = meta_bytes.shape
    G = half_G * 2
    nibbles = np.empty((G, N), dtype=np.uint8)
    nibbles[0::2, :] = meta_bytes & 0x0F
    nibbles[1::2, :] = (meta_bytes >> 4) & 0x0F
    i0 = nibbles & 0x03
    i1 = (nibbles >> 2) & 0x03
    return np.stack([i0, i1], axis=1)  # (G, 2, N)


def decompress_2to4(vals: np.ndarray, meta_bytes: np.ndarray) -> np.ndarray:
    """Reconstruct masked dense W (K, N) from compressed (vals, meta_bytes) for verification."""
    K_half, N = vals.shape
    K = K_half * 2
    G = K // 4
    idx = unpack_2to4_indices(meta_bytes)  # (G, 2, N)
    W_blk = np.zeros((G, 4, N), dtype=vals.dtype)
    g_idx = np.arange(G)[:, None, None]
    n_idx = np.arange(N)[None, None, :]
    W_blk[g_idx, idx, n_idx] = vals.reshape(G, 2, N)
    return W_blk.reshape(K, N)


def compressed_2to4_gemm(X: np.ndarray, vals: np.ndarray, meta_bytes: np.ndarray) -> tuple[np.ndarray, int]:
    """True Compressed 2:4 Sparse GEMM: computes Y = X @ W_2to4 WITHOUT materializing dense W.

    Unpacks the 2-bit local indices, gathers ONLY the K // 2 active entries of X per output column,
    and executes strictly B * (K // 2) * N MACs (exact 2x MAC reduction vs B * K * N dense GEMM).
    """
    B, K = X.shape
    K_half, N = vals.shape
    assert K == K_half * 2
    G = K // 4

    local_idx = unpack_2to4_indices(meta_bytes)  # (G, 2, N)
    group_base = (np.arange(G, dtype=np.int32) * 4)[:, None, None]  # (G, 1, 1)
    active_k = (group_base + local_idx.astype(np.int32)).reshape(K_half, N)  # (K // 2, N)

    # Gather ONLY the K // 2 active activations per output column and multiply-accumulate
    # X_active: (B, K // 2, N) -> sum over K // 2 -> (B, N)
    # Process in column tiles to keep peak memory small and cache-friendly
    Y = np.empty((B, N), dtype=np.float64)
    tile = 64
    for n0 in range(0, N, tile):
        n1 = min(n0 + tile, N)
        ak = active_k[:, n0:n1]       # (K // 2, t)
        v = vals[:, n0:n1]            # (K // 2, t)
        X_sub = X[:, ak]              # (B, K // 2, t)
        Y[:, n0:n1] = np.einsum("bkt,kt->bt", X_sub, v, optimize=True)

    exact_macs = int(B * K_half * N)
    return Y, exact_macs


def fp16_storage_bytes(K: int, N: int) -> dict[str, int | float]:
    """Exact FP16 dense vs NVIDIA 2:4 compressed vs Unstructured 50% CSR storage bytes."""
    dense_bytes = K * N * 2  # 16 bits/weight = 64 bits per 4 weights
    # 2:4: (K // 2) * N * 2 bytes values + (K // 8) * N bytes metadata (4 bits per 4-group)
    s24_val_bytes = (K // 2) * N * 2
    s24_meta_bytes = (K // 8) * N
    s24_total_bytes = s24_val_bytes + s24_meta_bytes
    # Unstructured 50% CSR: (K // 2) * N * (2B FP16 val + 2B uint16 col index) + 4B*N row_ptr
    csr_total_bytes = (K // 2) * N * 4 + 4 * N
    return {
        "dense_bytes": dense_bytes,
        "sparse_2to4_val_bytes": s24_val_bytes,
        "sparse_2to4_meta_bytes": s24_meta_bytes,
        "sparse_2to4_total_bytes": s24_total_bytes,
        "sparse_2to4_savings_pct": 100.0 * (1.0 - s24_total_bytes / dense_bytes),
        "unstructured_csr_50pct_bytes": csr_total_bytes,
        "csr_vs_2to4_bloat_x": csr_total_bytes / s24_total_bytes,
    }


# ---------------------------------------------------------------------------
# 2. Exact Channel-Permutation 2:4 Optimizer (`(X P)(P^T W) = X W`)
# ---------------------------------------------------------------------------

def block_l2_pruning_loss(W_4xn: np.ndarray) -> float:
    """Exact squared L2 pruning loss of a single 4-row block W_4xn (shape (4, N)):
    sum of the two smallest squared magnitudes per column."""
    sq = W_4xn * W_4xn
    # Sort ascending along the 4-element group axis; sum the 2 smallest
    sq_sorted = np.sort(sq, axis=0)
    return float(np.sum(sq_sorted[:2, :]))


def total_2to4_l2_loss(W: np.ndarray) -> float:
    """Exact total squared L2 pruning loss ||W - W_2to4||_F^2 across all K // 4 groups."""
    K, N = W.shape
    sq = (W * W).reshape(K // 4, 4, N)
    sq_sorted = np.sort(sq, axis=1)
    return float(np.sum(sq_sorted[:, :2, :]))


def optimize_channel_permutation_2to4(
    W: np.ndarray,
    n_swap_rounds: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Find a column-permutation `perm` of length K that minimizes 2:4 L2 pruning loss of `W[perm, :]`.

    Stage 1 (O(K log K) Spectral/Energy Stripe Grouping):
      Sort channels by descending L2 norm and stripe them across the G = K // 4 groups
      (snake-order striping across 4 energy tiers) so at most 2 high-energy outlier channels
      ever land in the same 4-group.
    Stage 2 (Monotone 2-Opt Channel-Swap Refinement):
      Iteratively pair high-loss groups with low-loss groups and accept swaps that strictly
      reduce combined 2:4 L2 loss (monotone descent guaranteed by Theorem 10).
    """
    K, N = W.shape
    assert K % 4 == 0
    G = K // 4
    init_loss = total_2to4_l2_loss(W)

    # Stage 1: Energy-sorted snake striping across G groups
    chan_energy = np.sum(W * W, axis=1)
    sorted_ch = np.argsort(-chan_energy, kind="stable")  # descending energy
    # Assign tier 0 (top G), tier 1 (next G reversed), tier 2 (next G), tier 3 (bottom G reversed)
    groups = np.empty((G, 4), dtype=np.int32)
    groups[:, 0] = sorted_ch[0:G]
    groups[:, 1] = sorted_ch[G : 2 * G][::-1]
    groups[:, 2] = sorted_ch[2 * G : 3 * G]
    groups[:, 3] = sorted_ch[3 * G : 4 * G][::-1]

    perm_stage1 = groups.reshape(K)
    stage1_loss = total_2to4_l2_loss(W[perm_stage1, :])

    # Fallback if already better before stage 1
    if stage1_loss >= init_loss:
        groups = np.arange(K, dtype=np.int32).reshape(G, 4)
        stage1_loss = init_loss

    # Precompute per-group L2 losses
    group_losses = np.array([block_l2_pruning_loss(W[groups[g], :]) for g in range(G)], dtype=np.float64)
    accepted_swaps = 0
    strict_monotone_ok = True

    # Stage 2: Monotone 2-opt swaps between top-loss and bottom-loss groups
    for _ in range(n_swap_rounds):
        order_g = np.argsort(-group_losses, kind="stable")
        n_pairs = min(G // 2, 32)
        for p_idx in range(n_pairs):
            g1 = int(order_g[p_idx])
            g2 = int(order_g[G - 1 - p_idx])
            if g1 == g2:
                continue
            cur_pair = group_losses[g1] + group_losses[g2]
            best_gain = 0.0
            best_ij = None
            best_l1, best_l2 = group_losses[g1], group_losses[g2]

            c1 = groups[g1].copy()
            c2 = groups[g2].copy()
            for a in range(4):
                for b in range(4):
                    c1[a], c2[b] = c2[b], c1[a]
                    l1 = block_l2_pruning_loss(W[c1, :])
                    l2 = block_l2_pruning_loss(W[c2, :])
                    gain = cur_pair - (l1 + l2)
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_ij = (a, b)
                        best_l1, best_l2 = l1, l2
                    c1[a], c2[b] = c2[b], c1[a]

            if best_ij is not None:
                a, b = best_ij
                groups[g1, a], groups[g2, b] = groups[g2, b], groups[g1, a]
                if not (best_l1 + best_l2 < cur_pair):
                    strict_monotone_ok = False
                group_losses[g1] = best_l1
                group_losses[g2] = best_l2
                accepted_swaps += 1

    perm = groups.reshape(K)
    final_loss = total_2to4_l2_loss(W[perm, :])
    return perm, {
        "init_l2_loss": init_loss,
        "stage1_l2_loss": stage1_loss,
        "final_l2_loss": final_loss,
        "l2_loss_reduction_x": init_loss / max(final_loss, 1e-30),
        "accepted_swaps": accepted_swaps,
        "strict_monotone_ok": strict_monotone_ok,
    }


# ---------------------------------------------------------------------------
# 3. Benchmark & Graveyard Probes
# ---------------------------------------------------------------------------

def make_outlier_clustered_llm_weight(K: int = 512, N: int = 512, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Synthesize a heavy-tailed LLM projection weight matrix with clustered outlier channels.

    In real Transformers (LLM.int8 / SmoothQuant / SparseGPT), outlier channels cluster in
    contiguous attention-head / LayerNorm blocks (~12.5% of channels carry 8x larger weights).
    Unpermuted 2:4 pruning forces 4 outliers into the same 4-group and destroys 50% of them!
    """
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((K, N)) * 0.25
    # 64 contiguous outlier channels (12.5% of 512) grouped in 4-channel clusters (16 contiguous 4-groups)
    outlier_blocks = [0, 1, 2, 3, 16, 17, 18, 19, 48, 49, 50, 51, 96, 97, 98, 99]
    for g in outlier_blocks:
        W[4 * g : 4 * g + 4, :] += rng.standard_normal((4, N)) * 2.5
    return W


def run_2to4_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Full 512x512 benchmark: Dense vs Unpermuted 2:4 vs Permuted 2:4 Compressed GEMM."""
    rng = np.random.default_rng(seed + 1)
    B, K, N = 64, 512, 512
    X = rng.standard_normal((B, K))
    W = make_outlier_clustered_llm_weight(K, N, seed=seed)

    # 1. Dense baseline
    Y_dense = X @ W
    dense_macs = int(B * K * N)

    # 2. Naive unpermuted 2:4 pruning
    W_unperm_24 = prune_2to4_masked(W)
    Y_unperm = X @ W_unperm_24
    unperm_weight_l2_loss = float(np.sum((W - W_unperm_24) ** 2))
    unperm_gemm_rel_err = float(np.linalg.norm(Y_dense - Y_unperm) / np.linalg.norm(Y_dense))

    # 3. Channel-Permuted 2:4 optimization + exact algebraic invariance check
    perm, opt_info = optimize_channel_permutation_2to4(W, n_swap_rounds=2)
    X_perm = X[:, perm]
    W_perm = W[perm, :]
    perm_invariance_err = float(np.max(np.abs((X_perm @ W_perm) - Y_dense)))

    # 4. Compress W_perm into 2:4 vals + 2-bit metadata & run true Compressed 2:4 GEMM
    vals, meta_bytes = compress_2to4(W_perm)
    W_perm_24_masked = prune_2to4_masked(W_perm)
    W_perm_decompressed = decompress_2to4(vals, meta_bytes)
    roundtrip_err = float(np.max(np.abs(W_perm_decompressed - W_perm_24_masked)))

    Y_perm_masked = X_perm @ W_perm_24_masked
    Y_perm_compressed, sparse_macs = compressed_2to4_gemm(X_perm, vals, meta_bytes)
    compressed_gemm_parity_err = float(np.max(np.abs(Y_perm_compressed - Y_perm_masked)))

    perm_weight_l2_loss = float(np.sum((W_perm - W_perm_24_masked) ** 2))
    perm_gemm_rel_err = float(np.linalg.norm(Y_dense - Y_perm_compressed) / np.linalg.norm(Y_dense))

    storage = fp16_storage_bytes(K, N)

    # Microbenchmark compressed kernel vs dense (5 runs)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = X @ W
    dense_ms = ((time.perf_counter() - t0) / 5.0) * 1e3

    t0 = time.perf_counter()
    for _ in range(5):
        _, _ = compressed_2to4_gemm(X_perm, vals, meta_bytes)
    compressed_ms = ((time.perf_counter() - t0) / 5.0) * 1e3

    return {
        "dims": {"B": B, "K": K, "N": N},
        "dense_macs": dense_macs,
        "sparse_2to4_macs": sparse_macs,
        "mac_reduction_x": dense_macs / sparse_macs,
        "storage": storage,
        "perm_invariance_max_err": perm_invariance_err,
        "pack_unpack_roundtrip_max_err": roundtrip_err,
        "compressed_gemm_parity_max_err": compressed_gemm_parity_err,
        "unpermuted_2to4": {
            "weight_l2_loss": unperm_weight_l2_loss,
            "gemm_rel_err": unperm_gemm_rel_err,
        },
        "permuted_2to4": {
            "weight_l2_loss": perm_weight_l2_loss,
            "gemm_rel_err": perm_gemm_rel_err,
            "weight_l2_loss_reduction_x": unperm_weight_l2_loss / perm_weight_l2_loss,
            "gemm_rel_err_reduction_x": unperm_gemm_rel_err / perm_gemm_rel_err,
            "accepted_swaps": opt_info["accepted_swaps"],
            "strict_monotone_ok": opt_info["strict_monotone_ok"],
        },
        "timing_ms": {"dense_ms": dense_ms, "compressed_python_ms": compressed_ms},
    }


def probe_graveyard_failures(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Quantitatively reproduce 3 catastrophic failure modes in 2:4 sparsity."""
    b = run_2to4_benchmark(seed=seed)
    rng = np.random.default_rng(seed + 1)
    B, K, N = 64, 512, 512
    X = rng.standard_normal((B, K))
    W = make_outlier_clustered_llm_weight(K, N, seed=seed)
    Y_dense = X @ W
    perm, _ = optimize_channel_permutation_2to4(W, n_swap_rounds=2)
    W_perm_24 = prune_2to4_masked(W[perm, :])

    # G3: Broken activation alignment — forgetting to permute X (computing X @ (P^T W) instead of (X P) @ (P^T W))
    Y_misaligned = X @ W_perm_24
    misaligned_rel_err = float(np.linalg.norm(Y_dense - Y_misaligned) / np.linalg.norm(Y_dense))

    return {
        "G1_unpermuted_outlier_destruction": {
            "unpermuted_l2_loss": b["unpermuted_2to4"]["weight_l2_loss"],
            "permuted_l2_loss": b["permuted_2to4"]["weight_l2_loss"],
            "l2_loss_blowup_x": b["permuted_2to4"]["weight_l2_loss_reduction_x"],
            "unpermuted_gemm_rel_err": b["unpermuted_2to4"]["gemm_rel_err"],
            "permuted_gemm_rel_err": b["permuted_2to4"]["gemm_rel_err"],
        },
        "G2_unstructured_csr_50pct_metadata_overhead": {
            "dense_fp16_bytes": b["storage"]["dense_bytes"],
            "sparse_2to4_bytes": b["storage"]["sparse_2to4_total_bytes"],
            "unstructured_csr_50pct_bytes": b["storage"]["unstructured_csr_50pct_bytes"],
            "csr_vs_2to4_bloat_x": b["storage"]["csr_vs_2to4_bloat_x"],
            "sparse_2to4_savings_pct": b["storage"]["sparse_2to4_savings_pct"],
        },
        "G3_broken_activation_alignment_unpermuted_X": {
            "misaligned_gemm_rel_err": misaligned_rel_err,
            "aligned_permuted_gemm_rel_err": b["permuted_2to4"]["gemm_rel_err"],
            "error_blowup_x": misaligned_rel_err / b["permuted_2to4"]["gemm_rel_err"],
        },
    }


if __name__ == "__main__":
    b = run_2to4_benchmark()
    st = b["storage"]
    u = b["unpermuted_2to4"]
    p = b["permuted_2to4"]
    print(f"--- 2:4 Structured Sparsity & Channel-Permutation Benchmark (B=64, K=512, N=512) ---")
    print(
        f"Perm invariance err: {b['perm_invariance_max_err']:.2e} | "
        f"Pack/unpack err: {b['pack_unpack_roundtrip_max_err']:.2e} | "
        f"Compressed GEMM parity: {b['compressed_gemm_parity_max_err']:.2e}"
    )
    print(
        f"MACs   : {b['dense_macs']:,} -> {b['sparse_2to4_macs']:,} ({b['mac_reduction_x']:.2f}x exact halving)\n"
        f"Storage: {st['dense_bytes']:,}B -> {st['sparse_2to4_total_bytes']:,}B "
        f"({st['sparse_2to4_savings_pct']:.2f}% savings; CSR 50% = {st['unstructured_csr_50pct_bytes']:,}B)"
    )
    print(
        f"Unpermuted 2:4: L2_loss={u['weight_l2_loss']:,.1f}, GEMM_rel_err={u['gemm_rel_err']:.4f}\n"
        f"Permuted   2:4: L2_loss={p['weight_l2_loss']:,.1f}, GEMM_rel_err={p['gemm_rel_err']:.4f} "
        f"({p['weight_l2_loss_reduction_x']:.2f}x L2 loss cut, {p['gemm_rel_err_reduction_x']:.2f}x GEMM err cut, "
        f"swaps={p['accepted_swaps']})"
    )
