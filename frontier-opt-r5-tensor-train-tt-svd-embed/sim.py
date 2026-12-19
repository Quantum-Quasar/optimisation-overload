"""Deterministic NumPy implementation of Oseledets TT-SVD & Optimal Core-Order TT-Matvec.

Implements:
1. Oseledets TT-SVD decomposition for general k-way tensors and k-way TT-Matrix (MPO) layers,
   returning orthogonal left TT-cores and exact per-step SVD truncation tail errors `eps_i`.
2. Direct TT-Matvec (`y = W_TT @ x`) via optimal sequential core contraction (both right-to-left
   and left-to-right orders, with exact MAC accounting) — NEVER reconstructing the dense M x N matrix!
3. Direct TT-Embedding row lookup (`W_TT[token_id, :]`) via k tiny core contractions.
4. Verifies:
   - Exact full-rank reconstruction (< 1e-12) and exact TT-matvec parity (< 1e-12).
   - Oseledets' Pythagorean Frobenius error bound: ||T - T_TT||_F <= sqrt(sum_i eps_i^2).
   - 10x–14,563x parameter & 14.2x FLOP compression on 1024x1024, 4096x4096, and LLM 65536x4096 tables.
   - 10x exact contraction-order MAC reduction (optimal RTL vs suboptimal LTR on asymmetric modes).
"""

from __future__ import annotations

import math
import time
from typing import Any
import numpy as np

DEFAULT_SEED = 20261218


# ---------------------------------------------------------------------------
# 1. Oseledets TT-SVD Decomposition (General k-Way Tensor & TT-Matrix)
# ---------------------------------------------------------------------------

def tt_svd(
    tensor: np.ndarray,
    max_rank: int | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Oseledets TT-SVD decomposition of a k-way tensor T of shape (n_1, ..., n_k).

    Returns:
      cores: list of k 3D arrays G_i of shape (r_{i-1}, n_i, r_i) with r_0 = r_k = 1.
      trunc_eps_sq: list of (k - 1) squared Frobenius truncation tail errors eps_i^2.
    """
    shape = tensor.shape
    k = len(shape)
    C = np.asarray(tensor, dtype=np.float64).copy()
    cores: list[np.ndarray] = []
    trunc_eps_sq: list[float] = []
    r_prev = 1

    for i in range(k - 1):
        n_i = shape[i]
        C_mat = C.reshape(r_prev * n_i, -1)
        U, s, Vt = np.linalg.svd(C_mat, full_matrices=False)
        r_i = len(s) if max_rank is None else min(max_rank, len(s))
        tail_sq = float(np.sum(s[r_i:] ** 2)) if r_i < len(s) else 0.0
        trunc_eps_sq.append(tail_sq)

        cores.append(U[:, :r_i].reshape(r_prev, n_i, r_i))
        C = s[:r_i, None] * Vt[:r_i, :]
        r_prev = r_i

    cores.append(C.reshape(r_prev, shape[-1], 1))
    return cores, trunc_eps_sq


def tt_reconstruct(cores: list[np.ndarray]) -> np.ndarray:
    """Reconstruct dense k-way tensor from TT-cores (used ONLY for verification)."""
    res = cores[0]  # (1, n_1, r_1)
    for g in cores[1:]:
        res = np.tensordot(res, g, axes=([-1], [0]))
    return res.reshape([g.shape[1] for g in cores])


def matrix_to_tt_matrix(
    W: np.ndarray,
    out_modes: tuple[int, ...],
    in_modes: tuple[int, ...],
    max_rank: int | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Decompose dense matrix W ∈ R^{M x N} into k 4D TT-Matrix cores G_i ∈ R^{r_{i-1} x m_i x n_i x r_i}."""
    k = len(out_modes)
    assert len(in_modes) == k
    M, N = math.prod(out_modes), math.prod(in_modes)
    assert W.shape == (M, N)

    T = W.reshape(*out_modes, *in_modes)
    perm = []
    for i in range(k):
        perm.extend([i, k + i])
    T_paired = np.transpose(T, perm).reshape([out_modes[i] * in_modes[i] for i in range(k)])

    cores_3d, trunc_eps_sq = tt_svd(T_paired, max_rank=max_rank)
    cores_4d = [
        g.reshape(g.shape[0], out_modes[i], in_modes[i], g.shape[2])
        for i, g in enumerate(cores_3d)
    ]
    return cores_4d, trunc_eps_sq


def tt_matrix_to_dense(cores_4d: list[np.ndarray]) -> np.ndarray:
    """Reconstruct dense M x N matrix from 4D TT-Matrix cores (verification only)."""
    k = len(cores_4d)
    out_modes = [g.shape[1] for g in cores_4d]
    in_modes = [g.shape[2] for g in cores_4d]
    cores_3d = [g.reshape(g.shape[0], g.shape[1] * g.shape[2], g.shape[3]) for g in cores_4d]
    T_paired = tt_reconstruct(cores_3d)
    T_inter = T_paired.reshape([d for pair in zip(out_modes, in_modes) for d in pair])
    inv_perm = list(range(0, 2 * k, 2)) + list(range(1, 2 * k, 2))
    return np.transpose(T_inter, inv_perm).reshape(math.prod(out_modes), math.prod(in_modes))


# ---------------------------------------------------------------------------
# 2. Direct Optimal Core-Order TT-Matvec & TT-Embedding Lookup
# ---------------------------------------------------------------------------

def tt_matvec(cores_4d: list[np.ndarray], x: np.ndarray, order: str = "rtl") -> np.ndarray:
    """Compute y = W_TT @ x directly via sequential core contraction (NEVER materializes W).

    Args:
      cores_4d: list of k 4D cores (r_{i-1}, m_i, n_i, r_i).
      x: input vector of length prod(n_i).
      order: "rtl" (right-to-left, i = k-1..0) or "ltr" (left-to-right, i = 0..k-1).
    """
    k = len(cores_4d)
    in_modes = [g.shape[2] for g in cores_4d]
    out_modes = [g.shape[1] for g in cores_4d]

    if order == "rtl":
        # state: (n_0, ..., n_{i-1}, n_i, r_{i+1}, m_{i+1}, ..., m_{k-1})
        state = x.reshape(*in_modes, 1)
        for i in range(k - 1, -1, -1):
            g = cores_4d[i]  # (r_prev, m_i, n_i, r_next)
            state = np.tensordot(state, g, axes=([i, i + 1], [2, 3]))
            # axes now: (n_0..n_{i-1}, m_{i+1}..m_{k-1}, r_prev, m_i)
            ndim = state.ndim
            perm = list(range(i)) + [ndim - 2, ndim - 1] + list(range(i, ndim - 2))
            state = np.transpose(state, perm)
        return state.reshape(math.prod(out_modes))

    if order == "ltr":
        # state: (m_0, ..., m_{i-1}, r_i, n_i, n_{i+1}, ..., n_{k-1})
        state = x.reshape(1, *in_modes)
        for i in range(k):
            g = cores_4d[i]  # (r_prev, m_i, n_i, r_next)
            state = np.tensordot(state, g, axes=([i, i + 1], [0, 2]))
            # axes now: (m_0..m_{i-1}, n_{i+1}..n_{k-1}, m_i, r_next)
            ndim = state.ndim
            perm = list(range(i)) + [ndim - 2, ndim - 1] + list(range(i, ndim - 2))
            state = np.transpose(state, perm)
        # final shape: (m_0, ..., m_{k-1}, r_k=1)
        return state.reshape(math.prod(out_modes))

    raise ValueError(f"Unknown contraction order: {order}")


def tt_matvec_exact_macs(cores_4d: list[np.ndarray], order: str = "rtl") -> int:
    """Exact MAC count for sequential TT-matvec in either 'rtl' or 'ltr' order."""
    k = len(cores_4d)
    in_modes = [g.shape[2] for g in cores_4d]
    out_modes = [g.shape[1] for g in cores_4d]
    total = 0
    if order == "rtl":
        for i in range(k - 1, -1, -1):
            r_prev, m_i, n_i, r_next = cores_4d[i].shape
            prefix_in = math.prod(in_modes[:i]) if i > 0 else 1
            suffix_out = math.prod(out_modes[i + 1 :]) if i + 1 < k else 1
            total += prefix_in * suffix_out * r_prev * m_i * n_i * r_next
        return total
    if order == "ltr":
        for i in range(k):
            r_prev, m_i, n_i, r_next = cores_4d[i].shape
            prefix_out = math.prod(out_modes[:i]) if i > 0 else 1
            suffix_in = math.prod(in_modes[i + 1 :]) if i + 1 < k else 1
            total += prefix_out * suffix_in * r_prev * m_i * n_i * r_next
        return total
    raise ValueError(f"Unknown contraction order: {order}")


def tt_embedding_lookup(cores_4d: list[np.ndarray], token_id: int) -> np.ndarray:
    """Direct O(k) TT-Embedding row lookup W_TT[token_id, :] without materializing W_TT."""
    out_modes = [g.shape[1] for g in cores_4d]
    in_modes = [g.shape[2] for g in cores_4d]
    # Mixed-radix decomposition of token_id across out_modes
    idx_digits = []
    rem = token_id
    for m in reversed(out_modes):
        idx_digits.append(rem % m)
        rem //= m
    idx_digits.reverse()

    # Slice each core along its row mode m_i -> (r_{i-1}, n_i, r_i) and contract left-to-right
    res = cores_4d[0][:, idx_digits[0], :, :]  # (1, n_0, r_1)
    for i in range(1, len(cores_4d)):
        sl = cores_4d[i][:, idx_digits[i], :, :]  # (r_i, n_i, r_{i+1})
        res = np.tensordot(res, sl, axes=([-1], [0]))
    return res.reshape(math.prod(in_modes))


def tt_param_count(cores_4d: list[np.ndarray]) -> int:
    return sum(int(g.size) for g in cores_4d)


# ---------------------------------------------------------------------------
# 3. Verification Benchmarks & Graveyard Probes
# ---------------------------------------------------------------------------

def make_random_tt_cores(
    out_modes: tuple[int, ...],
    in_modes: tuple[int, ...],
    rank: int,
    seed: int = DEFAULT_SEED,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    k = len(out_modes)
    cores = []
    for i in range(k):
        r_prev = 1 if i == 0 else rank
        r_next = 1 if i == k - 1 else rank
        g = rng.standard_normal((r_prev, out_modes[i], in_modes[i], r_next)) / math.sqrt(r_next * in_modes[i])
        cores.append(g)
    return cores


def make_structured_low_tt_rank_matrix(
    out_modes: tuple[int, ...],
    in_modes: tuple[int, ...],
    true_rank: int,
    noise_std: float = 0.01,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Synthesize a realistic structured projection matrix with true TT-rank + small noise."""
    cores = make_random_tt_cores(out_modes, in_modes, rank=true_rank, seed=seed)
    W = tt_matrix_to_dense(cores)
    if noise_std > 0.0:
        rng = np.random.default_rng(seed + 101)
        W = W + rng.standard_normal(W.shape) * noise_std
    return W


def run_exactness_and_oseledets_check(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Verify full-rank exactness (<1e-12), TT-embedding lookup, and Oseledets bound on 256x256."""
    rng = np.random.default_rng(seed)
    out_modes = (4, 4, 4, 4)
    in_modes = (4, 4, 4, 4)
    W = make_structured_low_tt_rank_matrix(out_modes, in_modes, true_rank=4, noise_std=0.05, seed=seed)
    x = rng.standard_normal(256)
    y_dense = W @ x

    # 1. Full-rank TT-SVD (exact reconstruction & exact TT-matvec parity)
    cores_full, eps_full = matrix_to_tt_matrix(W, out_modes, in_modes, max_rank=None)
    W_rec_full = tt_matrix_to_dense(cores_full)
    y_tt_rtl = tt_matvec(cores_full, x, order="rtl")
    y_tt_ltr = tt_matvec(cores_full, x, order="ltr")
    full_recon_err = float(np.linalg.norm(W - W_rec_full))
    full_matvec_err = float(np.max(np.abs(y_dense - y_tt_rtl)))
    ltr_vs_rtl_err = float(np.max(np.abs(y_tt_rtl - y_tt_ltr)))

    # 2. Exact TT-embedding row lookup parity
    emb_err = float(np.max(np.abs(tt_embedding_lookup(cores_full, 173) - W[173, :])))

    # 3. Truncated TT-SVD across ranks r = 2, 4, 8: verify Oseledets bound ||W - W_TT||_F <= sqrt(sum eps_i^2)
    rank_checks = []
    for r in [2, 4, 8]:
        cores_r, eps_sq = matrix_to_tt_matrix(W, out_modes, in_modes, max_rank=r)
        W_r = tt_matrix_to_dense(cores_r)
        actual_frob = float(np.linalg.norm(W - W_r))
        oseledets_bound = math.sqrt(sum(eps_sq))
        y_r = tt_matvec(cores_r, x, order="rtl")
        y_r_from_dense = W_r @ x
        matvec_consistency_err = float(np.max(np.abs(y_r - y_r_from_dense)))
        rank_checks.append({
            "rank": r,
            "actual_frob_err": actual_frob,
            "oseledets_bound": oseledets_bound,
            "bound_holds": actual_frob <= oseledets_bound + 1e-12,
            "matvec_consistency_err": matvec_consistency_err,
            "params": tt_param_count(cores_r),
            "param_compression_x": W.size / tt_param_count(cores_r),
        })

    return {
        "full_recon_frob_err": full_recon_err,
        "full_matvec_max_err": full_matvec_err,
        "ltr_vs_rtl_max_err": ltr_vs_rtl_err,
        "embedding_lookup_max_err": emb_err,
        "full_sum_eps_sq": sum(eps_full),
        "rank_checks": rank_checks,
    }


def run_compression_and_speed_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Benchmark 1024x1024 TT-SVD, 4096x4096 TT-Matvec (>14x MACs, >14,563x params), and LLM 65536x4096."""
    rng = np.random.default_rng(seed + 11)

    # A. 1024x1024 end-to-end TT-SVD (k=5, modes=(4,4,4,4,4), r=4)
    modes_1024 = (4, 4, 4, 4, 4)
    W_1024 = make_structured_low_tt_rank_matrix(modes_1024, modes_1024, true_rank=4, noise_std=0.002, seed=seed)
    x_1024 = rng.standard_normal(1024)
    cores_1024, eps_1024 = matrix_to_tt_matrix(W_1024, modes_1024, modes_1024, max_rank=4)
    y_1024_dense = W_1024 @ x_1024
    y_1024_tt = tt_matvec(cores_1024, x_1024, order="rtl")
    rel_err_1024 = float(np.linalg.norm(y_1024_tt - y_1024_dense) / np.linalg.norm(y_1024_dense))

    # B. 4096x4096 TT-Matvec (k=6, modes=(4,4,4,4,4,4), r=4): 14,563.6x params & 14.22x MACs!
    modes_4096 = (4, 4, 4, 4, 4, 4)
    cores_4096 = make_random_tt_cores(modes_4096, modes_4096, rank=4, seed=seed + 22)
    W_4096 = tt_matrix_to_dense(cores_4096)
    x_4096 = rng.standard_normal(4096)
    y_4096_dense = W_4096 @ x_4096
    y_4096_tt = tt_matvec(cores_4096, x_4096, order="rtl")
    exact_parity_4096 = float(np.max(np.abs(y_4096_dense - y_4096_tt)))

    # Wall-clock microbenchmark on 4096x4096 (20 matvecs)
    n_iters = 20
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = W_4096 @ x_4096
    t_dense_4096_us = ((time.perf_counter() - t0) / n_iters) * 1e6

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = tt_matvec(cores_4096, x_4096, order="rtl")
    t_tt_4096_us = ((time.perf_counter() - t0) / n_iters) * 1e6

    # C. LLM-scale 65536 x 4096 embedding table (k=4: out=(16,16,16,16), in=(8,8,8,8), r=16 & r=32)
    llm_dense_params = 65536 * 4096
    llm_tt_r16_params = 2 * (16 * 8 * 16) + 2 * (16 * 8 * 16 * 16)  # 69,632
    llm_tt_r32_params = 2 * (16 * 8 * 32) + 2 * (16 * 8 * 32 * 32)  # 270,336

    return {
        "matrix_1024": {
            "dense_params": int(W_1024.size),
            "tt_params": tt_param_count(cores_1024),
            "param_compression_x": W_1024.size / tt_param_count(cores_1024),
            "dense_macs": int(W_1024.size),
            "tt_macs": tt_matvec_exact_macs(cores_1024, order="rtl"),
            "flop_compression_x": W_1024.size / tt_matvec_exact_macs(cores_1024, order="rtl"),
            "rel_err_vs_orig": rel_err_1024,
            "oseledets_bound": math.sqrt(sum(eps_1024)),
        },
        "matrix_4096": {
            "dense_params": int(W_4096.size),
            "tt_params": tt_param_count(cores_4096),
            "param_compression_x": W_4096.size / tt_param_count(cores_4096),
            "dense_macs": int(W_4096.size),
            "tt_macs": tt_matvec_exact_macs(cores_4096, order="rtl"),
            "flop_compression_x": W_4096.size / tt_matvec_exact_macs(cores_4096, order="rtl"),
            "exact_parity_max_err": exact_parity_4096,
            "dense_us": t_dense_4096_us,
            "tt_us": t_tt_4096_us,
            "wall_speedup_x": t_dense_4096_us / t_tt_4096_us,
        },
        "llm_embed_65536x4096": {
            "dense_params": llm_dense_params,
            "tt_r16_params": llm_tt_r16_params,
            "r16_compression_x": llm_dense_params / llm_tt_r16_params,
            "tt_r32_params": llm_tt_r32_params,
            "r32_compression_x": llm_dense_params / llm_tt_r32_params,
        },
    }


def probe_graveyard_failures(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Quantitatively measure 4 failed/rejected tensor-network designs."""
    bench = run_compression_and_speed_benchmark(seed=seed)
    m4096 = bench["matrix_4096"]

    # G1: Reconstructing dense W_TT before matvec destroys FLOP & memory savings (14.22x wasted MACs!)
    g1_bloat_x = m4096["dense_macs"] / m4096["tt_macs"]

    # G2: Over-aggressive rank-1 truncation on rank-6 structured matrix destroys accuracy
    out_modes, in_modes = (4, 8, 8, 4), (4, 8, 8, 4)
    W = make_structured_low_tt_rank_matrix(out_modes, in_modes, true_rank=6, noise_std=0.0, seed=seed)
    cores_r1, eps_r1 = matrix_to_tt_matrix(W, out_modes, in_modes, max_rank=1)
    W_r1 = tt_matrix_to_dense(cores_r1)
    r1_rel_frob_err = float(np.linalg.norm(W - W_r1) / np.linalg.norm(W))

    # G3: Full-rank TT-SVD on dense unstructured random Gaussian matrix (parameter bloat > 2x!)
    rng = np.random.default_rng(seed + 55)
    W_rand = rng.standard_normal((256, 256))
    cores_rand_full, _ = matrix_to_tt_matrix(W_rand, (4, 4, 4, 4), (4, 4, 4, 4), max_rank=None)
    rand_full_params = tt_param_count(cores_rand_full)
    rand_bloat_x = rand_full_params / W_rand.size

    # G4: Suboptimal left-to-right contraction order on asymmetric modes out=(16,4,4,4), in=(4,4,4,16), r=4
    # Exact same matvec (<1e-12 parity), but LTR expands 4->16 first: 655,360 MACs vs 65,536 MACs (10.0x blowup!)
    cores_asym = make_random_tt_cores((16, 4, 4, 4), (4, 4, 4, 16), rank=4, seed=seed + 77)
    x_asym = rng.standard_normal(1024)
    y_rtl = tt_matvec(cores_asym, x_asym, order="rtl")
    y_ltr = tt_matvec(cores_asym, x_asym, order="ltr")
    rtl_macs = tt_matvec_exact_macs(cores_asym, order="rtl")
    ltr_macs = tt_matvec_exact_macs(cores_asym, order="ltr")

    return {
        "G1_naive_materialize_before_matvec": {
            "direct_tt_macs": m4096["tt_macs"],
            "materialize_matvec_macs": m4096["dense_macs"],
            "wasted_flop_ratio_x": g1_bloat_x,
        },
        "G2_rank1_overtruncation_accuracy_collapse": {
            "true_rank": 6,
            "trunc_rank": 1,
            "rel_frob_err": r1_rel_frob_err,
            "oseledets_bound": math.sqrt(sum(eps_r1)),
        },
        "G3_full_rank_tt_unstructured_bloat": {
            "dense_params": int(W_rand.size),
            "tt_full_params": rand_full_params,
            "param_bloat_x": rand_bloat_x,
        },
        "G4_suboptimal_contraction_order_blowup": {
            "optimal_rtl_macs": rtl_macs,
            "suboptimal_ltr_macs": ltr_macs,
            "order_mac_blowup_x": ltr_macs / rtl_macs,
            "rtl_vs_ltr_max_err": float(np.max(np.abs(y_rtl - y_ltr))),
        },
    }


if __name__ == "__main__":
    ex = run_exactness_and_oseledets_check()
    print("--- Exactness & Oseledets Bound (256x256, k=4) ---")
    print(
        f"Full-rank recon err: {ex['full_recon_frob_err']:.2e} | "
        f"TT-matvec err: {ex['full_matvec_max_err']:.2e} | "
        f"LTR vs RTL err: {ex['ltr_vs_rtl_max_err']:.2e} | "
        f"TT-Embed err: {ex['embedding_lookup_max_err']:.2e}"
    )
    for rc in ex["rank_checks"]:
        print(
            f"  rank={rc['rank']:2d}: actual_frob={rc['actual_frob_err']:.6f} <= oseledets={rc['oseledets_bound']:.6f} "
            f"(holds={rc['bound_holds']}), matvec_parity={rc['matvec_consistency_err']:.2e}, compress={rc['param_compression_x']:.1f}x"
        )
    b = run_compression_and_speed_benchmark()
    m1 = b["matrix_1024"]
    m4 = b["matrix_4096"]
    llm = b["llm_embed_65536x4096"]
    print(
        f"\n--- 1024x1024 End-to-End TT-SVD (k=5, r=4) ---\n"
        f"Params: {m1['dense_params']:,} -> {m1['tt_params']:,} ({m1['param_compression_x']:.1f}x)\n"
        f"MACs  : {m1['dense_macs']:,} -> {m1['tt_macs']:,} ({m1['flop_compression_x']:.2f}x) | rel_err={m1['rel_err_vs_orig']:.4f}"
    )
    print(
        f"\n--- 4096x4096 Direct TT-Matvec (k=6, r=4) ---\n"
        f"Params: {m4['dense_params']:,} -> {m4['tt_params']:,} ({m4['param_compression_x']:.1f}x)\n"
        f"MACs  : {m4['dense_macs']:,} -> {m4['tt_macs']:,} ({m4['flop_compression_x']:.2f}x) | parity={m4['exact_parity_max_err']:.2e}\n"
        f"Wall  : dense={m4['dense_us']:.1f}us vs TT={m4['tt_us']:.1f}us ({m4['wall_speedup_x']:.2f}x)"
    )
    print(
        f"\n--- LLM Embedding 65536x4096 (268.4M params, k=4) ---\n"
        f"r=16: {llm['tt_r16_params']:,} params ({llm['r16_compression_x']:.1f}x) | "
        f"r=32: {llm['tt_r32_params']:,} params ({llm['r32_compression_x']:.1f}x)"
    )
