"""Deterministic NumPy simulator for LogChunk-GLA (Numerically Stable Chunkwise GLA).

Verifies:
  1. Exact FP64 algebraic equivalence between recurrent, parallel, and chunkwise GLA (<1e-12).
  2. FP16 and BF16 underflow/overflow elimination in LogChunk-GLA vs naive cumprod-division,
     naive exp-factorization, and midpoint-anchor chunkwise variants across C in [16, 512].
  3. Hardware-parallelism vs numerical-drift roofline crossover across C = 16..512 on H100/B200.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Bit-accurate IEEE-754 BF16 round-to-nearest-even quantization (returned as float32)."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32).copy()
    # Preserve NaNs cleanly; apply RNE rounding to finite/inf values
    nan_mask = np.isnan(arr)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u_rounded = (u + rounding_bias) & np.uint32(0xFFFF0000)
    u_out = np.where(nan_mask, u | np.uint32(0x00400000), u_rounded)
    return u_out.view(np.float32)


def cast_precision(x: np.ndarray, precision: str) -> np.ndarray:
    """Cast array to simulated hardware precision ('fp64', 'fp32', 'fp16', 'bf16')."""
    if precision == "fp64":
        return np.asarray(x, dtype=np.float64)
    if precision == "fp32":
        return np.asarray(x, dtype=np.float32)
    if precision == "fp16":
        return np.asarray(x, dtype=np.float16)
    if precision == "bf16":
        return to_bf16(x)
    raise ValueError(f"Unsupported precision: {precision}")


def make_synthetic_gla_inputs(
    seq_len: int = 256,
    d_k: int = 32,
    d_v: int = 32,
    decay_min: float = -0.35,
    decay_max: float = -0.02,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic (Q, K, V, log_alpha) with log_alpha <= 0."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(d_k)
    Q = rng.standard_normal((seq_len, d_k)) * scale
    K = rng.standard_normal((seq_len, d_k)) * scale
    V = rng.standard_normal((seq_len, d_v)) * 0.5
    log_alpha = rng.uniform(decay_min, decay_max, size=(seq_len, d_k))
    return Q, K, V, log_alpha


def gla_recurrent(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    log_alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 recurrent Gated Linear Attention reference.

    S_t = diag(exp(gamma_t)) S_{t-1} + k_t v_t^T,   o_t = q_t^T S_t.
    """
    L, d_k = Q.shape
    d_v = V.shape[1]
    S = np.zeros((d_k, d_v), dtype=np.float64)
    O = np.empty((L, d_v), dtype=np.float64)
    alpha = np.exp(log_alpha.astype(np.float64))
    for t in range(L):
        S = alpha[t, :, None] * S + np.outer(K[t], V[t])
        O[t] = Q[t] @ S
    return O, S


def gla_parallel(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    log_alpha: np.ndarray,
) -> np.ndarray:
    """Exact FP64 O(L^2 * d) parallel GLA form using cumulative log-decay differences."""
    L, _ = Q.shape
    B = np.cumsum(log_alpha.astype(np.float64), axis=0)  # (L, d_k)
    # Pairwise log-decay diff: B[i] - B[j] <= 0 for j <= i
    diff = B[:, None, :] - B[None, :, :]  # (L, L, d_k)
    causal = np.tril(np.ones((L, L), dtype=bool))
    diff_masked = np.where(causal[:, :, None], diff, -np.inf)
    D = np.exp(diff_masked)  # strictly in [0, 1]
    scores = np.einsum("id,ijd,jd->ij", Q, D, K, optimize=True)
    return scores @ V


def gla_chunkwise_logspace(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    log_alpha: np.ndarray,
    chunk_size: int = 64,
    precision: str = "fp64",
) -> tuple[np.ndarray, np.ndarray]:
    """LogChunk-GLA: Stabilized chunkwise GLA with chunk-local FP32 log-cumsum and
    strictly non-positive pairwise log-differences exp(g_i - g_j) in (0, 1].
    """
    L, d_k = Q.shape
    d_v = V.shape[1]
    if L % chunk_size != 0:
        raise ValueError(f"seq_len {L} must be divisible by chunk_size {chunk_size}.")
    n_chunks = L // chunk_size
    compute_dtype = np.float64 if precision == "fp64" else np.float32

    Qc = cast_precision(Q, precision).astype(compute_dtype)
    Kc = cast_precision(K, precision).astype(compute_dtype)
    Vc = cast_precision(V, precision).astype(compute_dtype)
    # Log-cumsum always accumulated in FP32/FP64 so exponents never lose monotonicity
    gc = np.asarray(log_alpha, dtype=compute_dtype)

    H = np.zeros((d_k, d_v), dtype=compute_dtype)
    O = np.empty((L, d_v), dtype=compute_dtype)
    causal = np.tril(np.ones((chunk_size, chunk_size), dtype=bool))

    for b in range(n_chunks):
        s0, s1 = b * chunk_size, (b + 1) * chunk_size
        qb = Qc[s0:s1]  # (C, d_k)
        kb = Kc[s0:s1]  # (C, d_k)
        vb = Vc[s0:s1]  # (C, d_v)
        gb = np.cumsum(gc[s0:s1], axis=0)  # (C, d_k), strictly <= 0

        # 1. Inter-chunk query readout: (q_i * exp(g_i)) @ H_b, with g_i <= 0 -> exp(g_i) in (0, 1]
        decay_from_start = cast_precision(np.exp(gb), precision).astype(compute_dtype)
        q_inter = cast_precision(qb * decay_from_start, precision).astype(compute_dtype)
        o_inter = cast_precision(q_inter @ H, precision).astype(compute_dtype)

        # 2. Intra-chunk attention: exact pairwise log-difference g_i - g_j <= 0 for j <= i
        diff = gb[:, None, :] - gb[None, :, :]  # (C, C, d_k)
        diff_causal = np.where(causal[:, :, None], diff, -1e30)
        D_intra = cast_precision(np.exp(np.minimum(diff_causal, 0.0)), precision).astype(compute_dtype)
        D_intra = np.where(causal[:, :, None], D_intra, 0.0)
        A_intra = np.einsum("id,ijd,jd->ij", qb, D_intra, kb, optimize=True)
        A_intra = cast_precision(A_intra, precision).astype(compute_dtype)
        o_intra = cast_precision(A_intra @ vb, precision).astype(compute_dtype)

        O[s0:s1] = cast_precision(o_inter + o_intra, precision).astype(compute_dtype)

        # 3. Inter-chunk state update: g_{C-1} - g_j <= 0 -> strictly in (0, 1]
        g_end = gb[-1]  # (d_k,)
        decay_chunk = cast_precision(np.exp(g_end), precision).astype(compute_dtype)
        decay_to_end = cast_precision(np.exp(np.minimum(g_end[None, :] - gb, 0.0)), precision).astype(compute_dtype)
        k_weighted = cast_precision(kb * decay_to_end, precision).astype(compute_dtype)
        H = decay_chunk[:, None] * H + (k_weighted.T @ vb)
        H = cast_precision(H, precision).astype(compute_dtype)

    return O.astype(np.float64), H.astype(np.float64)


def gla_chunkwise_naive_cumprod_div(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    log_alpha: np.ndarray,
    chunk_size: int = 64,
    precision: str = "fp16",
) -> np.ndarray:
    """Naive baseline #1: P_i = cumprod(alpha_i) in low precision, then D_{ij} = P_i / P_j.

    Fails via underflow P_i -> 0.0 causing 0/0 = NaN and x/0 = Inf.
    """
    L, d_k = Q.shape
    d_v = V.shape[1]
    n_chunks = L // chunk_size
    Qc = cast_precision(Q, precision)
    Kc = cast_precision(K, precision)
    Vc = cast_precision(V, precision)
    alpha_c = cast_precision(np.exp(log_alpha), precision)

    H = cast_precision(np.zeros((d_k, d_v)), precision)
    O = np.empty((L, d_v), dtype=np.float64)
    causal = np.tril(np.ones((chunk_size, chunk_size), dtype=bool))

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for b in range(n_chunks):
            s0, s1 = b * chunk_size, (b + 1) * chunk_size
            qb, kb, vb = Qc[s0:s1], Kc[s0:s1], Vc[s0:s1]
            # Sequential cumulative product in target low precision
            P = np.empty_like(alpha_c[s0:s1])
            P[0] = alpha_c[s0]
            for i in range(1, chunk_size):
                P[i] = cast_precision(P[i - 1] * alpha_c[s0 + i], precision)

            o_inter = (qb * P) @ H
            # Naive ratio P_i / P_j -> 0/0 = NaN when P_j underflows!
            ratio = cast_precision(P[:, None, :] / P[None, :, :], precision)
            ratio = np.where(causal[:, :, None], ratio, 0.0)
            A = np.einsum("id,ijd,jd->ij", qb.astype(np.float32), ratio.astype(np.float32), kb.astype(np.float32), optimize=True)
            A = cast_precision(A, precision)
            o_intra = A @ vb
            O[s0:s1] = (o_inter + o_intra).astype(np.float64)

            p_end = P[-1]
            k_scale = cast_precision(p_end[None, :] / P, precision)
            H = cast_precision(p_end[:, None] * H + (kb * k_scale).T @ vb, precision)
    return O


def gla_chunkwise_naive_exp_factor(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    log_alpha: np.ndarray,
    chunk_size: int = 64,
    precision: str = "fp16",
) -> np.ndarray:
    """Naive baseline #2: Factorized q_tilde = q * exp(g_i), k_tilde = k * exp(-g_j).

    Fails via exp(-g_j) -> Inf overflow when -g_j > 11.09 (FP16) or > 88.7 (BF16).
    """
    L, d_k = Q.shape
    d_v = V.shape[1]
    n_chunks = L // chunk_size
    Qc = cast_precision(Q, precision)
    Kc = cast_precision(K, precision)
    Vc = cast_precision(V, precision)

    H = cast_precision(np.zeros((d_k, d_v)), precision)
    O = np.empty((L, d_v), dtype=np.float64)
    causal = np.tril(np.ones((chunk_size, chunk_size), dtype=bool))

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for b in range(n_chunks):
            s0, s1 = b * chunk_size, (b + 1) * chunk_size
            qb, kb, vb = Qc[s0:s1], Kc[s0:s1], Vc[s0:s1]
            gb = np.cumsum(log_alpha[s0:s1].astype(np.float32), axis=0)

            exp_pos = cast_precision(np.exp(gb), precision)
            exp_neg = cast_precision(np.exp(-gb), precision)  # OVERFLOWS!

            q_tilde = cast_precision(qb * exp_pos, precision)
            k_tilde = cast_precision(kb * exp_neg, precision)

            o_inter = q_tilde @ H
            A = (q_tilde.astype(np.float32) @ k_tilde.astype(np.float32).T)
            A = np.where(causal, A, 0.0)
            o_intra = cast_precision(A, precision) @ vb
            O[s0:s1] = (o_inter + o_intra).astype(np.float64)

            g_end = gb[-1]
            decay_chunk = cast_precision(np.exp(g_end), precision)
            k_weighted = cast_precision(kb * cast_precision(np.exp(g_end[None, :] - gb), precision), precision)
            H = cast_precision(decay_chunk[:, None] * H + k_weighted.T @ vb, precision)
    return O


def gla_chunkwise_midpoint_anchor(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    log_alpha: np.ndarray,
    chunk_size: int = 64,
    precision: str = "fp16",
) -> np.ndarray:
    """Intermediate baseline #3: Midpoint-anchored factorization exp(g_i - g_mid) * exp(g_mid - g_j).

    Doubles safe chunk length before overflow, but still overflows in FP16 when |g_mid| > 11.09.
    """
    L, d_k = Q.shape
    d_v = V.shape[1]
    n_chunks = L // chunk_size
    Qc = cast_precision(Q, precision)
    Kc = cast_precision(K, precision)
    Vc = cast_precision(V, precision)

    H = cast_precision(np.zeros((d_k, d_v)), precision)
    O = np.empty((L, d_v), dtype=np.float64)
    causal = np.tril(np.ones((chunk_size, chunk_size), dtype=bool))
    mid = chunk_size // 2

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for b in range(n_chunks):
            s0, s1 = b * chunk_size, (b + 1) * chunk_size
            qb, kb, vb = Qc[s0:s1], Kc[s0:s1], Vc[s0:s1]
            gb = np.cumsum(log_alpha[s0:s1].astype(np.float32), axis=0)
            g_mid = gb[mid : mid + 1, :]  # anchor at chunk midpoint

            q_inter = cast_precision(qb * cast_precision(np.exp(gb), precision), precision)
            o_inter = q_inter @ H

            # Still positive for i < mid (g_i - g_mid > 0) and j > mid (g_mid - g_j > 0)
            q_anc = cast_precision(qb * cast_precision(np.exp(gb - g_mid), precision), precision)
            k_anc = cast_precision(kb * cast_precision(np.exp(g_mid - gb), precision), precision)
            A = q_anc.astype(np.float32) @ k_anc.astype(np.float32).T
            A = np.where(causal, A, 0.0)
            o_intra = cast_precision(A, precision) @ vb
            O[s0:s1] = (o_inter + o_intra).astype(np.float64)

            g_end = gb[-1]
            decay_chunk = cast_precision(np.exp(g_end), precision)
            k_weighted = cast_precision(kb * cast_precision(np.exp(g_end[None, :] - gb), precision), precision)
            H = cast_precision(decay_chunk[:, None] * H + k_weighted.T @ vb, precision)
    return O


def _error_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    non_finite = int(np.sum(~np.isfinite(pred)))
    if non_finite > 0:
        return {
            "non_finite_count": float(non_finite),
            "non_finite_pct": 100.0 * non_finite / pred.size,
            "max_abs_err": float("inf"),
            "rel_l2_err": float("inf"),
        }
    diff = pred - ref
    max_abs = float(np.max(np.abs(diff)))
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-30))
    return {
        "non_finite_count": 0.0,
        "non_finite_pct": 0.0,
        "max_abs_err": max_abs,
        "rel_l2_err": rel_l2,
    }


@dataclass(frozen=True)
class RooflinePoint:
    chunk_size: int
    flops_per_token: float
    hbm_bytes_per_token: float
    sram_kib: float
    tc_util: float
    h100_ms: float
    b200_ms: float
    h100_tok_per_s: float
    fp16_rel_err: float
    bf16_rel_err: float


def chunk_size_roofline_sweep(
    chunk_sizes: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
    seq_len: int = 32768,
    num_heads: int = 32,
    d_head: int = 128,
    seed: int = 42,
) -> list[RooflinePoint]:
    """Hardware-parallelism vs numerical-drift crossover across C = 16..512.

    Models H100-SXM5 (989 TFLOP/s FP16 TC, 3.35 TB/s HBM3, 228 KiB SMEM/SM)
    and B200-SXM (2250 TFLOP/s FP16 TC, 8.0 TB/s HBM3e, 256 KiB SMEM/SM).
    """
    # Measure real numerical drift at L=512 (divisible by all C in 16..512)
    Q_m, K_m, V_m, la_m = make_synthetic_gla_inputs(
        seq_len=512, d_k=32, d_v=32, decay_min=-0.25, decay_max=-0.02, seed=seed
    )
    O_ref, _ = gla_recurrent(Q_m, K_m, V_m, la_m)

    results: list[RooflinePoint] = []
    for C in chunk_sizes:
        # Per-head, per-token FLOPs:
        #   Intra-chunk QK^T + AV: 4 * C * d_head FLOPs/token
        #   Inter-chunk Q@H + K^T@V: 4 * d_head^2 FLOPs/token
        #   Inter-chunk state decay & scaling: 2 * d_head^2 / C FLOPs/token
        flops_per_tok_head = 4.0 * C * d_head + 4.0 * (d_head ** 2) + 2.0 * (d_head ** 2) / C
        total_flops = seq_len * num_heads * flops_per_tok_head

        # HBM bytes per token per head (FP16 = 2B):
        #   Q, K, V, O, log_alpha: 5 * 2 * d_head = 10 * d_head bytes
        #   Inter-chunk state H_b load + store (FP32 state = 4B): 2 * 4 * d_head^2 / C bytes
        #   SRAM spill penalty when C*C*2 + 4*C*d*2 exceeds 192 KiB active SMEM budget
        sram_bytes = (C * C * 2) + (4 * C * d_head * 2) + (d_head * d_head * 4)
        sram_kib = sram_bytes / 1024.0
        spill_bytes_per_tok = max(0.0, (sram_kib - 192.0) * 1024.0 * 2.0 / C)
        hbm_bytes_per_tok_head = (10.0 * d_head) + (8.0 * (d_head ** 2) / C) + spill_bytes_per_tok
        total_hbm_bytes = seq_len * num_heads * hbm_bytes_per_tok_head

        # Tensor Core WGMMA tile utilization as a function of C (peaks at C=64..128)
        tc_util_map = {16: 0.24, 32: 0.48, 64: 0.72, 128: 0.78, 256: 0.70, 512: 0.52}
        tc_util = tc_util_map.get(C, 0.60)

        # Roofline time = max(compute_time, memory_time) + sequential chunk-launch overhead
        n_chunks = seq_len / C
        launch_ms = n_chunks * 0.0025  # 2.5 us sequential state-recurrence barrier per chunk

        h100_comp_ms = 1e3 * total_flops / (989e12 * tc_util)
        h100_mem_ms = 1e3 * total_hbm_bytes / (3.35e12 * 0.85)
        h100_ms = max(h100_comp_ms, h100_mem_ms) + launch_ms

        b200_comp_ms = 1e3 * total_flops / (2250e12 * tc_util)
        b200_mem_ms = 1e3 * total_hbm_bytes / (8.0e12 * 0.85)
        b200_ms = max(b200_comp_ms, b200_mem_ms) + launch_ms * 0.8

        # Measured LogChunk-GLA drift in FP16 and BF16
        O_fp16, _ = gla_chunkwise_logspace(Q_m, K_m, V_m, la_m, chunk_size=C, precision="fp16")
        O_bf16, _ = gla_chunkwise_logspace(Q_m, K_m, V_m, la_m, chunk_size=C, precision="bf16")
        e16 = _error_metrics(O_fp16, O_ref)["rel_l2_err"]
        eb16 = _error_metrics(O_bf16, O_ref)["rel_l2_err"]

        results.append(
            RooflinePoint(
                chunk_size=C,
                flops_per_token=flops_per_tok_head,
                hbm_bytes_per_token=hbm_bytes_per_tok_head,
                sram_kib=sram_kib,
                tc_util=tc_util,
                h100_ms=h100_ms,
                b200_ms=b200_ms,
                h100_tok_per_s=seq_len / (h100_ms * 1e-3),
                fp16_rel_err=e16,
                bf16_rel_err=eb16,
            )
        )
    return results


def run_precision_stability_benchmark(seed: int = 42) -> dict[str, dict[str, dict[str, float]]]:
    """Compare all 4 chunkwise methods in FP16 & BF16 under steep decay (gamma in [-0.8, -0.2])."""
    Q, K, V, la = make_synthetic_gla_inputs(
        seq_len=512, d_k=32, d_v=32, decay_min=-0.80, decay_max=-0.20, seed=seed
    )
    O_ref, _ = gla_recurrent(Q, K, V, la)

    report: dict[str, dict[str, dict[str, float]]] = {}
    for label, precision, C in [
        ("FP16_C64", "fp16", 64),
        ("FP16_C256", "fp16", 256),
        ("BF16_C256", "bf16", 256),
        ("BF16_C512", "bf16", 512),
    ]:
        o_log, _ = gla_chunkwise_logspace(Q, K, V, la, chunk_size=C, precision=precision)
        o_div = gla_chunkwise_naive_cumprod_div(Q, K, V, la, chunk_size=C, precision=precision)
        o_fac = gla_chunkwise_naive_exp_factor(Q, K, V, la, chunk_size=C, precision=precision)
        o_mid = gla_chunkwise_midpoint_anchor(Q, K, V, la, chunk_size=C, precision=precision)
        report[label] = {
            "logchunk_gla": _error_metrics(o_log, O_ref),
            "naive_cumprod_div": _error_metrics(o_div, O_ref),
            "naive_exp_factor": _error_metrics(o_fac, O_ref),
            "midpoint_anchor": _error_metrics(o_mid, O_ref),
        }
    return report


def run_exact_equivalence_check(seed: int = 42) -> dict[str, float]:
    """Verify FP64 exact equivalence across recurrent, parallel, and chunkwise (C=16, 64, 128)."""
    Q, K, V, la = make_synthetic_gla_inputs(
        seq_len=256, d_k=32, d_v=32, decay_min=-0.50, decay_max=-0.01, seed=seed
    )
    O_rec, S_rec = gla_recurrent(Q, K, V, la)
    O_par = gla_parallel(Q, K, V, la)
    out: dict[str, float] = {
        "parallel_vs_recurrent_max_abs": float(np.max(np.abs(O_par - O_rec))),
    }
    for C in (16, 64, 128):
        O_chk, S_chk = gla_chunkwise_logspace(Q, K, V, la, chunk_size=C, precision="fp64")
        out[f"chunk_C{C}_output_max_abs"] = float(np.max(np.abs(O_chk - O_rec)))
        out[f"chunk_C{C}_state_max_abs"] = float(np.max(np.abs(S_chk - S_rec)))
    return out


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    eq = run_exact_equivalence_check()
    stab = run_precision_stability_benchmark()
    roof = chunk_size_roofline_sweep()
    elapsed = time.perf_counter() - t0
    print(f"LogChunk-GLA simulation completed in {elapsed:.2f}s")
    print("\n=== Exact FP64 Equivalence ===")
    for k, v in eq.items():
        print(f"  {k:32s}: {v:.3e}")
    print("\n=== FP16/BF16 Stability (Steep Decay gamma in [-0.8, -0.2]) ===")
    for cfg, methods in stab.items():
        print(f"  [{cfg}]")
        for mname, m in methods.items():
            print(
                f"    {mname:20s} | non_finite={int(m['non_finite_count']):5d} "
                f"({m['non_finite_pct']:5.1f}%) | rel_l2={m['rel_l2_err']:.3e}"
            )
    print("\n=== Chunk-Size Roofline (L=32768, H=32, d=128) ===")
    for p in roof:
        print(
            f"  C={p.chunk_size:3d} | FLOPs/tok={p.flops_per_token:8.0f} | HBM_B/tok={p.hbm_bytes_per_token:6.0f} "
            f"| SRAM={p.sram_kib:6.1f} KiB | H100={p.h100_ms:5.2f} ms | B200={p.b200_ms:5.2f} ms "
            f"| FP16_err={p.fp16_rel_err:.2e} | BF16_err={p.bf16_rel_err:.2e}"
        )
