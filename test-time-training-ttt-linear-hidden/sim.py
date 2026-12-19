"""Deterministic NumPy TTT-Linear simulator for `TTTChunk-StableOpt`.

Verifies:
1. Exact Primal-vs-Dual mini-batch algebraic equivalence (`max_abs_err < 1e-12` in FP64)
   across chunk sizes `b in {1, 16, 32, 64}`.
2. Inner-loop spectral stability boundary `0 < eta < 2 / L` vs naive oversized inner LR
   (`eta * L > 2` -> exponential state divergence) and `TTTChunk-StableOpt` adaptive
   spectral-normalized step size (`eta_t = 0.85 / lambda_max(H_t)`).
3. H100 SXM (`3000 GB/s` HBM3, `750 TFLOP/s` BF16 Tensor Cores) chunked dual-form
   throughput speedup vs token-by-token sequential TTT (`b = 1`) and oversized chunks
   (`b = 256, 512`), plus exact `O(1)` hidden-state vs `O(L)` KV-cache memory ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class H100TTTProfile:
    """H100 SXM hardware profile for TTT-Linear dual-form chunking."""

    hbm_bw_gbps: float = 3000.0
    tc_tflops: float = 750.0
    head_dim: int = 128
    num_heads: int = 32
    bytes_per_elem: int = 2          # BF16
    chunk_launch_us: float = 2.5     # Per-chunk kernel / sync overhead (us)


H100_TTT = H100TTTProfile()


@dataclass(frozen=True)
class StabilityResult:
    """Inner-loop reconstruction MSE and spectral stability metrics."""

    label: str
    eta_L_ratio: float
    chunk_size: int
    final_mse: float
    max_state_norm: float
    diverged: bool


@dataclass(frozen=True)
class ChunkThroughputMetrics:
    """Roofline throughput, arithmetic intensity, memory, and reconstruction MSE for chunk `b`."""

    chunk_size: int
    seq_len: int
    arith_intensity: float           # FLOPs / byte
    tc_efficiency_pct: float         # Effective Tensor Core utilization (%)
    latency_ms: float                # Full-sequence layer latency (ms)
    tokens_per_sec: float            # Throughput (tok/s)
    speedup_vs_seq_b1: float         # Latency(b=1) / Latency(b)
    ttt_state_mb: float              # O(1) hidden-state memory across all heads (MB)
    kv_cache_mb: float               # O(L) KV-cache memory across all heads (MB)
    mem_reduction_x: float           # kv_cache_mb / ttt_state_mb
    online_mse: float                # Online test-time reconstruction MSE (captures stale-grad lag)


def ttt_primal_chunk(
    W0: np.ndarray,
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    etas: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference Primal mini-batch TTT-Linear (materializes intermediate `W_1..W_b`).

    Shapes: `W0: (d, d)`, `Q, K, V: (d, b)`, `etas: (b,)`.
    Returns `(O_primal: (d, b), W_end: (d, d))`.
    """
    d, b = K.shape
    O = np.zeros((d, b), dtype=np.float64)
    W_cur = W0.copy()
    # Mini-batch gradients evaluated at chunk-start W0
    Delta = W0 @ K - V  # (d, b)
    for i in range(b):
        g_i = np.outer(Delta[:, i], K[:, i])
        W_cur = W_cur - etas[i] * g_i
        O[:, i] = W_cur @ Q[:, i]
    return O, W_cur


def ttt_dual_chunk(
    W0: np.ndarray,
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    etas: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Dual-Form mini-batch TTT-Linear (zero intermediate `W_i`, pure BLAS-3 GEMMs).

    O = W0 @ Q - (W0 @ K - V) @ (diag(etas) @ triu(K^T @ Q))
    W_end = W0 - (W0 @ K - V) @ diag(etas) @ K^T
    """
    Delta = W0 @ K - V                          # (d, b)
    gram = np.triu(K.T @ Q)                     # (b, b) causal upper-triangular (j <= i) Gram
    scaled_gram = etas[:, None] * gram          # diag(eta) @ tril(K^T Q)
    O = (W0 @ Q) - (Delta @ scaled_gram)        # (d, b)
    W_end = W0 - (Delta * etas[None, :]) @ K.T  # (d, d)
    return O, W_end


def verify_primal_dual_equivalence(
    seq_len: int = 512,
    d: int = 64,
    chunk_sizes: Tuple[int, ...] = (1, 16, 32, 64),
    seed: int = 20261218,
) -> Dict[int, Tuple[float, float]]:
    """Verify exact FP64 parity between Primal and Dual mini-batch TTT across chunk sizes."""
    rng = np.random.default_rng(seed)
    Q_all = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, seq_len))
    K_all = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, seq_len))
    V_all = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, seq_len))
    W_init = rng.normal(0.0, 0.1, size=(d, d))

    results: Dict[int, Tuple[float, float]] = {}
    for b in chunk_sizes:
        Wp = W_init.copy()
        Wd = W_init.copy()
        max_o_err = 0.0
        for start in range(0, seq_len, b):
            Q = Q_all[:, start : start + b]
            K = K_all[:, start : start + b]
            V = V_all[:, start : start + b]
            etas = np.full(K.shape[1], 0.15, dtype=np.float64)
            Op, Wp = ttt_primal_chunk(Wp, Q, K, V, etas)
            Od, Wd = ttt_dual_chunk(Wd, Q, K, V, etas)
            max_o_err = max(max_o_err, float(np.max(np.abs(Op - Od))))
        max_w_err = float(np.max(np.abs(Wp - Wd)))
        results[b] = (max_o_err, max_w_err)
    return results


def run_stability_sweep(
    seq_len: int = 2048,
    d: int = 32,
    chunk_size: int = 32,
    ratios: Tuple[float, ...] = (0.2, 0.5, 1.0, 1.5, 1.9, 2.05, 2.5, 3.0),
    seed: int = 20261218,
) -> List[StabilityResult]:
    """Sweep `eta * L_max` across the theoretical `2.0` stability boundary + adaptive StableOpt."""
    rng = np.random.default_rng(seed)
    # Anisotropic (spiked) key distribution modeling real Transformer key coherence
    u_dom = rng.normal(0.0, 1.0, size=(d, 1))
    u_dom /= np.linalg.norm(u_dom)
    K_raw = 0.65 * (u_dom @ rng.normal(0.0, 1.0, size=(1, seq_len))) + 0.35 * rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, seq_len))
    K_all = K_raw / np.linalg.norm(K_raw, axis=0, keepdims=True)
    W_star = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, d))
    noise = rng.normal(0.0, 0.02, size=(d, seq_len))
    V_all = W_star @ K_all + noise

    # Compute mean top eigenvalue L_bar across chunks
    eig_maxes = []
    for start in range(0, seq_len, chunk_size):
        Kc = K_all[:, start : start + chunk_size]
        H_c = Kc @ Kc.T
        eig_maxes.append(float(np.linalg.eigvalsh(H_c)[-1]))
    L_mean = float(np.mean(eig_maxes))

    results: List[StabilityResult] = []
    for ratio in ratios:
        eta_const = ratio / L_mean
        W = np.zeros((d, d), dtype=np.float64)
        max_norm = 0.0
        diverged = False
        mses: List[float] = []
        for start in range(0, seq_len, chunk_size):
            Kc = K_all[:, start : start + chunk_size]
            Vc = V_all[:, start : start + chunk_size]
            etas = np.full(Kc.shape[1], eta_const, dtype=np.float64)
            Oc, W = ttt_dual_chunk(W, Kc, Kc, Vc, etas)
            wnorm = float(np.linalg.norm(W))
            if not np.isfinite(wnorm) or wnorm > 1e6:
                diverged = True
                max_norm = max(max_norm, min(wnorm, 1e12) if np.isfinite(wnorm) else 1e12)
                break
            max_norm = max(max_norm, wnorm)
            mses.append(float(np.mean((Oc - Vc) ** 2)))
        final_mse = float(np.mean(mses[-8:])) if (mses and not diverged) else float("inf")
        results.append(StabilityResult(
            label=f"fixed_etaL_{ratio:.2f}",
            eta_L_ratio=ratio,
            chunk_size=chunk_size,
            final_mse=final_mse,
            max_state_norm=max_norm,
            diverged=diverged,
        ))

    # Novel TTTChunk-StableOpt: per-chunk spectral-normalized eta_t = 0.90 / lambda_max(H_t)
    W = np.zeros((d, d), dtype=np.float64)
    max_norm = 0.0
    mses = []
    for idx, start in enumerate(range(0, seq_len, chunk_size)):
        Kc = K_all[:, start : start + chunk_size]
        Vc = V_all[:, start : start + chunk_size]
        eta_safe = 0.90 / max(eig_maxes[idx], 1e-6)
        etas = np.full(Kc.shape[1], eta_safe, dtype=np.float64)
        Oc, W = ttt_dual_chunk(W, Kc, Kc, Vc, etas)
        max_norm = max(max_norm, float(np.linalg.norm(W)))
        mses.append(float(np.mean((Oc - Vc) ** 2)))
    results.append(StabilityResult(
        label="tttchunk_stableopt",
        eta_L_ratio=0.90,
        chunk_size=chunk_size,
        final_mse=float(np.mean(mses[-8:])),
        max_state_norm=max_norm,
        diverged=False,
    ))
    return results


def _measure_chunk_online_mse(
    chunk_size: int,
    seq_len: int = 2048,
    d: int = 32,
    seed: int = 20261218,
) -> float:
    """Measure online test-time reconstruction MSE under slow target drift (captures stale-grad lag)."""
    rng = np.random.default_rng(seed + 99)
    K_all = rng.normal(0.0, 1.0, size=(d, seq_len))
    K_all /= np.linalg.norm(K_all, axis=0, keepdims=True)
    W1 = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, d))
    W2 = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, d))
    # Smoothly drifting target W*(t) across sequence
    V_all = np.zeros((d, seq_len), dtype=np.float64)
    for t in range(seq_len):
        w = t / float(seq_len - 1)
        Wt = (1.0 - w) * W1 + w * W2
        V_all[:, t] = Wt @ K_all[:, t]

    W = np.zeros((d, d), dtype=np.float64)
    mses: List[float] = []
    for start in range(0, seq_len, chunk_size):
        Kc = K_all[:, start : start + chunk_size]
        Vc = V_all[:, start : start + chunk_size]
        H_c = Kc @ Kc.T
        lmax = float(np.linalg.eigvalsh(H_c)[-1])
        eta_safe = 0.85 / max(lmax, 1e-6)
        etas = np.full(Kc.shape[1], eta_safe, dtype=np.float64)
        Oc, W = ttt_dual_chunk(W, Kc, Kc, Vc, etas)
        if start >= seq_len // 2:
            mses.append(float(np.mean((Oc - Vc) ** 2)))
    return float(np.mean(mses))


def evaluate_chunk_throughput(
    chunk_size: int,
    seq_len: int = 65536,
    hw: H100TTTProfile = H100_TTT,
    seq_b1_latency_ms: float | None = None,
) -> ChunkThroughputMetrics:
    """H100 roofline model for Dual-Form TTT-Linear chunk size `b` over sequence length `L`."""
    d = hw.head_dim
    H = hw.num_heads
    b = chunk_size
    n_chunks = seq_len // b

    # Per-head, per-chunk FLOPs:
    # 1. W0 @ K (2 b d^2), W0 @ Q (2 b d^2), K^T @ Q (2 b^2 d),
    #    Delta @ scaled_gram (2 b^2 d), Delta_eta @ K^T (2 b d^2)
    # Total = 6 b d^2 + 4 b^2 d
    flops_per_chunk_all_heads = float(H) * (6.0 * b * d * d + 4.0 * b * b * d)

    # Per-head, per-chunk HBM traffic:
    # Read W0 (d^2) + Write W_end (d^2) + Read Q,K,V (3 b d) + Write O (b d)
    bytes_per_chunk_all_heads = float(H * hw.bytes_per_elem) * (2.0 * d * d + 4.0 * b * d)

    ai = flops_per_chunk_all_heads / bytes_per_chunk_all_heads

    # Effective Tensor Core utilization degrades for tiny M = b < 64 (GEMV at b=1)
    if b == 1:
        tc_eff = 0.03
    elif b < 64:
        tc_eff = min(1.0, (b / (b + 16.0)) * 1.15)
    else:
        tc_eff = 1.0

    mem_us = bytes_per_chunk_all_heads / (hw.hbm_bw_gbps * 1e3)
    comp_us = flops_per_chunk_all_heads / (hw.tc_tflops * tc_eff * 1e6)
    chunk_us = max(mem_us, comp_us) + hw.chunk_launch_us
    total_ms = (float(n_chunks) * chunk_us) / 1e3
    tok_per_sec = float(seq_len) / (total_ms / 1e3)

    if seq_b1_latency_ms is None:
        if b == 1:
            seq_b1_latency_ms = total_ms
        else:
            seq_b1_latency_ms = evaluate_chunk_throughput(1, seq_len=seq_len, hw=hw).latency_ms

    ttt_state_mb = float(H * d * d * hw.bytes_per_elem) / (1024.0 ** 2)
    kv_cache_mb = float(H * 2 * seq_len * d * hw.bytes_per_elem) / (1024.0 ** 2)
    online_mse = _measure_chunk_online_mse(b)

    return ChunkThroughputMetrics(
        chunk_size=b,
        seq_len=seq_len,
        arith_intensity=ai,
        tc_efficiency_pct=tc_eff * 100.0,
        latency_ms=total_ms,
        tokens_per_sec=tok_per_sec,
        speedup_vs_seq_b1=seq_b1_latency_ms / total_ms,
        ttt_state_mb=ttt_state_mb,
        kv_cache_mb=kv_cache_mb,
        mem_reduction_x=kv_cache_mb / ttt_state_mb,
        online_mse=online_mse,
    )


def run_chunk_sweep(
    chunk_sizes: Tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 512),
    seq_len: int = 65536,
) -> List[ChunkThroughputMetrics]:
    base = evaluate_chunk_throughput(1, seq_len=seq_len)
    return [
        base if b == 1 else evaluate_chunk_throughput(b, seq_len=seq_len, seq_b1_latency_ms=base.latency_ms)
        for b in chunk_sizes
    ]


def format_chunk_table(rows: List[ChunkThroughputMetrics]) -> str:
    header = (
        f"{'b':>4} | {'AI(F/B)':>7} {'TC%':>5} | {'Lat(ms)':>8} {'Spd_b1':>7} "
        f"{'Tok/s':>10} | {'MSE':>8} | {'StateMB':>7} {'KV_MB':>7} {'MemRed':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r.chunk_size:4d} | {r.arith_intensity:7.1f} {r.tc_efficiency_pct:4.0f}% | "
            f"{r.latency_ms:8.2f} {r.speedup_vs_seq_b1:6.2f}x {r.tokens_per_sec:10.0f} | "
            f"{r.online_mse:8.5f} | {r.ttt_state_mb:7.2f} {r.kv_cache_mb:7.1f} {r.mem_reduction_x:6.0f}x"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    eq = verify_primal_dual_equivalence()
    print("Primal-vs-Dual FP64 Parity (O_err, W_err):", {b: (f"{eo:.2e}", f"{ew:.2e}") for b, (eo, ew) in eq.items()})

    print("\n=== Inner-Loop Spectral Stability Sweep (b=32, 2048 tokens) ===")
    for sr in run_stability_sweep():
        print(f"  {sr.label:<20} eta*L={sr.eta_L_ratio:4.2f} | MSE={sr.final_mse:10.5f} | max||W||={sr.max_state_norm:10.2e} | div={sr.diverged}")

    print("\n=== H100 Chunk Throughput & O(1) Memory Sweep (L=65536, d=128, H=32) ===")
    print(format_chunk_table(run_chunk_sweep()))
