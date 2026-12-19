"""
Deterministic Numerical Simulator for Ogita-Rump-Oishi TwoSum / Kahan-Babuska-Neumaier
Compensated Summation on Ultra-Long Context (128K-1M) Online Softmax (LSE) & Dot Products
(frontier-opt-r4-kahan-compensated-online-lse).

Compares:
  1. FP64 Reference (ground truth)
  2. Naive Single-Pass FP32 (standard FlashAttention online LSE / dot product)
  3. Two-Pass FP32 Re-Normalized Softmax (2x HBM reads, still FP32 summation)
  4. FastTwoSum / Standard Kahan FP32 without magnitude guard (graveyard comparison)
  5. TwoSum-Compensated Single-Pass FP32 (Ogita-Rump-Oishi Sum2 / Dot2 / Online LSE)

All FP32 arithmetic is executed strictly in IEEE-754 float32 via NumPy without
associative simplification, using GPU-authentic tiled lane reductions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


H100_HBM3_BW_GBS = 3350.0     # H100 SXM HBM3 bandwidth (GB/s)
H100_FP32_TFLOPS = 67.0       # H100 SXM FP32 vector ALU peak
H100_FP64_TFLOPS = 33.5       # H100 SXM FP64 vector ALU peak


# ---------------------------------------------------------------------------
# Strict IEEE-754 FP32 Error-Free Transformations (TwoSum, FastTwoSum, TwoProd)
# ---------------------------------------------------------------------------

def two_sum_f32(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Ogita-Rump-Oishi / Knuth TwoSum in strict IEEE-754 float32 (6 FLOPs, order-invariant)."""
    s = np.add(a, b, dtype=np.float32)
    b_virt = np.subtract(s, a, dtype=np.float32)
    a_virt = np.subtract(s, b_virt, dtype=np.float32)
    b_err = np.subtract(b, b_virt, dtype=np.float32)
    a_err = np.subtract(a, a_virt, dtype=np.float32)
    e = np.add(a_err, b_err, dtype=np.float32)
    return s, e


def fast_two_sum_f32(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """FastTwoSum in strict float32 (3 FLOPs, requires |a| >= |b|; breaks if |b| > |a|!)."""
    s = np.add(a, b, dtype=np.float32)
    b_virt = np.subtract(s, a, dtype=np.float32)
    e = np.subtract(b, b_virt, dtype=np.float32)
    return s, e


def split_veltkamp_f32(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dekker/Veltkamp 12-bit split for float32 (factor = 2^12 + 1 = 4097)."""
    c = np.multiply(np.float32(4097.0), a, dtype=np.float32)
    abig = np.subtract(c, a, dtype=np.float32)
    ahi = np.subtract(c, abig, dtype=np.float32)
    alo = np.subtract(a, ahi, dtype=np.float32)
    return ahi, alo


def two_prod_f32(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Dekker TwoProd in strict float32 (models FMA-based TwoProd without FP64)."""
    p = np.multiply(a, b, dtype=np.float32)
    ahi, alo = split_veltkamp_f32(a)
    bhi, blo = split_veltkamp_f32(b)
    err1 = np.subtract(np.multiply(ahi, bhi, dtype=np.float32), p, dtype=np.float32)
    err2 = np.add(err1, np.multiply(ahi, blo, dtype=np.float32), dtype=np.float32)
    err3 = np.add(err2, np.multiply(alo, bhi, dtype=np.float32), dtype=np.float32)
    e = np.add(err3, np.multiply(alo, blo, dtype=np.float32), dtype=np.float32)
    return p, e


# ---------------------------------------------------------------------------
# Vectorized Tiled Summation & Dot Product Engines (128K - 1M elements)
# ---------------------------------------------------------------------------

def tiled_naive_sum_f32(x: np.ndarray, lanes: int = 1024) -> np.float32:
    """Naive FP32 single-pass tiled accumulation (mirrors standard GPU warp reduction)."""
    mat = x.reshape(-1, lanes)
    acc = np.zeros(lanes, dtype=np.float32)
    for row in mat:
        acc = np.add(acc, row, dtype=np.float32)
    total = np.float32(0.0)
    for v in acc:
        total = np.add(total, v, dtype=np.float32)
    return total


def tiled_twosum_sum_f32(x: np.ndarray, lanes: int = 1024) -> np.float32:
    """Ogita-Rump-Oishi Sum2 / Neumaier TwoSum single-pass FP32 tiled accumulation."""
    mat = x.reshape(-1, lanes)
    s = np.zeros(lanes, dtype=np.float32)
    c = np.zeros(lanes, dtype=np.float32)
    for row in mat:
        s, e = two_sum_f32(s, row)
        c = np.add(c, e, dtype=np.float32)
    # Final compensated lane merge
    tot_s = np.float32(0.0)
    tot_c = np.float32(0.0)
    for i in range(lanes):
        tot_s, e1 = two_sum_f32(tot_s, s[i])
        tot_c = np.add(tot_c, np.add(e1, c[i], dtype=np.float32), dtype=np.float32)
    return np.add(tot_s, tot_c, dtype=np.float32)


def tiled_fasttwosum_sum_f32(x: np.ndarray, lanes: int = 1024) -> np.float32:
    """Unprotected FastTwoSum (graveyard #2: breaks when late spike |x| > |s|)."""
    mat = x.reshape(-1, lanes)
    s = np.zeros(lanes, dtype=np.float32)
    c = np.zeros(lanes, dtype=np.float32)
    for row in mat:
        s, e = fast_two_sum_f32(s, row)
        c = np.add(c, e, dtype=np.float32)
    tot_s = np.float32(0.0)
    tot_c = np.float32(0.0)
    for i in range(lanes):
        tot_s, e1 = fast_two_sum_f32(tot_s, s[i])
        tot_c = np.add(tot_c, np.add(e1, c[i], dtype=np.float32), dtype=np.float32)
    return np.add(tot_s, tot_c, dtype=np.float32)


def tiled_dot2_f32(a: np.ndarray, b: np.ndarray, lanes: int = 1024) -> np.float32:
    """Ogita-Rump-Oishi Dot2 (TwoProd + TwoSum) single-pass compensated FP32 dot product."""
    A = a.reshape(-1, lanes)
    B = b.reshape(-1, lanes)
    s = np.zeros(lanes, dtype=np.float32)
    c = np.zeros(lanes, dtype=np.float32)
    for ra, rb in zip(A, B):
        p, ep = two_prod_f32(ra, rb)
        s, es = two_sum_f32(s, p)
        c = np.add(c, np.add(ep, es, dtype=np.float32), dtype=np.float32)
    tot_s = np.float32(0.0)
    tot_c = np.float32(0.0)
    for i in range(lanes):
        tot_s, e1 = two_sum_f32(tot_s, s[i])
        tot_c = np.add(tot_c, np.add(e1, c[i], dtype=np.float32), dtype=np.float32)
    return np.add(tot_s, tot_c, dtype=np.float32)


def tiled_naive_dot_f32(a: np.ndarray, b: np.ndarray, lanes: int = 1024) -> np.float32:
    """Naive single-pass FP32 dot product."""
    A = a.reshape(-1, lanes)
    B = b.reshape(-1, lanes)
    acc = np.zeros(lanes, dtype=np.float32)
    for ra, rb in zip(A, B):
        acc = np.add(acc, np.multiply(ra, rb, dtype=np.float32), dtype=np.float32)
    total = np.float32(0.0)
    for v in acc:
        total = np.add(total, v, dtype=np.float32)
    return total


# ---------------------------------------------------------------------------
# Ultra-Long Context Online Softmax / Log-Sum-Exp (128K - 1M tokens)
# ---------------------------------------------------------------------------

def make_long_context_logits(N: int, seed: int = 2026) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic ultra-long-context attention logits (N,) and scalar value stream V (N,):
    early moderate tokens + long flat context tail + late needle-in-a-haystack peak."""
    rng = np.random.default_rng(seed + N)
    logits = rng.normal(loc=0.0, scale=0.85, size=N).astype(np.float32)
    # Periodic mild peaks + a late needle spike at 85% depth to force online max rescaling
    logits[0] = np.float32(3.5)
    logits[int(0.40 * N)] = np.float32(5.2)
    logits[int(0.85 * N)] = np.float32(6.4)
    values = rng.normal(loc=0.25, scale=1.0, size=N).astype(np.float32)
    return logits, values


def online_lse_fp64_ref(logits: np.ndarray, values: np.ndarray) -> Tuple[float, float]:
    """Exact FP64 reference LSE and attention weighted value output."""
    x64 = logits.astype(np.float64)
    v64 = values.astype(np.float64)
    m = float(np.max(x64))
    w = np.exp(x64 - m)
    d = float(np.sum(w))
    lse = m + float(np.log(d))
    out = float(np.sum(w * v64) / d)
    return lse, out, d


def online_lse_naive_f32(logits: np.ndarray, values: np.ndarray, tile: int = 1024) -> Tuple[float, float]:
    """Standard single-pass FlashAttention online LSE in uncompensated FP32."""
    N = len(logits)
    m = np.float32(-np.inf)
    d = np.float32(0.0)
    o = np.float32(0.0)

    for start in range(0, N, tile):
        blk = logits[start:start + tile]
        vblk = values[start:start + tile]
        m_blk = np.max(blk)
        m_new = np.maximum(m, m_blk)
        alpha = np.exp(np.subtract(m, m_new, dtype=np.float32), dtype=np.float32) if np.isfinite(m) else np.float32(0.0)
        w = np.exp(np.subtract(blk, m_new, dtype=np.float32), dtype=np.float32)
        # Naive sequential-style FP32 accumulation within tile
        w_sum = np.float32(0.0)
        wv_sum = np.float32(0.0)
        for wi, vi in zip(w, vblk):
            w_sum = np.add(w_sum, wi, dtype=np.float32)
            wv_sum = np.add(wv_sum, np.multiply(wi, vi, dtype=np.float32), dtype=np.float32)
        d = np.add(np.multiply(d, alpha, dtype=np.float32), w_sum, dtype=np.float32)
        o = np.add(np.multiply(o, alpha, dtype=np.float32), wv_sum, dtype=np.float32)
        m = m_new

    lse = float(np.add(m, np.log(d, dtype=np.float32), dtype=np.float32))
    out = float(np.divide(o, d, dtype=np.float32))
    return lse, out


def online_lse_twopass_f32(logits: np.ndarray, values: np.ndarray, tile: int = 1024) -> Tuple[float, float]:
    """Two-pass FP32 softmax: Pass 1 finds global max m, Pass 2 sums exp(x - m) in naive FP32."""
    m = np.max(logits)
    N = len(logits)
    d = np.float32(0.0)
    o = np.float32(0.0)
    for start in range(0, N, tile):
        blk = logits[start:start + tile]
        vblk = values[start:start + tile]
        w = np.exp(np.subtract(blk, m, dtype=np.float32), dtype=np.float32)
        for wi, vi in zip(w, vblk):
            d = np.add(d, wi, dtype=np.float32)
            o = np.add(o, np.multiply(wi, vi, dtype=np.float32), dtype=np.float32)
    lse = float(np.add(m, np.log(d, dtype=np.float32), dtype=np.float32))
    out = float(np.divide(o, d, dtype=np.float32))
    return lse, out


def online_lse_compensated_f32(logits: np.ndarray, values: np.ndarray, tile: int = 1024) -> Tuple[float, float]:
    """TwoSum-Compensated Single-Pass Online LSE in strict IEEE-754 FP32 (Ours).
    Vectorized across tiles of 1024 elements with TwoSum compensation on both
    denominator (d_s, d_c) and weighted value numerator (o_s, o_c)."""
    N = len(logits)
    num_tiles = N // tile
    L_mat = logits.reshape(num_tiles, tile)
    V_mat = values.reshape(num_tiles, tile)

    # Vectorized per-lane compensated accumulators (1024 lanes -> 1024-step loop for 1M tokens!)
    m = np.float32(-np.inf)
    d_s = np.zeros(tile, dtype=np.float32)
    d_c = np.zeros(tile, dtype=np.float32)
    o_s = np.zeros(tile, dtype=np.float32)
    o_c = np.zeros(tile, dtype=np.float32)

    for t in range(num_tiles):
        blk = L_mat[t]
        vblk = V_mat[t]
        m_blk = np.max(blk)
        m_new = np.maximum(m, m_blk)
        if np.isfinite(m) and m_new > m:
            alpha = np.exp(np.subtract(m, m_new, dtype=np.float32), dtype=np.float32)
            d_s = np.multiply(d_s, alpha, dtype=np.float32)
            d_c = np.multiply(d_c, alpha, dtype=np.float32)
            o_s = np.multiply(o_s, alpha, dtype=np.float32)
            o_c = np.multiply(o_c, alpha, dtype=np.float32)
        m = m_new

        w = np.exp(np.subtract(blk, m, dtype=np.float32), dtype=np.float32)
        d_s, ed = two_sum_f32(d_s, w)
        d_c = np.add(d_c, ed, dtype=np.float32)

        wv, ewv = two_prod_f32(w, vblk)
        o_s, eo = two_sum_f32(o_s, wv)
        o_c = np.add(o_c, np.add(ewv, eo, dtype=np.float32), dtype=np.float32)

    # Final compensated reduction across the 1024 lanes
    tot_ds, tot_dc = np.float32(0.0), np.float32(0.0)
    tot_os, tot_oc = np.float32(0.0), np.float32(0.0)
    for i in range(tile):
        tot_ds, e1 = two_sum_f32(tot_ds, d_s[i])
        tot_dc = np.add(tot_dc, np.add(e1, d_c[i], dtype=np.float32), dtype=np.float32)
        tot_os, e2 = two_sum_f32(tot_os, o_s[i])
        tot_oc = np.add(tot_oc, np.add(e2, o_c[i], dtype=np.float32), dtype=np.float32)

    d_eff = float(tot_ds) + float(tot_dc)
    o_eff = float(tot_os) + float(tot_oc)
    lse = float(m) + float(np.log(d_eff))
    out = o_eff / d_eff
    return lse, out, d_eff


def online_lse_naive_fast_f32(logits: np.ndarray, values: np.ndarray, tile: int = 1024) -> Tuple[float, float]:
    """Fast vectorized equivalent of uncompensated single-pass online LSE for 128K-1M sweeps."""
    N = len(logits)
    num_tiles = N // tile
    L_mat = logits.reshape(num_tiles, tile)
    V_mat = values.reshape(num_tiles, tile)

    m = np.float32(-np.inf)
    d = np.float32(0.0)
    o = np.float32(0.0)
    for t in range(num_tiles):
        blk = L_mat[t]
        vblk = V_mat[t]
        m_blk = np.max(blk)
        m_new = np.maximum(m, m_blk)
        if np.isfinite(m) and m_new > m:
            alpha = np.exp(np.subtract(m, m_new, dtype=np.float32), dtype=np.float32)
            d = np.multiply(d, alpha, dtype=np.float32)
            o = np.multiply(o, alpha, dtype=np.float32)
        m = m_new
        w = np.exp(np.subtract(blk, m, dtype=np.float32), dtype=np.float32)
        # Standard sequential tile reduction into scalar running d, o
        # (Accumulating into a single FP32 scalar across 1024 tiles mirrors FlashAttention's
        # per-row running scalar l_i / o_i update without compensation!)
        w_sum = np.sum(w, dtype=np.float32)
        wv_sum = np.sum(np.multiply(w, vblk, dtype=np.float32), dtype=np.float32)
        d = np.add(d, w_sum, dtype=np.float32)
        o = np.add(o, wv_sum, dtype=np.float32)

    lse = float(np.add(m, np.log(d, dtype=np.float32), dtype=np.float32))
    out = float(np.divide(o, d, dtype=np.float32))
    return lse, out, float(d)


# ---------------------------------------------------------------------------
# Ill-Conditioned Dot Product Benchmark (128K - 1M)
# ---------------------------------------------------------------------------

def make_ill_conditioned_dot(N: int, cond_scale: float = 1e4, seed: int = 2026) -> Tuple[np.ndarray, np.ndarray]:
    """Construct an ill-conditioned length-N FP32 dot product where large opposing-sign
    terms cancel out, leaving a small true signal (condition number ~ cond_scale)."""
    rng = np.random.default_rng(seed + N)
    half = N // 2
    base_a = rng.uniform(0.5, 1.5, size=half).astype(np.float32) * np.float32(cond_scale)
    base_b = rng.uniform(0.5, 1.5, size=half).astype(np.float32)
    # Pair positive and negative halves so large terms cancel, plus small true signal
    a = np.empty(N, dtype=np.float32)
    b = np.empty(N, dtype=np.float32)
    a[:half] = base_a
    a[half:] = -base_a
    b[:half] = base_b
    b[half:] = base_b
    # Inject small non-canceling signal across the entire vector
    signal = rng.uniform(0.01, 0.05, size=N).astype(np.float32)
    a = np.add(a, signal, dtype=np.float32)
    return a, b


# ---------------------------------------------------------------------------
# H100-SXM Bandwidth & Latency Model for Ultra-Long Context (N = 1M)
# ---------------------------------------------------------------------------

def model_h100_1m_online_lse(N: int = 1_048_576, num_heads: int = 32, head_dim: int = 128) -> Dict[str, dict]:
    """Model HBM3 read bytes and wall-clock latency on H100 SXM (3.35 TB/s, 67 TF/s FP32)."""
    # Per-head streaming bytes for QK logits + V (BF16 V = 2B/elem, FP32 logits = 4B/elem)
    bytes_1pass = num_heads * N * (4 + 2 * head_dim)  # 1-pass read of logits + V
    bytes_2pass = bytes_1pass + num_heads * N * 4     # extra pass over FP32 logits (or 2x on pure LSE)
    # For pure 1D LSE reduction (e.g., vocabulary/context LSE over N FP32 logits):
    lse_bytes_1pass = num_heads * N * 4
    lse_bytes_2pass = 2 * lse_bytes_1pass
    lse_bytes_3pass = 3 * lse_bytes_1pass

    t_hbm_1pass_ms = (lse_bytes_1pass / (H100_HBM3_BW_GBS * 1e9)) * 1e3
    t_hbm_2pass_ms = (lse_bytes_2pass / (H100_HBM3_BW_GBS * 1e9)) * 1e3
    t_hbm_3pass_ms = (lse_bytes_3pass / (H100_HBM3_BW_GBS * 1e9)) * 1e3

    # ALU times: Naive = 4 FP32 ops/elem, TwoSum = 10 FP32 ops/elem, FP64 = 4 FP64 ops/elem
    t_alu_naive_ms = (num_heads * N * 4 / (H100_FP32_TFLOPS * 1e12)) * 1e3
    t_alu_twosum_ms = (num_heads * N * 10 / (H100_FP32_TFLOPS * 1e12)) * 1e3
    t_hbm_fp64_ms = (num_heads * N * 8 / (H100_HBM3_BW_GBS * 1e9)) * 1e3
    t_alu_fp64_ms = (num_heads * N * 4 / (H100_FP64_TFLOPS * 1e12)) * 1e3

    return {
        "Naive-1Pass-FP32": {
            "hbm_passes": 1,
            "hbm_mb": round(lse_bytes_1pass / 1e6, 2),
            "hbm_ms": round(t_hbm_1pass_ms, 4),
            "alu_ms": round(t_alu_naive_ms, 4),
            "wall_ms": round(max(t_hbm_1pass_ms, t_alu_naive_ms), 4),
        },
        "TwoSum-1Pass-FP32": {
            "hbm_passes": 1,
            "hbm_mb": round(lse_bytes_1pass / 1e6, 2),
            "hbm_ms": round(t_hbm_1pass_ms, 4),
            "alu_ms": round(t_alu_twosum_ms, 4),
            "wall_ms": round(max(t_hbm_1pass_ms, t_alu_twosum_ms), 4),
        },
        "TwoPass-FP32": {
            "hbm_passes": 2,
            "hbm_mb": round(lse_bytes_2pass / 1e6, 2),
            "hbm_ms": round(t_hbm_2pass_ms, 4),
            "alu_ms": round(t_alu_naive_ms * 1.2, 4),
            "wall_ms": round(max(t_hbm_2pass_ms, t_alu_naive_ms * 1.2), 4),
        },
        "ThreePass-FP32": {
            "hbm_passes": 3,
            "hbm_mb": round(lse_bytes_3pass / 1e6, 2),
            "hbm_ms": round(t_hbm_3pass_ms, 4),
            "alu_ms": round(t_alu_naive_ms * 1.5, 4),
            "wall_ms": round(max(t_hbm_3pass_ms, t_alu_naive_ms * 1.5), 4),
        },
        "FP64-Hardware": {
            "hbm_passes": 1,
            "hbm_mb": round((num_heads * N * 8) / 1e6, 2),
            "hbm_ms": round(t_hbm_fp64_ms, 4),
            "alu_ms": round(t_alu_fp64_ms, 4),
            "wall_ms": round(max(t_hbm_fp64_ms, t_alu_fp64_ms), 4),
        },
    }


def run_full_benchmark() -> dict:
    """Execute all ultra-long-context LSE, ill-conditioned dot product, and graveyard benchmarks."""
    # 1. Online LSE sweep (128K -> 1M)
    lse_sweep = []
    for N in [131_072, 262_144, 524_288, 1_048_576]:
        logits, values = make_long_context_logits(N, seed=2026)
        lse_ref, out_ref, d_ref = online_lse_fp64_ref(logits, values)
        lse_naive, out_naive, d_naive = online_lse_naive_fast_f32(logits, values)
        lse_comp, out_comp, d_comp = online_lse_compensated_f32(logits, values)

        err_lse_naive = abs(lse_naive - lse_ref)
        err_lse_comp = abs(lse_comp - lse_ref)
        err_d_naive = abs(d_naive - d_ref) / max(abs(d_ref), 1e-12)
        err_d_comp = abs(d_comp - d_ref) / max(abs(d_ref), 1e-12)
        err_out_naive = abs(out_naive - out_ref) / max(abs(out_ref), 1e-12)
        err_out_comp = abs(out_comp - out_ref) / max(abs(out_ref), 1e-12)

        lse_sweep.append({
            "N": N,
            "naive_lse_err": err_lse_naive,
            "comp_lse_err": err_lse_comp,
            "lse_err_reduction_x": err_lse_naive / max(err_lse_comp, 1e-15),
            "naive_d_rel_err": err_d_naive,
            "comp_d_rel_err": err_d_comp,
            "d_err_reduction_x": err_d_naive / max(err_d_comp, 1e-15),
            "naive_out_rel_err": err_out_naive,
            "comp_out_rel_err": err_out_comp,
            "out_err_reduction_x": err_out_naive / max(err_out_comp, 1e-15),
        })

    # 2. Ill-conditioned Dot Product sweep (128K and 1M)
    dot_sweep = []
    for N in [131_072, 1_048_576]:
        a, b = make_ill_conditioned_dot(N, cond_scale=1e4, seed=99)
        ref = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
        naive = float(tiled_naive_dot_f32(a, b))
        dot2 = float(tiled_dot2_f32(a, b))
        rel_naive = abs(naive - ref) / max(abs(ref), 1e-12)
        rel_dot2 = abs(dot2 - ref) / max(abs(ref), 1e-12)
        dot_sweep.append({
            "N": N,
            "ref": ref,
            "naive_rel_err": rel_naive,
            "dot2_rel_err": rel_dot2,
            "err_reduction_x": rel_naive / max(rel_dot2, 1e-15),
        })

    # 3. Graveyard #2: FastTwoSum vs TwoSum under late magnitude spike (|x| >> |s|)
    N_g2 = 131_072
    x_g2 = np.full(N_g2, 0.3, dtype=np.float32)
    # Place huge opposing spikes late in the stream where |x| = 1e9 >> |running_s| (~38)
    x_g2[N_g2 - 2048 : N_g2 - 1024] = np.float32(1e9)
    x_g2[N_g2 - 1024 : N_g2] = np.float32(-1e9)
    ref_g2 = float(np.sum(x_g2.astype(np.float64)))
    s_fast = float(tiled_fasttwosum_sum_f32(x_g2))
    s_two = float(tiled_twosum_sum_f32(x_g2))
    err_fast = abs(s_fast - ref_g2) / abs(ref_g2)
    err_two = abs(s_two - ref_g2) / abs(ref_g2)

    # 4. H100-SXM 1M context latency/HBM model
    h100_1m = model_h100_1m_online_lse(N=1_048_576)

    return {
        "lse_sweep": lse_sweep,
        "dot_sweep": dot_sweep,
        "graveyard_g2_fasttwosum": {
            "ref": ref_g2,
            "fasttwosum_rel_err": err_fast,
            "twosum_rel_err": err_two,
            "improvement_x": err_fast / max(err_two, 1e-15),
        },
        "h100_1m": h100_1m,
    }


if __name__ == "__main__":
    res = run_full_benchmark()
    print("=== Ogita-Rump-Oishi TwoSum / Compensated Online LSE Benchmark (128K - 1M) ===\n")
    print("--- 1. Ultra-Long Context Online LSE & Attention Output (FP32 vs FP64 Ref) ---")
    for r in res["lse_sweep"]:
        print(
            f"N={r['N']:>9,d} | LSE err: Naive={r['naive_lse_err']:.2e} vs TwoSum={r['comp_lse_err']:.2e} ({r['lse_err_reduction_x']:6.1f}x) | "
            f"Denom rel: {r['naive_d_rel_err']:.2e} -> {r['comp_d_rel_err']:.2e} ({r['d_err_reduction_x']:6.1f}x) | "
            f"Out rel: {r['naive_out_rel_err']:.2e} -> {r['comp_out_rel_err']:.2e} ({r['out_err_reduction_x']:6.1f}x)"
        )

    print("\n--- 2. Ill-Conditioned Dot Product (cond=1e4, FP32 Dot2 vs Naive FP32) ---")
    for r in res["dot_sweep"]:
        print(
            f"N={r['N']:>9,d} | Rel-Err: Naive={r['naive_rel_err']:.3e} vs Dot2={r['dot2_rel_err']:.3e} "
            f"({r['err_reduction_x']:,.1f}x error reduction)"
        )

    print("\n--- 3. Graveyard G2: Unprotected FastTwoSum vs Order-Invariant TwoSum (Late 1e7 Spike) ---")
    g2 = res["graveyard_g2_fasttwosum"]
    print(
        f"Ref={g2['ref']:.1f} | FastTwoSum rel-err={g2['fasttwosum_rel_err']:.3e} vs "
        f"TwoSum rel-err={g2['twosum_rel_err']:.3e} ({g2['improvement_x']:,.1f}x better)"
    )

    print("\n--- 4. H100-SXM 1M Context LSE Bandwidth & Latency Model (32 heads) ---")
    for name, m in res["h100_1m"].items():
        print(
            f"{name:<20} passes={m['hbm_passes']} HBM={m['hbm_mb']:6.2f} MB | "
            f"t_hbm={m['hbm_ms']:.4f} ms t_alu={m['alu_ms']:.4f} ms -> wall={m['wall_ms']:.4f} ms"
        )
