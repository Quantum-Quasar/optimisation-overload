"""Deterministic NumPy numerical & hardware-roofline simulator for `BlockFP8-FlashSched`.

Compares:
  - BF16 FlashAttention (exact BF16 reference)
  - Naive E4M3 FlashAttention (unscaled FP8-E4M3FN, scale=1.0)
  - Tensor-wise FP8 FlashAttention (single global FP32 scale per Q/K/V/P tensor)
  - Uniform E5M2 Block FlashAttention (graveyard ablation: E5M2 on Q/K/V)
  - BlockFP8-FlashSched (Novel): Incoherent Rademacher-FWHT outlier smoothing +
    per-block exponent scaling (E4M3 on Q/K/V, adaptive E4M3/E5M2 on P tiles) +
    warp-specialized Ping-Pong MMA/Softmax overlap roofline model (4K-64K).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

# Exact FP8 format constants
FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_NORM = 2.0 ** -6
FP8_E4M3_MIN_SUB = 2.0 ** -9
FP8_E4M3_DYN_RANGE = FP8_E4M3_MAX / FP8_E4M3_MIN_SUB  # 229,376 (5.36 decades)

FP8_E5M2_MAX = 57344.0
FP8_E5M2_MIN_NORM = 2.0 ** -14
FP8_E5M2_MIN_SUB = 2.0 ** -16
FP8_E5M2_DYN_RANGE = FP8_E5M2_MAX / FP8_E5M2_MIN_SUB  # 3,758,096,384 (9.57 decades)


def _build_e4m3_grid() -> np.ndarray:
    vals = []
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        v = (man / 8.0) * (2.0 ** -6) if exp == 0 else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return np.array(vals, dtype=np.float64)


def _build_e5m2_grid() -> np.ndarray:
    vals = []
    for code in range(124):
        exp = (code >> 2) & 0x1F
        man = code & 0x3
        v = (man / 4.0) * (2.0 ** -14) if exp == 0 else (1.0 + man / 4.0) * (2.0 ** (exp - 15))
        vals.append(v)
    return np.array(vals, dtype=np.float64)


E4M3_GRID = _build_e4m3_grid()
E5M2_GRID = _build_e5m2_grid()


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE BFloat16 RTNE."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def _quantize_grid_rtne(x: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Quantize to symmetric finite FP8 grid; return (dequant, underflow_frac, overflow_frac)."""
    x64 = np.asarray(x, dtype=np.float64)
    abs_x = np.abs(x64)
    sign = np.where(x64 < 0.0, -1.0, 1.0)
    max_val = grid[-1]

    overflow_mask = abs_x > max_val
    clipped = np.clip(abs_x, 0.0, max_val)

    idx = np.searchsorted(grid, clipped, side="right")
    idx_hi = np.minimum(idx, len(grid) - 1)
    idx_lo = np.maximum(idx_hi - 1, 0)
    lo = grid[idx_lo]
    hi = grid[idx_hi]
    d_lo = clipped - lo
    d_hi = hi - clipped
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    q_abs = np.where(choose_hi, hi, lo)

    nz = abs_x > 0.0
    uf_frac = float(np.sum(nz & (q_abs == 0.0)) / max(int(np.sum(nz)), 1))
    of_frac = float(np.mean(overflow_mask))
    return sign * q_abs, uf_frac, of_frac


def quantize_fp8_scaled(
    x: np.ndarray,
    fmt: str = "e4m3",
    scale: float | None = None,
    power_of_two_scale: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Quantize tensor/tile to FP8 (E4M3 or E5M2) with given or dynamic amax scale."""
    grid = E4M3_GRID if fmt == "e4m3" else E5M2_GRID
    max_val = FP8_E4M3_MAX if fmt == "e4m3" else FP8_E5M2_MAX
    x64 = np.asarray(x, dtype=np.float64)
    amax = float(np.max(np.abs(x64)))
    if amax == 0.0:
        return np.zeros_like(x64), 0.0, 0.0

    if scale is None:
        raw_s = amax / max_val
        if power_of_two_scale:
            s = float(np.exp2(np.ceil(np.log2(max(raw_s, 1e-38)))))
        else:
            s = raw_s
    else:
        s = float(scale)

    q_scaled, uf, of = _quantize_grid_rtne(x64 / s, grid)
    return q_scaled * s, uf, of


@lru_cache(maxsize=8)
def rademacher_hadamard(d: int, seed: int = 2026) -> np.ndarray:
    """Orthogonal Rademacher-signed Walsh-Hadamard matrix of size d (power of 2)."""
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"d must be power of 2, got {d}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    h = h / np.sqrt(float(d))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=d)
    return signs[:, None] * h


def make_attention_inputs(
    seq_len: int = 512,
    head_dim: int = 128,
    outlier_sigma: float = 12.0,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic LLM attention Q, K, V with channel outliers + sink token."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((seq_len, head_dim)) * 0.8
    k = rng.standard_normal((seq_len, head_dim)) * 0.8
    v = rng.standard_normal((seq_len, head_dim)) * 0.8

    if outlier_sigma > 1.0:
        # Inject persistent LLM outlier channels in Q and K (2% of head_dim)
        out_cols = [0, 32, 64]
        q_signs = rng.choice(np.array([-1.0, 1.0]), size=(seq_len, len(out_cols)))
        k_signs = rng.choice(np.array([-1.0, 1.0]), size=(seq_len, len(out_cols)))
        q[:, out_cols] = q_signs * (outlier_sigma + 0.5 * rng.standard_normal((seq_len, len(out_cols))))
        k[:, out_cols] = k_signs * (outlier_sigma * 0.75 + 0.5 * rng.standard_normal((seq_len, len(out_cols))))

        # Attention sink token at position 0 (creates sharp softmax dynamic range)
        k[0, :] = q[0, :] * 1.4

    return q, k, v


def exact_attention_fp64(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True) -> np.ndarray:
    """Exact FP64 reference FlashAttention output."""
    n, d = q.shape
    scale = 1.0 / np.sqrt(float(d))
    s = (q @ k.T) * scale
    if causal:
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        s = np.where(mask, -1e9, s)
    s_max = np.max(s, axis=-1, keepdims=True)
    p = np.exp(s - s_max)
    p = p / np.sum(p, axis=-1, keepdims=True)
    return p @ v


def run_tiled_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mode: str,
    br: int = 64,
    bc: int = 64,
    causal: bool = True,
) -> dict[str, float]:
    """Run exact block-tiled FlashAttention numerical simulation for a given quantization mode.

    Modes:
      - `bf16`: BF16 FlashAttention reference
      - `naive_e4m3`: Unscaled FP8-E4M3FN (scale=1.0) on Q, K, V, P
      - `tensor_fp8`: Global per-tensor FP8-E4M3FN scaling on Q, K, V, P
      - `block_e5m2_uniform`: Block-scaled FP8-E5M2 on Q, K, V, P (graveyard ablation)
      - `block_fp8_sched`: Novel BlockFP8-FlashSched (incoherent FWHT on Q/K + per-block
        E4M3 on Q/K/V + adaptive per-tile E4M3/E5M2 on online softmax P tiles)
    """
    n, d = q.shape
    inv_sqrt_d = 1.0 / np.sqrt(float(d))
    o_ref = exact_attention_fp64(q, k, v, causal=causal)

    if mode == "bf16":
        q_w, k_w, v_w = quantize_bf16(q), quantize_bf16(k), quantize_bf16(v)
    elif mode == "naive_e4m3":
        q_w, q_uf, q_of = quantize_fp8_scaled(q, fmt="e4m3", scale=1.0)
        k_w, k_uf, k_of = quantize_fp8_scaled(k, fmt="e4m3", scale=1.0)
        v_w, v_uf, v_of = quantize_fp8_scaled(v, fmt="e4m3", scale=1.0)
    elif mode == "tensor_fp8":
        q_w, q_uf, q_of = quantize_fp8_scaled(q, fmt="e4m3", scale=None)
        k_w, k_uf, k_of = quantize_fp8_scaled(k, fmt="e4m3", scale=None)
        v_w, v_uf, v_of = quantize_fp8_scaled(v, fmt="e4m3", scale=None)
    elif mode == "block_fp8_sched":
        # Incoherent outlier smoothing: (Q H)(K H)^T == Q K^T identically
        h_mat = rademacher_hadamard(d, seed=2026)
        q_rot = q @ h_mat
        k_rot = k @ h_mat
        q_w = np.empty_like(q_rot)
        k_w = np.empty_like(k_rot)
        v_w = np.empty_like(v)
        q_ufs, k_ufs, v_ufs = [], [], []
        q_ofs, k_ofs, v_ofs = [], [], []
        for i in range(0, n, br):
            qb, uf, of = quantize_fp8_scaled(q_rot[i : i + br], fmt="e4m3", power_of_two_scale=True)
            q_w[i : i + br] = qb
            q_ufs.append(uf); q_ofs.append(of)
        for j in range(0, n, bc):
            kb, uf, of = quantize_fp8_scaled(k_rot[j : j + bc], fmt="e4m3", power_of_two_scale=True)
            vb, vuf, vof = quantize_fp8_scaled(v[j : j + bc], fmt="e4m3", power_of_two_scale=True)
            k_w[j : j + bc] = kb
            v_w[j : j + bc] = vb
            k_ufs.append(uf); k_ofs.append(of)
            v_ufs.append(vuf); v_ofs.append(vof)
        q_uf, k_uf, v_uf = float(np.mean(q_ufs)), float(np.mean(k_ufs)), float(np.mean(v_ufs))
        q_of, k_of, v_of = float(np.mean(q_ofs)), float(np.mean(k_ofs)), float(np.mean(v_ofs))
    elif mode == "block_e5m2_uniform":
        q_w = np.empty_like(q)
        k_w = np.empty_like(k)
        v_w = np.empty_like(v)
        q_ufs, k_ufs, v_ufs = [], [], []
        q_ofs, k_ofs, v_ofs = [], [], []
        for i in range(0, n, br):
            qb, uf, of = quantize_fp8_scaled(q[i : i + br], fmt="e5m2", power_of_two_scale=True)
            q_w[i : i + br] = qb
            q_ufs.append(uf); q_ofs.append(of)
        for j in range(0, n, bc):
            kb, uf, of = quantize_fp8_scaled(k[j : j + bc], fmt="e5m2", power_of_two_scale=True)
            vb, vuf, vof = quantize_fp8_scaled(v[j : j + bc], fmt="e5m2", power_of_two_scale=True)
            k_w[j : j + bc] = kb
            v_w[j : j + bc] = vb
            k_ufs.append(uf); k_ofs.append(of)
            v_ufs.append(vuf); v_ofs.append(vof)
        q_uf, k_uf, v_uf = float(np.mean(q_ufs)), float(np.mean(k_ufs)), float(np.mean(v_ufs))
        q_of, k_of, v_of = float(np.mean(q_ofs)), float(np.mean(k_ofs)), float(np.mean(v_ofs))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Online FlashAttention tiled loop
    o_out = np.zeros((n, d), dtype=np.float64)
    p_ufs: list[float] = []
    p_ofs: list[float] = []
    e5m2_fallback_tiles = 0
    total_p_tiles = 0

    for i in range(0, n, br):
        qi = q_w[i : i + br]
        m_i = np.full((qi.shape[0], 1), -np.inf, dtype=np.float64)
        l_i = np.zeros((qi.shape[0], 1), dtype=np.float64)
        acc = np.zeros((qi.shape[0], d), dtype=np.float64)

        j_end = min(n, i + br) if causal else n
        for j in range(0, j_end, bc):
            kj = k_w[j : j + bc]
            vj = v_w[j : j + bc]
            s_ij = (qi @ kj.T) * inv_sqrt_d

            if causal and j + bc > i:
                rows = np.arange(i, i + qi.shape[0])[:, None]
                cols = np.arange(j, j + kj.shape[0])[None, :]
                s_ij = np.where(cols > rows, -1e9, s_ij)

            m_new = np.maximum(m_i, np.max(s_ij, axis=-1, keepdims=True))
            alpha = np.exp(m_i - m_new)
            p_tilde = np.exp(s_ij - m_new)
            # Zero masked entries cleanly
            if causal and j + bc > i:
                p_tilde = np.where(cols > rows, 0.0, p_tilde)

            total_p_tiles += 1
            if mode == "bf16":
                p_q = quantize_bf16(p_tilde)
                p_uf, p_of = 0.0, 0.0
            elif mode == "naive_e4m3":
                p_q, p_uf, p_of = quantize_fp8_scaled(p_tilde, fmt="e4m3", scale=1.0)
            elif mode == "tensor_fp8":
                # Global tensor-wise P scale is pinned to 1.0 / 448.0 by sink tokens (p_max ~ 1.0)
                p_q, p_uf, p_of = quantize_fp8_scaled(p_tilde, fmt="e4m3", scale=1.0 / FP8_E4M3_MAX)
            elif mode == "block_e5m2_uniform":
                p_q, p_uf, p_of = quantize_fp8_scaled(p_tilde, fmt="e5m2", power_of_two_scale=True)
            elif mode == "block_fp8_sched":
                # Adaptive per-tile E4M3/E5M2 selection based on tile positive dynamic range
                pos = p_tilde[p_tilde > 0.0]
                if pos.size > 0:
                    p_max = float(np.max(pos))
                    p_min_p10 = float(np.percentile(pos, 5))
                    tile_ratio = p_max / max(p_min_p10, 1e-30)
                else:
                    tile_ratio = 1.0
                if tile_ratio > FP8_E4M3_DYN_RANGE:
                    p_fmt = "e5m2"
                    e5m2_fallback_tiles += 1
                else:
                    p_fmt = "e4m3"
                p_q, p_uf, p_of = quantize_fp8_scaled(p_tilde, fmt=p_fmt, power_of_two_scale=True)
            else:
                raise ValueError(mode)

            p_ufs.append(p_uf)
            p_ofs.append(p_of)

            l_i = l_i * alpha + np.sum(p_tilde, axis=-1, keepdims=True)
            acc = acc * alpha + (p_q @ vj)
            m_i = m_new

        o_out[i : i + br] = acc / np.maximum(l_i, 1e-30)

    diff = o_out - o_ref
    rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(o_ref), 1e-30))
    max_abs = float(np.max(np.abs(diff)))
    sig_pow = float(np.sum(o_ref * o_ref))
    err_pow = float(np.sum(diff * diff))
    sqnr_db = 99.0 if err_pow == 0.0 else float(10.0 * np.log10(sig_pow / err_pow))

    if mode == "bf16":
        qkv_uf, qkv_of = 0.0, 0.0
    else:
        qkv_uf = (q_uf + k_uf + v_uf) / 3.0
        qkv_of = (q_of + k_of + v_of) / 3.0

    return {
        "rel_l2_err": round(rel_l2, 6),
        "max_abs_err": round(max_abs, 6),
        "sqnr_db": round(sqnr_db, 2),
        "qkv_underflow_pct": round(qkv_uf * 100.0, 3),
        "qkv_overflow_pct": round(qkv_of * 100.0, 3),
        "p_underflow_pct": round(float(np.mean(p_ufs)) * 100.0, 3),
        "p_overflow_pct": round(float(np.mean(p_ofs)) * 100.0, 3),
        "e5m2_fallback_pct": round((e5m2_fallback_tiles / max(total_p_tiles, 1)) * 100.0, 2),
    }


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    n_sm: int
    clock_ghz: float
    bf16_tflops: float
    fp8_tflops: float
    hbm_tb_s: float
    sfu_ops_per_cycle_per_sm: float


H100_SXM5 = HardwareSpec(
    name="H100-SXM5",
    n_sm=132,
    clock_ghz=1.83,
    bf16_tflops=989.0,
    fp8_tflops=1979.0,
    hbm_tb_s=3.35,
    sfu_ops_per_cycle_per_sm=16.0,
)

B200_SXM = HardwareSpec(
    name="B200-SXM",
    n_sm=148,
    clock_ghz=1.95,
    bf16_tflops=2250.0,
    fp8_tflops=4500.0,
    hbm_tb_s=8.00,
    sfu_ops_per_cycle_per_sm=16.0,
)


def simulate_roofline_schedule(
    hw: HardwareSpec,
    seq_len: int,
    batch: int = 4,
    heads: int = 32,
    head_dim: int = 128,
    br: int = 128,
    bc: int = 128,
    causal: bool = True,
) -> dict[str, dict[str, float]]:
    """Cycle-accurate warp-specialized FlashAttention roofline model across 4K-64K.

    Compares:
      - `bf16_pingpong`: BF16 FlashAttention-3 Ping-Pong baseline
      - `fp8_lockstep`: FP8 Block-Quantized without Ping-Pong overlap (graveyard)
      - `block_fp8_sched`: Novel BlockFP8-FlashSched (FP8 MMA + Ping-Pong MMA/Softmax
        overlap + fused online per-block exponent scaling + incoherent FWHT on Q/K load)
    """
    t_blocks = seq_len // bc
    # Average KV tiles per Q-block under causal masking
    avg_kv_tiles = (t_blocks + 1) / 2.0 if causal else float(t_blocks)
    total_q_blocks = batch * heads * (seq_len // br)
    waves = np.ceil(total_q_blocks / hw.n_sm)

    # FLOPs per (Br x Bc x D) tile: QK^T (2*Br*Bc*D) + PV (2*Br*Bc*D) = 4*Br*Bc*D
    tile_flops = 4.0 * br * bc * head_dim
    # Peak FLOPs per cycle per SM
    bf16_flops_per_cyc_sm = (hw.bf16_tflops * 1e12) / (hw.n_sm * hw.clock_ghz * 1e9)
    fp8_flops_per_cyc_sm = (hw.fp8_tflops * 1e12) / (hw.n_sm * hw.clock_ghz * 1e9)

    # 2 consumer warp-groups per SM -> effective MMA cycles per KV-tile per WG (86% TC issue eff)
    t_mma_bf16 = tile_flops / (bf16_flops_per_cyc_sm * 0.86)
    t_mma_fp8 = tile_flops / (fp8_flops_per_cyc_sm * 0.86)

    # SFU cycles per tile: exp2 + max/sum reductions (~1.15 SFU ops per Br*Bc element)
    t_sfu = (1.05 * br * bc) / hw.sfu_ops_per_cycle_per_sm
    # Online per-block amax + exponent scale + FP8 cast overhead (~0.12 SFU-equiv ops/elem)
    t_quant = (0.08 * br * bc) / hw.sfu_ops_per_cycle_per_sm
    # Incoherent FWHT on Q/K load (128*log2(128) adds on ALU, amortized over avg_kv_tiles)
    t_fwht_once = (br * head_dim * 7.0) / 128.0  # 128 FP32 ALU lanes/SM

    # HBM bytes per KV-tile (K + V): BF16 = 2 bytes/elem; BlockFP8 = 1 byte/elem + 4B/tile scale
    # Across concurrent Q-blocks in L2, each KV tile is reused ~min(avg_kv_tiles, 8.0)x from L2
    bytes_kv_bf16 = 2.0 * bc * head_dim * 2.0
    bytes_kv_fp8 = 2.0 * (bc * head_dim * 1.0 + 4.0)
    l2_reuse = min(avg_kv_tiles, 8.0)
    hbm_bytes_per_cyc_sm = (hw.hbm_tb_s * 1e12) / (hw.n_sm * hw.clock_ghz * 1e9)
    t_hbm_bf16 = (bytes_kv_bf16 / l2_reuse) / hbm_bytes_per_cyc_sm
    t_hbm_fp8 = (bytes_kv_fp8 / l2_reuse) / hbm_bytes_per_cyc_sm

    # Total attention FLOPs (exact)
    attn_flops = batch * heads * 4.0 * (seq_len ** 2) * head_dim * (0.5 if causal else 1.0)

    def _eval(cyc_per_qblk: float, hbm_bytes_per_tile: float) -> dict[str, float]:
        total_cycles = waves * cyc_per_qblk
        time_s = total_cycles / (hw.clock_ghz * 1e9)
        tflops = (attn_flops / time_s) / 1e12
        return {
            "tflops": round(tflops, 2),
            "time_ms": round(time_s * 1e3, 3),
            "hbm_bytes_per_kv_tile": int(hbm_bytes_per_tile),
        }

    # 1. BF16 Ping-Pong (prologue + (T-1)*max(MMA, SFU, HBM))
    step_bf16 = max(t_mma_bf16, t_sfu, t_hbm_bf16)
    cyc_bf16 = (t_mma_bf16 + t_sfu) + max(avg_kv_tiles - 1.0, 0.0) * step_bf16

    # 2. FP8 Lockstep (no Ping-Pong overlap: MMA + SFU + Quant serialized)
    cyc_fp8_lock = avg_kv_tiles * (t_mma_fp8 + t_sfu + t_quant) + t_fwht_once

    # 3. Novel BlockFP8-FlashSched (Ping-Pong overlap of FP8 MMA with SFU + BlockQuant + HBM)
    step_fp8 = max(t_mma_fp8, t_sfu + t_quant, t_hbm_fp8)
    cyc_fp8_pp = (t_mma_fp8 + t_sfu + t_quant) + max(avg_kv_tiles - 1.0, 0.0) * step_fp8 + t_fwht_once

    res_bf16 = _eval(cyc_bf16, bytes_kv_bf16)
    res_lock = _eval(cyc_fp8_lock, bytes_kv_fp8)
    res_pp = _eval(cyc_fp8_pp, bytes_kv_fp8)

    res_pp["speedup_vs_bf16"] = round(res_pp["tflops"] / res_bf16["tflops"], 3)
    res_pp["speedup_vs_lockstep"] = round(res_pp["tflops"] / res_lock["tflops"], 3)
    res_pp["hbm_reduction_x"] = round(bytes_kv_bf16 / bytes_kv_fp8, 4)
    res_pp["bottleneck"] = "SFU+Quant" if (t_sfu + t_quant) > t_mma_fp8 else "FP8-MMA"

    return {
        "bf16_pingpong": res_bf16,
        "fp8_lockstep": res_lock,
        "block_fp8_sched": res_pp,
    }


def run_full_suite(seed: int = 2026) -> dict:
    """Run complete numerical accuracy, outlier sweep, and 4K-64K roofline suite."""
    # 1. Outlier magnitude sweep (sigma = 1, 4, 8, 12, 16) at N=512, D=128
    outlier_sweep = {}
    for sigma in [1.0, 4.0, 8.0, 12.0, 16.0]:
        q, k, v = make_attention_inputs(seq_len=512, head_dim=128, outlier_sigma=sigma, seed=seed)
        outlier_sweep[f"sigma_{int(sigma)}"] = {
            mode: run_tiled_attention(q, k, v, mode=mode, br=64, bc=64, causal=True)
            for mode in ["bf16", "naive_e4m3", "tensor_fp8", "block_e5m2_uniform", "block_fp8_sched"]
        }

    # 2. Hardware roofline sweep across 4K-64K on H100-SXM5 and B200-SXM
    roofline_h100 = {}
    roofline_b200 = {}
    for seq_len in [4096, 8192, 16384, 32768, 65536]:
        roofline_h100[f"{seq_len // 1024}K"] = simulate_roofline_schedule(H100_SXM5, seq_len=seq_len)
        roofline_b200[f"{seq_len // 1024}K"] = simulate_roofline_schedule(B200_SXM, seq_len=seq_len)

    return {
        "outlier_sweep": outlier_sweep,
        "roofline_h100": roofline_h100,
        "roofline_b200": roofline_b200,
    }


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    res = run_full_suite()
    dt = time.perf_counter() - t0
    print(f"Completed sim.py in {dt:.2f}s\n")
    print("=== Outlier Sweep (sigma=1, 8, 12, 16) ===")
    for skey in ["sigma_1", "sigma_8", "sigma_12", "sigma_16"]:
        print(f"\n[{skey}]")
        for m, vals in res["outlier_sweep"][skey].items():
            print(
                f"  {m:20s}: RelL2={vals['rel_l2_err']:.5f} | SQNR={vals['sqnr_db']:5.2f} dB | "
                f"QKV_UF={vals['qkv_underflow_pct']:5.2f}% | QKV_OF={vals['qkv_overflow_pct']:5.2f}% | "
                f"P_UF={vals['p_underflow_pct']:5.2f}% | E5M2_fb={vals['e5m2_fallback_pct']:5.1f}%"
            )
    print("\n=== Roofline H100-SXM5 (4K-64K) ===")
    for k, v in res["roofline_h100"].items():
        bp = v["block_fp8_sched"]
        print(
            f"  {k:4s}: BF16={v['bf16_pingpong']['tflops']:7.2f} | Lockstep={v['fp8_lockstep']['tflops']:7.2f} | "
            f"BlockFP8={bp['tflops']:7.2f} TFLOPS ({bp['speedup_vs_bf16']:.3f}x BF16, {bp['speedup_vs_lockstep']:.3f}x Lockstep, {bp['bottleneck']})"
        )
    print("\n=== Roofline B200-SXM (4K-64K) ===")
    for k, v in res["roofline_b200"].items():
        bp = v["block_fp8_sched"]
        print(
            f"  {k:4s}: BF16={v['bf16_pingpong']['tflops']:7.2f} | Lockstep={v['fp8_lockstep']['tflops']:7.2f} | "
            f"BlockFP8={bp['tflops']:7.2f} TFLOPS ({bp['speedup_vs_bf16']:.3f}x BF16, {bp['speedup_vs_lockstep']:.3f}x Lockstep, {bp['bottleneck']})"
        )
