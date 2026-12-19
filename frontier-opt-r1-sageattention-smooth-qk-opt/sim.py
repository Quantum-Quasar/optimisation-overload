"""Deterministic FP64 / INT8 / FP8 simulator for SageAttention & SageAttention2++.

Verifies:
1. Exact algebraic shift-invariance (`< 1e-13` FP64 max abs error) of:
   - Key smoothing: `softmax(Q (K - mean(K))^T) == softmax(Q K^T)`
   - Value smoothing: `P (V - mean(V)) + mean(V) == P V`
   - Deferred softmax rescaling across K-tiles
2. Quantization accuracy under realistic LLM channel outliers (massive per-channel
   DC offsets on K and V):
   - Naive INT8 QK + FP8 PV (without smoothing)
   - Per-tensor INT8 QK + FP8 PV (graveyard baseline)
   - SageAttention (Smoothed-K per-warp INT8 QK + FP8 PV)
   - SageAttention2++ (Smoothed-K INT8 QK + Smoothed-V FP8 PV + deferred rescale)
3. Exact non-MMA rescale / dequant / division FLOP & SFU op elimination across N=1K..32K.
"""

from dataclasses import dataclass, asdict
import math
import numpy as np


def exact_softmax_fp64(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits - m)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def exact_attention_fp64(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    d = Q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    logits = (Q @ K.T) * scale
    P = exact_softmax_fp64(logits)
    return P @ V


def exact_smoothed_attention_fp64(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Exact FP64 attention with K-mean and V-mean subtraction + V-mean epilogue add-back."""
    d = Q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    mu_k = np.mean(K, axis=0, keepdims=True)
    mu_v = np.mean(V, axis=0, keepdims=True)
    K_s = K - mu_k
    V_s = V - mu_v
    logits = (Q @ K_s.T) * scale
    P = exact_softmax_fp64(logits)
    return (P @ V_s) + mu_v


def tiled_deferred_rescale_attention_fp64(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, block_c: int = 64
) -> np.ndarray:
    """Exact FP64 FlashAttention with K/V smoothing and deferred final division."""
    N, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    mu_k = np.mean(K, axis=0, keepdims=True)
    mu_v = np.mean(V, axis=0, keepdims=True)
    K_s = K - mu_k
    V_s = V - mu_v

    m = np.full((N, 1), -np.inf, dtype=np.float64)
    l = np.zeros((N, 1), dtype=np.float64)
    O = np.zeros((N, d), dtype=np.float64)

    for j0 in range(0, K.shape[0], block_c):
        j1 = min(K.shape[0], j0 + block_c)
        S_tile = (Q @ K_s[j0:j1].T) * scale
        m_tile = np.max(S_tile, axis=-1, keepdims=True)
        m_new = np.maximum(m, m_tile)
        alpha = np.exp(m - m_new)
        P_tilde = np.exp(S_tile - m_new)
        l = l * alpha + np.sum(P_tilde, axis=-1, keepdims=True)
        O = O * alpha + (P_tilde @ V_s[j0:j1])
        m = m_new

    # Single deferred division at epilogue + V-mean recovery
    return (O / l) + mu_v


def quantize_sym_int8_per_warp(X: np.ndarray, warp_rows: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric INT8 quantization per warp block (rows grouped by `warp_rows`)."""
    N, d = X.shape
    Xq = np.empty_like(X, dtype=np.float64)
    scales = []
    for i0 in range(0, N, warp_rows):
        i1 = min(N, i0 + warp_rows)
        blk = X[i0:i1]
        amax = float(np.max(np.abs(blk)))
        s = amax / 127.0 if amax > 1e-12 else 1.0
        q = np.clip(np.round(blk / s), -127, 127)
        Xq[i0:i1] = q * s
        scales.append(s)
    return Xq, np.array(scales, dtype=np.float64)


def quantize_sym_int8_per_tensor(X: np.ndarray) -> np.ndarray:
    amax = float(np.max(np.abs(X)))
    s = amax / 127.0 if amax > 1e-12 else 1.0
    return np.clip(np.round(X / s), -127, 127) * s


def quantize_fp8_e4m3_sim(X: np.ndarray, per_channel: bool = False) -> np.ndarray:
    """Deterministic FP8 E4M3 (3 mantissa bits, max 448.0) quantization simulator."""
    axis = 0 if per_channel else None
    amax = np.max(np.abs(X), axis=axis, keepdims=True)
    scale = np.where(amax > 1e-12, amax / 448.0, 1.0)
    Xs = X / scale
    # Simulate 3-bit mantissa rounding (relative step 2^-3 = 1/8 within each binade)
    abs_x = np.abs(Xs)
    sign = np.sign(Xs)
    with np.errstate(divide="ignore"):
        exp = np.floor(np.log2(np.maximum(abs_x, 2.0 ** -9)))
    exp = np.clip(exp, -9.0, 8.0)
    step = (2.0 ** exp) / 8.0
    quant = np.round(abs_x / step) * step
    quant = np.clip(quant, 0.0, 448.0)
    return sign * quant * scale


def quantize_sym_int4_per_warp(X: np.ndarray, warp_rows: int = 16) -> np.ndarray:
    """Graveyard probe: symmetric INT4 ([-7, 7]) per-warp quantization."""
    N, _ = X.shape
    Xq = np.empty_like(X, dtype=np.float64)
    for i0 in range(0, N, warp_rows):
        i1 = min(N, i0 + warp_rows)
        blk = X[i0:i1]
        amax = float(np.max(np.abs(blk)))
        s = amax / 7.0 if amax > 1e-12 else 1.0
        Xq[i0:i1] = np.clip(np.round(blk / s), -7, 7) * s
    return Xq


def generate_outlier_qkv(seq_len: int = 512, head_dim: int = 128, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic LLM attention Q, K, V with peaked semantic structure + channel DC outliers."""
    rng = np.random.default_rng(seed)
    # Peaked semantic clusters so softmax concentrates sharply (like real LLM heads)
    n_clusters = 16
    centroids = rng.standard_normal((n_clusters, head_dim)) * 1.4
    q_assign = rng.integers(0, n_clusters, size=seq_len)
    k_assign = rng.integers(0, n_clusters, size=seq_len)
    Q = centroids[q_assign] + rng.standard_normal((seq_len, head_dim)) * 0.75
    K = centroids[k_assign] + rng.standard_normal((seq_len, head_dim)) * 0.75
    V = rng.standard_normal((seq_len, head_dim)) * 0.85

    # Realistic LLM RoPE / LayerNorm channel-wise DC bias outliers on 6 K channels and 4 V channels
    k_outlier_ch = [0, 7, 19, 43, 77, 111]
    k_bias = np.array([38.0, -32.0, 44.0, -36.0, 29.0, -41.0])
    for ch, b in zip(k_outlier_ch, k_bias):
        if ch < head_dim:
            K[:, ch] += b

    v_outlier_ch = [3, 29, 64, 98]
    v_bias = np.array([18.0, -15.5, 21.0, -17.0])
    for ch, b in zip(v_outlier_ch, v_bias):
        if ch < head_dim:
            V[:, ch] += b

    return Q, K, V


def _error_metrics(ref: np.ndarray, approx: np.ndarray) -> tuple[float, float, float]:
    diff = approx - ref
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))
    num = float(np.sum(ref * approx))
    den = float(np.linalg.norm(ref) * np.linalg.norm(approx))
    cos = num / max(den, 1e-15)
    return rmse, max_abs, cos


@dataclass(frozen=True)
class QuantAccuracyRow:
    method: str
    rmse: float
    max_abs_err: float
    cosine_sim: float
    rmse_reduction_vs_naive: float


@dataclass(frozen=True)
class FlopSavingsRow:
    seq_len: int
    block_r: int
    block_c: int
    num_k_tiles: int
    naive_non_mma_ops_m: float
    sage2pp_non_mma_ops_m: float
    eliminated_ops_pct: float
    eliminated_divs_per_row: int


def run_accuracy_benchmark(seq_len: int = 512, head_dim: int = 128, seed: int = 42) -> dict:
    Q, K, V = generate_outlier_qkv(seq_len=seq_len, head_dim=head_dim, seed=seed)
    O_ref = exact_attention_fp64(Q, K, V)
    O_smooth_fp64 = exact_smoothed_attention_fp64(Q, K, V)
    O_tiled_fp64 = tiled_deferred_rescale_attention_fp64(Q, K, V, block_c=64)

    _, smooth_max_err, _ = _error_metrics(O_ref, O_smooth_fp64)
    _, tiled_max_err, _ = _error_metrics(O_ref, O_tiled_fp64)

    d = head_dim
    scale = 1.0 / math.sqrt(d)
    mu_k = np.mean(K, axis=0, keepdims=True)
    mu_v = np.mean(V, axis=0, keepdims=True)
    K_s = K - mu_k
    V_s = V - mu_v

    # 1. Per-tensor INT8 QK + FP8 PV (Graveyard)
    Qt = quantize_sym_int8_per_tensor(Q)
    Kt = quantize_sym_int8_per_tensor(K)
    Vt = quantize_fp8_e4m3_sim(V, per_channel=False)
    O_pertensor = exact_softmax_fp64((Qt @ Kt.T) * scale) @ Vt

    # 2. Naive Per-Warp INT8 QK + FP8 PV (NO smoothing)
    Qw, _ = quantize_sym_int8_per_warp(Q)
    Kw, _ = quantize_sym_int8_per_warp(K)
    Vw = quantize_fp8_e4m3_sim(V, per_channel=False)
    O_naive = exact_softmax_fp64((Qw @ Kw.T) * scale) @ Vw

    # 3. SageAttention (Smoothed-K Per-Warp INT8 QK + raw FP8 PV)
    Kws, _ = quantize_sym_int8_per_warp(K_s)
    O_sage1 = exact_softmax_fp64((Qw @ Kws.T) * scale) @ Vw

    # 4. SageAttention2++ (Smoothed-K INT8 QK + Smoothed-V per-channel FP8 PV + deferred rescale)
    Vws = quantize_fp8_e4m3_sim(V_s, per_channel=True)
    O_sage2pp = (exact_softmax_fp64((Qw @ Kws.T) * scale) @ Vws) + mu_v

    # 5. Graveyard: Naive INT4 QK without smoothing
    Q4 = quantize_sym_int4_per_warp(Q)
    K4 = quantize_sym_int4_per_warp(K)
    O_int4_raw = exact_softmax_fp64((Q4 @ K4.T) * scale) @ Vw

    # Channel variance / dynamic range reduction stats on K and V
    k_var_raw = float(np.mean(K ** 2))
    k_var_smooth = float(np.mean(K_s ** 2))
    k_amax_raw = float(np.max(np.abs(K)))
    k_amax_smooth = float(np.max(np.abs(K_s)))

    naive_rmse, _, _ = _error_metrics(O_ref, O_naive)
    rows = []
    for name, out in [
        ("PerTensor-INT8-Raw", O_pertensor),
        ("Naive-INT4-Raw", O_int4_raw),
        ("Naive-PerWarp-INT8-Raw", O_naive),
        ("SageAttention-SmoothK", O_sage1),
        ("SageAttention2++-SmoothKV", O_sage2pp),
    ]:
        rmse, max_e, cos = _error_metrics(O_ref, out)
        rows.append(
            asdict(
                QuantAccuracyRow(
                    method=name,
                    rmse=round(rmse, 6),
                    max_abs_err=round(max_e, 6),
                    cosine_sim=round(cos, 6),
                    rmse_reduction_vs_naive=round(naive_rmse / max(rmse, 1e-12), 2),
                )
            )
        )

    return {
        "fp64_smooth_kv_max_err": smooth_max_err,
        "fp64_deferred_rescale_max_err": tiled_max_err,
        "k_energy_raw": round(k_var_raw, 4),
        "k_energy_smooth": round(k_var_smooth, 4),
        "k_energy_reduction_x": round(k_var_raw / k_var_smooth, 2),
        "k_amax_raw": round(k_amax_raw, 3),
        "k_amax_smooth": round(k_amax_smooth, 3),
        "k_range_reduction_x": round(k_amax_raw / k_amax_smooth, 2),
        "rows": rows,
    }


def run_flop_savings_sweep(head_dim: int = 128, block_r: int = 64, block_c: int = 64) -> list[dict]:
    """Quantify eliminated per-tile dequantize, exp, and division ops across N=1K..32K."""
    out = []
    for N in (1024, 4096, 16384, 32768):
        n_q_tiles = N // block_r
        n_k_tiles = N // block_c
        # Naive quantized FlashAttention per (Q_tile, K_tile):
        # - Dequantize QK tile: B_r * B_c FP32 muls (s_Q * s_K)
        # - Softmax scale mul: B_r * B_c FP32 muls (1/sqrt(d))
        # - exp on logits: B_r * B_c SFU ops
        # - Per-tile P normalization div (non-deferred): B_r * B_c divs
        # - Per-tile O rescale: B_r * d muls + B_r exp
        naive_per_tile = 4 * block_r * block_c + block_r * head_dim + block_r
        naive_total = n_q_tiles * n_k_tiles * naive_per_tile

        # SageAttention2++:
        # - Fuses (s_Q * s_K * log2(e) / sqrt(d)) into a single fused exp2 scale (eliminates 2 * B_r * B_c muls!)
        # - Defers division to 1 epilogue pass per Q-tile (eliminates B_r * B_c per-tile divs!)
        # - Only 1 exp2 per logit + B_r * d running rescale + 1 epilogue div (B_r * d)
        sage_per_tile = 1 * block_r * block_c + block_r * head_dim + block_r
        sage_total = n_q_tiles * (n_k_tiles * sage_per_tile + block_r * head_dim)

        elim_pct = 100.0 * (1.0 - sage_total / naive_total)
        out.append(
            asdict(
                FlopSavingsRow(
                    seq_len=N,
                    block_r=block_r,
                    block_c=block_c,
                    num_k_tiles=n_k_tiles,
                    naive_non_mma_ops_m=round(naive_total / 1e6, 3),
                    sage2pp_non_mma_ops_m=round(sage_total / 1e6, 3),
                    eliminated_ops_pct=round(elim_pct, 2),
                    eliminated_divs_per_row=n_k_tiles - 1,
                )
            )
        )
    return out


if __name__ == "__main__":
    acc = run_accuracy_benchmark()
    print(f"FP64 Exact Smooth-KV Max Error:       {acc['fp64_smooth_kv_max_err']:.3e}")
    print(f"FP64 Exact Deferred-Rescale Max Err:  {acc['fp64_deferred_rescale_max_err']:.3e}")
    print(f"K Energy Reduction: {acc['k_energy_raw']} -> {acc['k_energy_smooth']} ({acc['k_energy_reduction_x']}x)")
    print(f"K Dynamic Range:    {acc['k_amax_raw']} -> {acc['k_amax_smooth']} ({acc['k_range_reduction_x']}x)")
    print("\n=== Quantization Accuracy (N=512, d=128, LLM Channel Outliers) ===")
    print(f"{'Method':<28} {'RMSE':>10} {'MaxAbs':>10} {'CosSim':>10} {'RMSE Cut':>9}")
    for r in acc["rows"]:
        print(f"{r['method']:<28} {r['rmse']:10.6f} {r['max_abs_err']:10.6f} {r['cosine_sim']:10.6f} {r['rmse_reduction_vs_naive']:8.2f}x")

    print("\n=== Non-MMA Rescale / Dequant / Div Op Elimination (d=128, 64x64 tiles) ===")
    print(f"{'SeqLen':>8} {'KTiles':>7} {'Naive(M)':>10} {'Sage2++(M)':>11} {'Elim%':>8} {'ElimDivs/Row':>13}")
    for f in run_flop_savings_sweep():
        print(f"{f['seq_len']:8d} {f['num_k_tiles']:7d} {f['naive_non_mma_ops_m']:10.3f} {f['sage2pp_non_mma_ops_m']:11.3f} {f['eliminated_ops_pct']:7.2f}% {f['eliminated_divs_per_row']:13d}")
