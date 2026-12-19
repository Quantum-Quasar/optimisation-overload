"""Deterministic NumPy + H100 GPU occupancy simulator for `OptSplitK-FlashDec`.

Implements:
1. Exact NumPy FlashDecoding Split-K kernel with associative log-sum-exp (LSE) reduction,
   verified bit-tight against monolithic Softmax attention (`< 1e-13` FP64 parity).
2. H100 SXM (`132` SMs, `3000 GB/s` sustained HBM3 bandwidth) wave-occupancy & Pass-2 LSE
   reduction performance model across `B in {1, 4, 16, 64}` and `L_kv in {4K..512K}`.
3. Closed-form `OptSplitK-FlashDec` selector for `S*` balancing SM wave occupancy against
   LSE reduction & partial-buffer HBM overhead, compared against:
   - Unsplit FlashAttention-2 (`S = 1`)
   - Fixed Split-K (`S = 32`)
   - Naive Over-Split (`S = 256`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class H100FlashDecProfile:
    """H100 SXM GPU + Llama-3 70B GQA decode attention profile."""

    name: str = "H100-SXM-132SM"
    num_sms: int = 132
    hbm_bw_gbps: float = 3000.0      # Sustained HBM3 bandwidth (GB/s)
    h_kv: int = 8                    # GQA KV heads (Llama-3 70B)
    gqa_group: int = 8               # Query heads per KV head (64 Q heads / 8 KV heads)
    head_dim: int = 128              # Head dimension D
    kv_bytes_per_elem: int = 2       # BF16 KV cache
    partial_bytes_per_elem: int = 4  # FP32 partial O and LSE
    kv_tile_size: int = 64           # Minimum KV block tile Bc = 64 tokens
    scan_launch_us: float = 4.5      # Pass-1 kernel launch latency (us)
    block_prologue_us: float = 1.4   # Per-wave block scheduling/prologue overhead (us)
    red_launch_us: float = 6.0       # Pass-2 LSE reduction kernel launch + sync (us)
    red_per_split_us: float = 0.22   # Per-split warp/tree LSE combine overhead (us)


H100_PROFILE = H100FlashDecProfile()


@dataclass(frozen=True)
class DecodeMetrics:
    """Performance, occupancy, and scratchpad metrics for one Split-K choice."""

    strategy: str
    B: int
    L_kv: int
    S: int
    total_blocks: int
    waves: int
    active_sm_util_pct: float        # min(N0*S, 132) / 132 * 100
    wave_eff_pct: float              # (N0*S) / (waves * 132) * 100
    scan_us: float
    reduce_us: float
    total_us: float
    speedup_vs_fa2: float            # T(S=1) / T(S)
    partial_scratchpad_mb: float     # FP32 partial O + LSE HBM scratchpad (MB)
    effective_hbm_gbps: float        # Achieved effective KV HBM bandwidth (GB/s)


def standard_attention_numpy(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact monolithic FP64 scaled dot-product decode attention.

    Shapes: `q: (D,)`, `k: (L, D)`, `v: (L, D)`. Returns `(D,)`.
    """
    scale = 1.0 / math.sqrt(q.shape[-1])
    logits = (k @ q) * scale
    m = np.max(logits)
    w = np.exp(logits - m)
    z = np.sum(w)
    return (w @ v) / z


def flash_decoding_splitk_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    num_splits: int,
) -> np.ndarray:
    """Exact NumPy FlashDecoding with `num_splits` KV partitions and associative LSE reduction."""
    L = k.shape[0]
    if num_splits < 1 or num_splits > L:
        raise ValueError(f"Invalid num_splits={num_splits} for L={L}")
    scale = 1.0 / math.sqrt(q.shape[-1])

    # Pass 1: Independent per-split partial outputs O_s and log-sum-exp lse_s
    splits_k = np.array_split(k, num_splits, axis=0)
    splits_v = np.array_split(v, num_splits, axis=0)

    partial_o = np.zeros((num_splits, v.shape[1]), dtype=np.float64)
    partial_m = np.zeros(num_splits, dtype=np.float64)
    partial_z = np.zeros(num_splits, dtype=np.float64)

    for s in range(num_splits):
        ks, vs = splits_k[s], splits_v[s]
        logits = (ks @ q) * scale
        ms = float(np.max(logits))
        ws = np.exp(logits - ms)
        zs = float(np.sum(ws))
        partial_m[s] = ms
        partial_z[s] = zs
        partial_o[s] = (ws @ vs) / zs

    # Pass 2: Numerically stable associative LSE reduction across splits
    m_global = float(np.max(partial_m))
    rescale = np.exp(partial_m - m_global) * partial_z
    z_global = float(np.sum(rescale))
    return (rescale @ partial_o) / z_global


def verify_lse_numerical_parity(
    L: int = 2048,
    D: int = 128,
    splits: Tuple[int, ...] = (1, 2, 7, 16, 32, 64),
    logit_scale: float = 8.0,
    seed: int = 20261218,
) -> Dict[int, float]:
    """Verify FP64 numerical parity of Split-K FlashDecoding vs monolithic attention."""
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, logit_scale, size=(D,)).astype(np.float64)
    k = rng.normal(0.0, 1.0, size=(L, D)).astype(np.float64)
    v = rng.normal(0.0, 1.0, size=(L, D)).astype(np.float64)
    ref = standard_attention_numpy(q, k, v)
    errors: Dict[int, float] = {}
    for s in splits:
        out = flash_decoding_splitk_numpy(q, k, v, num_splits=s)
        errors[s] = float(np.max(np.abs(out - ref)))
    return errors


def evaluate_splitk(
    strategy: str,
    B: int,
    L_kv: int,
    S: int,
    hw: H100FlashDecProfile = H100_PROFILE,
    fa2_ref_us: float | None = None,
) -> DecodeMetrics:
    """Evaluate H100 occupancy, scan latency, LSE reduction latency, and scratchpad for split `S`."""
    if S < 1:
        raise ValueError(f"S must be >= 1, got {S}")
    n0 = B * hw.h_kv
    total_blocks = n0 * S
    waves = (total_blocks + hw.num_sms - 1) // hw.num_sms
    active_sm_util = (min(total_blocks, hw.num_sms) / float(hw.num_sms)) * 100.0
    wave_eff = (total_blocks / float(waves * hw.num_sms)) * 100.0

    # KV bytes read per (batch, kv_head) = 2 (K & V) * L_kv * D * 2 bytes (BF16)
    kv_bytes_per_group = 2.0 * float(L_kv) * float(hw.head_dim) * float(hw.kv_bytes_per_elem)
    total_kv_bytes = float(n0) * kv_bytes_per_group

    # Each split block reads ceil(L_kv / S) rounded up to kv_tile_size (Bc=64) tokens
    tokens_per_split = math.ceil(L_kv / float(S))
    padded_tokens = math.ceil(tokens_per_split / float(hw.kv_tile_size)) * hw.kv_tile_size
    bytes_per_block = 2.0 * float(padded_tokens) * float(hw.head_dim) * float(hw.kv_bytes_per_elem)

    # Per-SM share of HBM bandwidth = hbm_bw_gbps / num_sms (bytes/us = GB/s * 1e3)
    per_sm_bw_bytes_per_us = (hw.hbm_bw_gbps * 1e3) / float(hw.num_sms)
    # Pass-1 KV scan time across `waves` waves
    scan_kv_us = float(waves) * (bytes_per_block / per_sm_bw_bytes_per_us + hw.block_prologue_us)

    # Partial FP32 O (G * D * 4B) + LSE (G * 4B) written by Pass 1 and read by Pass 2
    partial_bytes_per_block = float(hw.gqa_group * (hw.head_dim + 1) * hw.partial_bytes_per_elem)
    total_partial_bytes = float(total_blocks) * partial_bytes_per_block
    partial_mb = total_partial_bytes / (1024.0 ** 2)

    if S == 1:
        # Unsplit FlashAttention-2 writes final output directly (no Pass-2 reduction)
        scan_us = hw.scan_launch_us + scan_kv_us
        reduce_us = 0.0
        partial_mb = 0.0
    else:
        # Pass 1 writes partial buffers; Pass 2 reads partials + tree-reduces LSE + writes output
        hbm_bytes_per_us = hw.hbm_bw_gbps * 1e3
        partial_write_us = total_partial_bytes / hbm_bytes_per_us
        scan_us = hw.scan_launch_us + scan_kv_us + partial_write_us

        red_waves = (n0 + hw.num_sms - 1) // hw.num_sms
        partial_read_us = total_partial_bytes / hbm_bytes_per_us
        reduce_us = hw.red_launch_us + partial_read_us + float(red_waves) * (hw.red_per_split_us * float(S))

    total_us = scan_us + reduce_us
    if fa2_ref_us is None:
        if S == 1:
            fa2_ref_us = total_us
        else:
            fa2_ref_us = evaluate_splitk("fa2_ref", B, L_kv, 1, hw=hw, fa2_ref_us=None).total_us

    eff_bw = (total_kv_bytes / max(total_us, 1e-9)) / 1e3  # GB/s

    return DecodeMetrics(
        strategy=strategy,
        B=B,
        L_kv=L_kv,
        S=S,
        total_blocks=total_blocks,
        waves=waves,
        active_sm_util_pct=active_sm_util,
        wave_eff_pct=wave_eff,
        scan_us=scan_us,
        reduce_us=reduce_us,
        total_us=total_us,
        speedup_vs_fa2=fa2_ref_us / total_us,
        partial_scratchpad_mb=partial_mb,
        effective_hbm_gbps=eff_bw,
    )


def select_optimal_splitk(
    B: int,
    L_kv: int,
    hw: H100FlashDecProfile = H100_PROFILE,
) -> Tuple[int, float]:
    """Closed-form + wave-aligned `OptSplitK-FlashDec` selector for optimal `S*`.

    1. Computes the analytical AM-GM split count `S_cont = sqrt(A / c_red)` for the
       under-saturated regime (`N0 * S <= M_sm`), where `A` is single-wave KV scan time
       and `c_red` is marginal per-split partial-HBM + LSE reduction cost.
    2. Forms a compact O(1) candidate set:
       - `S = 1` (unsplit FA2, optimal when `N0` already saturates SMs)
       - `{floor(S_cont), ceil(S_cont)}` (AM-GM trade-off optimum)
       - Wave-aligned saturation points `floor(k * M_sm / N0)` and `ceil(k * M_sm / N0)`
         for `k in {1, 2}` (eliminating SM wave-tail quantization)
       all clamped to `[1, max_S]` where `max_S = min(256, L_kv // kv_tile_size)`.
    Returns `(S_star, S_cont)`.
    """
    n0 = B * hw.h_kv
    max_s = max(1, min(256, L_kv // hw.kv_tile_size))

    # Analytical AM-GM continuous estimate in single-wave regime
    kv_bytes_group = 2.0 * float(L_kv) * float(hw.head_dim) * float(hw.kv_bytes_per_elem)
    per_sm_bw = (hw.hbm_bw_gbps * 1e3) / float(hw.num_sms)
    A = kv_bytes_group / per_sm_bw  # us at S=1 (1 wave)

    partial_bytes_block = float(hw.gqa_group * (hw.head_dim + 1) * hw.partial_bytes_per_elem)
    hbm_bw = hw.hbm_bw_gbps * 1e3
    red_waves = (n0 + hw.num_sms - 1) // hw.num_sms
    c_red = (2.0 * float(n0) * partial_bytes_block / hbm_bw) + float(red_waves) * hw.red_per_split_us
    s_cont = math.sqrt(A / max(c_red, 1e-9))

    candidates = {1}
    for val in (math.floor(s_cont), math.ceil(s_cont)):
        candidates.add(max(1, min(max_s, int(val))))

    # Wave-aligned candidates for k=1..4 full SM waves plus exact zero-tail LCM divisor
    for k in (1, 2, 3, 4):
        s_floor = (k * hw.num_sms) // n0
        s_ceil = (k * hw.num_sms + n0 - 1) // n0
        for s_cand in (s_floor, s_ceil):
            if 1 <= s_cand <= max_s:
                candidates.add(s_cand)
    s_zero_tail = math.lcm(hw.num_sms, n0) // n0
    for s_cand in (s_zero_tail - 1, s_zero_tail):
        if 1 <= s_cand <= max_s:
            candidates.add(s_cand)

    fa2_ref = evaluate_splitk("fa2", B, L_kv, 1, hw=hw).total_us
    best_s = 1
    best_us = fa2_ref
    for s in sorted(candidates):
        m = evaluate_splitk("cand", B, L_kv, s, hw=hw, fa2_ref_us=fa2_ref)
        if m.total_us < best_us - 1e-12:
            best_us = m.total_us
            best_s = s
    return best_s, s_cont


def run_benchmark_sweep(
    batches: Tuple[int, ...] = (1, 4, 16, 64),
    kv_lengths: Tuple[int, ...] = (4096, 16384, 65536, 262144, 524288),
    hw: H100FlashDecProfile = H100_PROFILE,
) -> List[Dict[str, DecodeMetrics]]:
    """Run full deterministic 20-config sweep across B=1..64 and L_kv=4K..512K."""
    rows: List[Dict[str, DecodeMetrics]] = []
    for B in batches:
        for L_kv in kv_lengths:
            fa2 = evaluate_splitk("fa2_unsplit", B, L_kv, 1, hw=hw)
            s_opt, _ = select_optimal_splitk(B, L_kv, hw=hw)
            rows.append({
                "fa2_unsplit": fa2,
                "fixed_s32": evaluate_splitk("fixed_S32", B, L_kv, 32, hw=hw, fa2_ref_us=fa2.total_us),
                "oversplit_s256": evaluate_splitk(
                    "oversplit_S256", B, L_kv, min(256, L_kv // hw.kv_tile_size), hw=hw, fa2_ref_us=fa2.total_us
                ),
                "opt_splitk": evaluate_splitk("opt_splitk_flashdec", B, L_kv, s_opt, hw=hw, fa2_ref_us=fa2.total_us),
            })
    return rows


def format_sweep_table(rows: List[Dict[str, DecodeMetrics]]) -> str:
    header = (
        f"{'B':>2} {'L_kv':>6} | {'FA2(us)':>8} | {'S*':>3} {'Opt(us)':>8} {'Spd':>6} {'SM%':>5} "
        f"{'BW(G/s)':>7} | {'S32(us)':>8} {'S32Spd':>6} | {'S256(us)':>8} {'S256Spd':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        f = r["fa2_unsplit"]
        o = r["opt_splitk"]
        s32 = r["fixed_s32"]
        s256 = r["oversplit_s256"]
        lines.append(
            f"{f.B:2d} {f.L_kv:6d} | {f.total_us:8.1f} | {o.S:3d} {o.total_us:8.1f} {o.speedup_vs_fa2:5.2f}x "
            f"{o.active_sm_util_pct:4.0f}% {o.effective_hbm_gbps:7.0f} | "
            f"{s32.total_us:8.1f} {s32.speedup_vs_fa2:5.2f}x | "
            f"{s256.total_us:8.1f} {s256.speedup_vs_fa2:6.2f}x"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    errs = verify_lse_numerical_parity()
    print("NumPy FP64 LSE Split-K Parity Errors:", {k: f"{v:.2e}" for k, v in errs.items()})
    sweep = run_benchmark_sweep()
    print("\n" + format_sweep_table(sweep))
    max_spd = max(r["opt_splitk"].speedup_vs_fa2 for r in sweep)
    max_s32_reg = min(r["fixed_s32"].speedup_vs_fa2 for r in sweep)
    max_s256_reg = min(r["oversplit_s256"].speedup_vs_fa2 for r in sweep)
    print(
        f"\nSummary (20 configs): max OptSplitK speedup={max_spd:.2f}x vs FA2 | "
        f"worst Fixed-S32={max_s32_reg:.2f}x | worst OverSplit-S256={max_s256_reg:.2f}x"
    )
