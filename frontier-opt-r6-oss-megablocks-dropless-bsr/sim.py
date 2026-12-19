"""
Exact numerical & performance simulator for **MegaBlocks Dropless MoE via Block-Sparse Row (BSR)
Grouped GEMM** (extracted from `databricks/megablocks`, Gale et al., MLSys 2023).

Compares 4 MoE execution strategies under realistic Zipfian / skewed top-k routing:
  1. `dense_undropped_ref`: Exact FP64 un-dropped MoE ground truth.
  2. `fixed_capacity_moe`: Standard GShard/Switch fixed-capacity padded batched GEMM
     with capacity factor `CF` (`CF = 1.0` suffers severe token dropping + output corruption;
     `CF = 2.0` reduces drops at the cost of >50% wasted padded FLOPs).
  3. `naive_expert_loop`: Exact dropless MoE executing `2 * E` sequential per-expert GEMM
     launches (0 drops, 0 padding, but high launch-latency overhead at large `E`).
  4. `megablocks_bsr_dmoe` (MegaBlocks Dropless BSR Grouped GEMM):
     - Permutes all `N * k` token-expert assignments by expert ID `e in 0..E-1`.
     - Pads each expert's count `n_e` to the next multiple of BSR tile height `B = 128`:
       `p_e = ceil(n_e / B) * B`, so per-expert padding `<= B - 1` and global padding
       is strictly bounded by `<= E * (B - 1)` regardless of routing skew!
     - Executes 1 fused BSR Grouped GEMM for `W_up` and 1 for `W_down` (`2` launches total).
     - Achieves **ZERO dropped tokens**, **exact FP64 parity (`< 1e-12`)**, and
       **asymptotically vanishing padding waste** `<= E(B-1)/(Nk) -> 0`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ============================================================================
# 1. Exact FP64 MoE Routing & Execution Engines
# ============================================================================


def generate_skewed_routing(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    zipf_alpha: float = 1.1,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate deterministic Zipfian-skewed top-k expert routing assignments.
    Returns:
      - expert_ids: shape (N, k), int64 in [0, E) (distinct per token)
      - gate_weights: shape (N, k), float64 summing to 1.0 per token
    """
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    # Zipfian base popularity per expert
    base_logits = -zipf_alpha * np.log(ranks)
    # Add per-token Gaussian jitter so routing is realistic but clearly skewed
    logits = base_logits[None, :] + 0.65 * rng.standard_normal((num_tokens, num_experts))
    # Top-k indices per token
    top_idx = np.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
    # Sort top-k by descending logit for determinism
    row_idx = np.arange(num_tokens)[:, None]
    top_logits = logits[row_idx, top_idx]
    order = np.argsort(-top_logits, axis=-1)
    expert_ids = top_idx[row_idx, order].astype(np.int64)
    sorted_logits = top_logits[row_idx, order]
    # Softmax over top-k
    shifted = sorted_logits - np.max(sorted_logits, axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    gate_weights = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    return expert_ids, gate_weights


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class MoEExecResult:
    algorithm: str
    output: np.ndarray
    max_abs_err_vs_ref: float
    total_routed_tokens: int
    dropped_tokens: int
    drop_rate_pct: float
    padded_tokens: int
    bsr_pad_upper_bound: int
    padding_waste_pct: float
    kernel_launches: int


def dense_undropped_moe_fp64(
    x: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    expert_ids: np.ndarray,
    gate_weights: np.ndarray,
) -> np.ndarray:
    """
    Exact FP64 reference un-dropped MoE:
      y[t] = sum_{j=0}^{k-1} gate[t, j] * (SiLU(x[t] @ W1[e]) @ W2[e])
    Shapes: x (N, D), w1 (E, D, H), w2 (E, H, D).
    """
    n, d = x.shape
    _, k = expert_ids.shape
    out = np.zeros((n, d), dtype=np.float64)
    for t in range(n):
        for j in range(k):
            e = int(expert_ids[t, j])
            g = gate_weights[t, j]
            h = _silu(x[t] @ w1[e])
            out[t] += g * (h @ w2[e])
    return out


def fixed_capacity_moe_fp64(
    x: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    expert_ids: np.ndarray,
    gate_weights: np.ndarray,
    capacity_factor: float,
    ref_out: np.ndarray,
    block_size: int = 128,
) -> MoEExecResult:
    """
    Standard GShard/Switch fixed-capacity padded batched GEMM MoE.
    Allocates `cap = ceil(capacity_factor * N * k / E)` slots per expert.
    Tokens beyond `cap` are DROPPED; unused slots up to `cap` are zero-padded.
    """
    n, d = x.shape
    e_cnt = w1.shape[0]
    k = expert_ids.shape[1]
    total_routed = n * k
    cap = max(1, int(math.ceil(capacity_factor * total_routed / float(e_cnt))))

    # Pack into dense batched tensor (E, cap, D)
    batched_x = np.zeros((e_cnt, cap, d), dtype=np.float64)
    slot_token_idx = np.full((e_cnt, cap), -1, dtype=np.int64)
    slot_gate = np.zeros((e_cnt, cap), dtype=np.float64)
    fill = np.zeros(e_cnt, dtype=np.int64)
    dropped = 0

    for t in range(n):
        for j in range(k):
            e = int(expert_ids[t, j])
            pos = int(fill[e])
            if pos < cap:
                batched_x[e, pos] = x[t]
                slot_token_idx[e, pos] = t
                slot_gate[e, pos] = gate_weights[t, j]
                fill[e] = pos + 1
            else:
                dropped += 1

    # Single dense batched GEMM across all E experts: (E, cap, D) @ (E, D, H) -> (E, cap, H)
    hidden = _silu(np.matmul(batched_x, w1))
    batched_y = np.matmul(hidden, w2)

    out = np.zeros((n, d), dtype=np.float64)
    for e in range(e_cnt):
        used = int(fill[e])
        for pos in range(used):
            t = int(slot_token_idx[e, pos])
            out[t] += slot_gate[e, pos] * batched_y[e, pos]

    allocated = e_cnt * cap
    kept = total_routed - dropped
    padded = allocated - kept
    err = float(np.max(np.abs(out - ref_out)))
    return MoEExecResult(
        algorithm=f"fixed_cap_cf_{capacity_factor:.1f}",
        output=out,
        max_abs_err_vs_ref=err,
        total_routed_tokens=total_routed,
        dropped_tokens=dropped,
        drop_rate_pct=(dropped / float(total_routed)) * 100.0,
        padded_tokens=padded,
        bsr_pad_upper_bound=e_cnt * (block_size - 1),
        padding_waste_pct=(padded / float(allocated)) * 100.0,
        kernel_launches=2,
    )


def naive_expert_loop_moe_fp64(
    x: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    expert_ids: np.ndarray,
    gate_weights: np.ndarray,
    ref_out: np.ndarray,
    block_size: int = 128,
) -> MoEExecResult:
    """
    Naive dropless MoE executing 2*E sequential per-expert GEMM kernel launches.
    Zero drops and zero padding, but O(E) launch overhead.
    """
    n, d = x.shape
    e_cnt = w1.shape[0]
    k = expert_ids.shape[1]
    total_routed = n * k

    flat_tok = np.repeat(np.arange(n, dtype=np.int64), k)
    flat_exp = expert_ids.reshape(-1)
    flat_gate = gate_weights.reshape(-1)

    out = np.zeros((n, d), dtype=np.float64)
    launches = 0
    for e in range(e_cnt):
        mask = flat_exp == e
        if not np.any(mask):
            continue
        toks = flat_tok[mask]
        gates = flat_gate[mask]
        h = _silu(x[toks] @ w1[e])
        y = h @ w2[e]
        np.add.at(out, toks, gates[:, None] * y)
        launches += 2  # W1 + W2 launch per active expert

    err = float(np.max(np.abs(out - ref_out)))
    return MoEExecResult(
        algorithm="naive_expert_loop",
        output=out,
        max_abs_err_vs_ref=err,
        total_routed_tokens=total_routed,
        dropped_tokens=0,
        drop_rate_pct=0.0,
        padded_tokens=0,
        bsr_pad_upper_bound=e_cnt * (block_size - 1),
        padding_waste_pct=0.0,
        kernel_launches=launches,
    )


def megablocks_bsr_dmoe_fp64(
    x: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    expert_ids: np.ndarray,
    gate_weights: np.ndarray,
    ref_out: np.ndarray,
    block_size: int = 128,
) -> MoEExecResult:
    """
    MegaBlocks Dropless MoE (dMoE) via Block-Sparse Row (BSR) Grouped GEMM
    (`databricks/megablocks`: `padded_gather` -> BSR `sdd`/`dsd` -> `padded_scatter`).

    1. Sort all `N * k` assignments by expert ID `e in 0..E-1`.
    2. For each expert `e` with `n_e` assigned tokens, allocate
       `tiles_e = ceil(n_e / B)` BSR row-blocks (`p_e = tiles_e * B` rows),
       guaranteeing `0 <= p_e - n_e <= B - 1` and global padding `<= E * (B - 1)`.
    3. Execute 1 fused BSR Grouped GEMM for `W1` and 1 for `W2` (`2` launches total)
       over the packed `(total_tiles, B, D)` BSR tensor using expert block-row indices.
    4. Unpermute & scatter-add weighted by `gate_weights` (exact zero-drop conservation).
    """
    n, d = x.shape
    e_cnt, _, h_dim = w1.shape
    k = expert_ids.shape[1]
    total_routed = n * k

    flat_tok = np.repeat(np.arange(n, dtype=np.int64), k)
    flat_exp = expert_ids.reshape(-1)
    flat_gate = gate_weights.reshape(-1)

    # Sort by expert ID (stable sort preserves token ordering)
    order = np.argsort(flat_exp, kind="stable")
    s_tok = flat_tok[order]
    s_exp = flat_exp[order]
    s_gate = flat_gate[order]

    counts = np.bincount(s_exp, minlength=e_cnt)
    tiles_per_expert = (counts + block_size - 1) // block_size
    padded_per_expert = tiles_per_expert * block_size
    total_tiles = int(np.sum(tiles_per_expert))
    total_padded_rows = total_tiles * block_size
    total_padding = int(total_padded_rows - total_routed)

    # Build BSR block-row metadata: `block_expert[b]` maps BSR tile b -> expert e
    block_expert = np.repeat(np.arange(e_cnt, dtype=np.int64), tiles_per_expert)
    # Padded gather into BSR buffer of shape (total_tiles * B, D)
    bsr_x = np.zeros((total_padded_rows, d), dtype=np.float64)
    bsr_tok = np.full(total_padded_rows, -1, dtype=np.int64)
    bsr_gate = np.zeros(total_padded_rows, dtype=np.float64)

    src_off = 0
    dst_off = 0
    for e in range(e_cnt):
        cnt = int(counts[e])
        pad_cnt = int(padded_per_expert[e])
        if cnt > 0:
            bsr_x[dst_off : dst_off + cnt] = x[s_tok[src_off : src_off + cnt]]
            bsr_tok[dst_off : dst_off + cnt] = s_tok[src_off : src_off + cnt]
            bsr_gate[dst_off : dst_off + cnt] = s_gate[src_off : src_off + cnt]
        src_off += cnt
        dst_off += pad_cnt

    # Fused BSR Grouped GEMM #1 (W1) & #2 (W2) over (total_tiles, B, D)
    bsr_x_tiles = bsr_x.reshape(total_tiles, block_size, d)
    bsr_y_tiles = np.zeros((total_tiles, block_size, d), dtype=np.float64)
    for b in range(total_tiles):
        e = int(block_expert[b])
        h_tile = _silu(bsr_x_tiles[b] @ w1[e])
        bsr_y_tiles[b] = h_tile @ w2[e]

    bsr_y = bsr_y_tiles.reshape(total_padded_rows, d)

    # Padded scatter-add back to (N, D)
    out = np.zeros((n, d), dtype=np.float64)
    valid = bsr_tok >= 0
    np.add.at(out, bsr_tok[valid], bsr_gate[valid, None] * bsr_y[valid])

    err = float(np.max(np.abs(out - ref_out)))
    return MoEExecResult(
        algorithm="megablocks_bsr_dmoe",
        output=out,
        max_abs_err_vs_ref=err,
        total_routed_tokens=total_routed,
        dropped_tokens=0,
        drop_rate_pct=0.0,
        padded_tokens=total_padding,
        bsr_pad_upper_bound=e_cnt * (block_size - 1),
        padding_waste_pct=(total_padding / float(total_padded_rows)) * 100.0 if total_padded_rows > 0 else 0.0,
        kernel_launches=2,  # 1 BSR grouped GEMM for W1 + 1 for W2
    )


# ============================================================================
# 2. Large-Scale Throughput & Padding-Waste Scaling Sweep (N = 2K..131K)
# ============================================================================


@dataclass(frozen=True)
class MoEHardwareSpec:
    num_experts: int = 64
    top_k: int = 2
    d_model: int = 4096
    d_ffn: int = 14336
    block_size: int = 128
    gpu_tflops: float = 989.0  # H100 SXM BF16 peak
    gemm_mfu: float = 0.65
    launch_overhead_us: float = 12.0  # Per-GEMM CUDA launch + sync overhead


@dataclass(frozen=True)
class ScaleSweepRow:
    num_tokens: int
    total_routed: int
    bsr_padded_tokens: int
    bsr_pad_upper_bound: int
    bsr_waste_pct: float
    cf10_drop_rate_pct: float
    cf20_waste_pct: float
    cf20_drop_rate_pct: float
    bsr_time_ms: float
    cf20_time_ms: float
    naive_loop_time_ms: float
    speedup_vs_cf20: float
    speedup_vs_naive: float


def simulate_scaling_sweep(
    token_counts: Sequence[int] = (2048, 8192, 32768, 65536, 131072),
    zipf_alpha: float = 1.1,
    spec: MoEHardwareSpec = MoEHardwareSpec(),
    seed: int = 2026,
) -> List[ScaleSweepRow]:
    """
    Simulate Zipfian routing across N = 2K..131K tokens (E = 64 experts, top-2, B = 128),
    measuring exact BSR padding vs E*(B-1), asymptotic waste -> 0, Fixed-CF drops/waste,
    and H100 layer execution time.
    """
    rows: List[ScaleSweepRow] = []
    eff_flops_per_s = spec.gpu_tflops * 1e12 * spec.gemm_mfu
    # Forward + backward FLOPs per token-expert row: 3 * (2 * D * H * 2) = 12 * D * H
    flops_per_row = 12.0 * spec.d_model * spec.d_ffn
    upper_bound = spec.num_experts * (spec.block_size - 1)

    for n in token_counts:
        e_ids, _ = generate_skewed_routing(
            n, spec.num_experts, spec.top_k, zipf_alpha=zipf_alpha, seed=seed
        )
        counts = np.bincount(e_ids.reshape(-1), minlength=spec.num_experts)
        total_routed = n * spec.top_k

        # MegaBlocks BSR exact tile padding
        tiles = (counts + spec.block_size - 1) // spec.block_size
        bsr_rows = int(np.sum(tiles) * spec.block_size)
        bsr_pad = bsr_rows - total_routed
        bsr_waste = (bsr_pad / float(bsr_rows)) * 100.0

        # Fixed-capacity CF = 1.0 and CF = 2.0
        cap10 = int(math.ceil(1.0 * total_routed / float(spec.num_experts)))
        drop10 = int(np.sum(np.maximum(0, counts - cap10)))

        cap20 = int(math.ceil(2.0 * total_routed / float(spec.num_experts)))
        drop20 = int(np.sum(np.maximum(0, counts - cap20)))
        alloc20 = spec.num_experts * cap20
        kept20 = total_routed - drop20
        waste20 = ((alloc20 - kept20) / float(alloc20)) * 100.0

        # Layer times (compute + kernel launches; naive loop also suffers 0.72x MFU on tiny tail GEMMs)
        bsr_t_s = (bsr_rows * flops_per_row) / eff_flops_per_s + 2.0 * spec.launch_overhead_us * 1e-6
        cf20_t_s = (alloc20 * flops_per_row) / eff_flops_per_s + 2.0 * spec.launch_overhead_us * 1e-6
        active_experts = int(np.sum(counts > 0))
        naive_t_s = (total_routed * flops_per_row) / (eff_flops_per_s * 0.72) + (
            2.0 * active_experts * spec.launch_overhead_us * 1e-6
        )

        rows.append(
            ScaleSweepRow(
                num_tokens=n,
                total_routed=total_routed,
                bsr_padded_tokens=bsr_pad,
                bsr_pad_upper_bound=upper_bound,
                bsr_waste_pct=bsr_waste,
                cf10_drop_rate_pct=(drop10 / float(total_routed)) * 100.0,
                cf20_waste_pct=waste20,
                cf20_drop_rate_pct=(drop20 / float(total_routed)) * 100.0,
                bsr_time_ms=bsr_t_s * 1e3,
                cf20_time_ms=cf20_t_s * 1e3,
                naive_loop_time_ms=naive_t_s * 1e3,
                speedup_vs_cf20=cf20_t_s / bsr_t_s,
                speedup_vs_naive=naive_t_s / bsr_t_s,
            )
        )
    return rows


def run_fp64_parity_benchmark(
    num_tokens: int = 512,
    num_experts: int = 8,
    top_k: int = 2,
    d_model: int = 32,
    d_ffn: int = 64,
    block_size: int = 32,
    seed: int = 2026,
) -> Dict[str, MoEExecResult]:
    """Run exact FP64 parity comparison across Fixed-CF (1.0 & 2.0), Naive Loop, and MegaBlocks BSR."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((num_tokens, d_model), dtype=np.float64)
    w1 = rng.standard_normal((num_experts, d_model, d_ffn), dtype=np.float64) * 0.2
    w2 = rng.standard_normal((num_experts, d_ffn, d_model), dtype=np.float64) * 0.2
    e_ids, gates = generate_skewed_routing(num_tokens, num_experts, top_k, zipf_alpha=1.1, seed=seed)

    ref = dense_undropped_moe_fp64(x, w1, w2, e_ids, gates)
    return {
        "fixed_cap_1.0": fixed_capacity_moe_fp64(x, w1, w2, e_ids, gates, 1.0, ref, block_size),
        "fixed_cap_2.0": fixed_capacity_moe_fp64(x, w1, w2, e_ids, gates, 2.0, ref, block_size),
        "naive_expert_loop": naive_expert_loop_moe_fp64(x, w1, w2, e_ids, gates, ref, block_size),
        "megablocks_bsr_dmoe": megablocks_bsr_dmoe_fp64(x, w1, w2, e_ids, gates, ref, block_size),
    }


def print_summary() -> None:
    print("=== 1. Exact FP64 Parity & Drop/Padding Check (N=512, E=8, k=2, B=32) ===")
    for name, r in run_fp64_parity_benchmark().items():
        print(
            f"  {name:20s} | err={r.max_abs_err_vs_ref:.2e} | "
            f"drops={r.dropped_tokens:3d} ({r.drop_rate_pct:4.1f}%) | "
            f"pad={r.padded_tokens:4d} (<= {r.bsr_pad_upper_bound}, waste={r.padding_waste_pct:4.1f}%) | "
            f"launches={r.kernel_launches:2d}"
        )

    print("\n=== 2. Asymptotic Padding Waste & Speedup Sweep (E=64, k=2, B=128, Zipf alpha=1.1) ===")
    for r in simulate_scaling_sweep():
        print(
            f"  N={r.num_tokens:6d} (N*k={r.total_routed:6d}) | "
            f"BSR pad={r.bsr_padded_tokens:4d} <= {r.bsr_pad_upper_bound} (waste={r.bsr_waste_pct:5.2f}%) | "
            f"CF1.0 drops={r.cf10_drop_rate_pct:4.1f}% | "
            f"CF2.0 waste={r.cf20_waste_pct:4.1f}% (drops={r.cf20_drop_rate_pct:4.1f}%) | "
            f"speedup: {r.speedup_vs_cf20:.2f}x vs CF2.0, {r.speedup_vs_naive:.2f}x vs naive"
        )


if __name__ == "__main__":
    print_summary()
