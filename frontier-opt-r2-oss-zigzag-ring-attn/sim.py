"""
Exact numerical & performance simulator for Zig-Zag Striped Causal Ring Attention
extracted from `zhuzilin/ring-flash-attention` (`ring_flash_attn/zigzag_ring_flash_attn.py`
and `ring_flash_attn/utils.py`).

Compares:
  1. Full Causal Attention (exact FP64 reference).
  2. Contiguous Causal Ring Attention (rank r holds tokens `[2rc, (2r+2)c)`):
     - Rank P-1 performs `(4P-2)c^2 + c` causal pairs while rank 0 performs `2c^2 + c`.
     - Load imbalance (max/avg) approaches `2.0x` (wasting ~50% of cluster compute);
       max/min approaches `2P - 1` (127x at P=64).
  3. Zig-Zag Causal Ring Attention (rank r holds complementary chunks `(r, 2P-1-r)`):
     - Exact 3-branch ring schedule from `zigzag_ring_flash_attn_forward`:
         * step == 0:      causal=True  on (q_local, k_local, v_local)        [2c x 2c causal]
         * 1 <= step <= r: causal=False on (q_local, k_local[:c], v_local[:c]) [2c x c]
         * step > r:       causal=False on (q_local[c:], k_local, v_local)     [c x 2c] -> slice [c:]
     - Numerically stable online LSE merge (`_update_out_and_lse`, PR #34).
     - Exact FP64 parity (< 1e-12 max abs error) with full causal attention.
     - Exact `1.000x` load balance across all ranks AND every off-diagonal step.
     - ZERO extra ring KV communication bytes vs Contiguous Ring Attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ============================================================================
# 1. Exact FP64 Attention Primitives & Stable Online LSE Merge (PR #34)
# ============================================================================


def _block_attention_and_lse(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact FP64 scaled dot-product attention output and row-wise log-sum-exp.
    Shapes: q (Sq, D), k (Sk, D), v (Sk, D) -> out (Sq, D), lse (Sq, 1).
    """
    sq, d = q.shape
    sk = k.shape[0]
    scale = 1.0 / math.sqrt(float(d))
    scores = (q @ k.T) * scale  # (Sq, Sk)
    if causal:
        assert sq == sk, "causal=True requires square local block (Sq == Sk)"
        mask = np.triu(np.ones((sq, sk), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)

    row_max = np.max(scores, axis=-1, keepdims=True)
    shifted = scores - row_max
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    lse = row_max + np.log(sum_exp)
    probs = exp_s / sum_exp
    out = probs @ v
    return out, lse


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-safe FP64 sigmoid."""
    pos = x >= 0.0
    z = np.empty_like(x)
    z[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    z[~pos] = ex / (1.0 + ex)
    return z


def _stable_logsigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-safe FP64 log(sigmoid(x)) = -logaddexp(0, -x)."""
    return -np.logaddexp(0.0, -x)


def update_out_and_lse(
    out: Optional[np.ndarray],
    lse: Optional[np.ndarray],
    block_out: np.ndarray,
    block_lse: np.ndarray,
    row_slice: Optional[slice] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact FP64 implementation of `zhuzilin/ring-flash-attention` `utils.py`
    `_update_out_and_lse` (PR #34):
        out = out - sigmoid(block_lse - lse) * (out - block_out)
        lse = lse - logsigmoid(lse - block_lse)
    """
    if out is None or lse is None:
        assert row_slice is None, "First online LSE update must not be sliced"
        return block_out.copy(), block_lse.copy()

    if row_slice is None:
        w = _stable_sigmoid(block_lse - lse)
        new_out = out - w * (out - block_out)
        new_lse = lse - _stable_logsigmoid(lse - block_lse)
        return new_out, new_lse

    out = out.copy()
    lse = lse.copy()
    sub_out = out[row_slice]
    sub_lse = lse[row_slice]
    w = _stable_sigmoid(block_lse - sub_lse)
    out[row_slice] = sub_out - w * (sub_out - block_out)
    lse[row_slice] = sub_lse - _stable_logsigmoid(sub_lse - block_lse)
    return out, lse


def full_causal_attention_fp64(
    q: np.ndarray, k: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Exact FP64 single-device full causal attention reference."""
    out, _ = _block_attention_and_lse(q, k, v, causal=True)
    return out


# ============================================================================
# 2. Multi-Rank Ring Attention Simulators (Contiguous vs Zig-Zag)
# ============================================================================


@dataclass(frozen=True)
class RingRunResult:
    algorithm: str
    world_size: int
    seq_len: int
    head_dim: int
    output: np.ndarray
    max_abs_err_vs_full: float
    per_rank_causal_pairs: Tuple[int, ...]
    per_step_max_pairs: Tuple[int, ...]
    total_causal_pairs: int
    ring_kv_tokens_sent_per_rank: int
    load_imbalance_max_over_avg: float
    load_imbalance_max_over_min: float


def contiguous_ring_attention_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    world_size: int,
    ref_out: Optional[np.ndarray] = None,
) -> RingRunResult:
    """
    Simulate all `P = world_size` ranks executing Contiguous Causal Ring Attention
    with clockwise KV ring passing and online LSE merge.
    """
    n, d = q.shape
    assert n % (2 * world_size) == 0, "seq_len must be divisible by 2 * world_size"
    block_len = n // world_size  # = 2c

    # Contiguous shards: rank r owns [r * block_len, (r + 1) * block_len)
    q_shards = [q[r * block_len : (r + 1) * block_len] for r in range(world_size)]
    k_curr = [k[r * block_len : (r + 1) * block_len] for r in range(world_size)]
    v_curr = [v[r * block_len : (r + 1) * block_len] for r in range(world_size)]
    # Track which source rank's KV each rank currently holds
    kv_owner = list(range(world_size))

    outs: List[Optional[np.ndarray]] = [None] * world_size
    lses: List[Optional[np.ndarray]] = [None] * world_size
    rank_pairs = [0] * world_size
    step_max_pairs: List[int] = []

    for step in range(world_size):
        step_pairs_r = [0] * world_size
        for r in range(world_size):
            src = kv_owner[r]
            if src == r:
                b_out, b_lse = _block_attention_and_lse(
                    q_shards[r], k_curr[r], v_curr[r], causal=True
                )
                outs[r], lses[r] = update_out_and_lse(outs[r], lses[r], b_out, b_lse)
                pairs = (block_len * (block_len + 1)) // 2
                rank_pairs[r] += pairs
                step_pairs_r[r] = pairs
            elif src < r:
                b_out, b_lse = _block_attention_and_lse(
                    q_shards[r], k_curr[r], v_curr[r], causal=False
                )
                outs[r], lses[r] = update_out_and_lse(outs[r], lses[r], b_out, b_lse)
                pairs = block_len * block_len
                rank_pairs[r] += pairs
                step_pairs_r[r] = pairs
            else:
                # src > r: entirely masked out by causality -> rank r sits IDLE!
                step_pairs_r[r] = 0

        step_max_pairs.append(max(step_pairs_r))

        if step + 1 != world_size:
            # Clockwise ring pass: rank r sends to (r + 1) % P, receives from (r - 1) % P
            k_curr = [k_curr[(r - 1) % world_size] for r in range(world_size)]
            v_curr = [v_curr[(r - 1) % world_size] for r in range(world_size)]
            kv_owner = [kv_owner[(r - 1) % world_size] for r in range(world_size)]

    full_out = np.concatenate([o for o in outs if o is not None], axis=0)
    err = float(np.max(np.abs(full_out - ref_out))) if ref_out is not None else 0.0
    avg_p = sum(rank_pairs) / float(world_size)
    return RingRunResult(
        algorithm="contiguous_ring",
        world_size=world_size,
        seq_len=n,
        head_dim=d,
        output=full_out,
        max_abs_err_vs_full=err,
        per_rank_causal_pairs=tuple(rank_pairs),
        per_step_max_pairs=tuple(step_max_pairs),
        total_causal_pairs=sum(rank_pairs),
        ring_kv_tokens_sent_per_rank=(world_size - 1) * block_len,
        load_imbalance_max_over_avg=max(rank_pairs) / avg_p,
        load_imbalance_max_over_min=max(rank_pairs) / float(min(rank_pairs)),
    )


def zigzag_ring_attention_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    world_size: int,
    ref_out: Optional[np.ndarray] = None,
) -> RingRunResult:
    """
    Simulate all `P = world_size` ranks executing Zig-Zag Striped Causal Ring Attention
    using the exact 3-branch dispatch from `zhuzilin/ring-flash-attention`
    (`ring_flash_attn/zigzag_ring_flash_attn.py`).
    """
    n, d = q.shape
    assert n % (2 * world_size) == 0, "seq_len must be divisible by 2 * world_size"
    c = n // (2 * world_size)  # block_seq_len = q_local.shape[0] // 2

    # Split into 2P chunks of size c; rank r gets (chunk_r, chunk_{2P - 1 - r})
    q_chunks = [q[i * c : (i + 1) * c] for i in range(2 * world_size)]
    k_chunks = [k[i * c : (i + 1) * c] for i in range(2 * world_size)]
    v_chunks = [v[i * c : (i + 1) * c] for i in range(2 * world_size)]

    q_local = [
        np.concatenate([q_chunks[r], q_chunks[2 * world_size - 1 - r]], axis=0)
        for r in range(world_size)
    ]
    k_curr = [
        np.concatenate([k_chunks[r], k_chunks[2 * world_size - 1 - r]], axis=0)
        for r in range(world_size)
    ]
    v_curr = [
        np.concatenate([v_chunks[r], v_chunks[2 * world_size - 1 - r]], axis=0)
        for r in range(world_size)
    ]

    outs: List[Optional[np.ndarray]] = [None] * world_size
    lses: List[Optional[np.ndarray]] = [None] * world_size
    rank_pairs = [0] * world_size
    step_max_pairs: List[int] = []

    for step in range(world_size):
        step_pairs_r = [0] * world_size
        for r in range(world_size):
            if step == 0:
                # Both own chunks: causal=True on [chunk_r, chunk_{2P-1-r}]
                b_out, b_lse = _block_attention_and_lse(
                    q_local[r], k_curr[r], v_curr[r], causal=True
                )
                outs[r], lses[r] = update_out_and_lse(outs[r], lses[r], b_out, b_lse)
                pairs = (2 * c * (2 * c + 1)) // 2
            elif step <= r:
                # src = r - step < r: chunk_src precedes BOTH own chunks; chunk_{2P-1-src} is after BOTH
                b_out, b_lse = _block_attention_and_lse(
                    q_local[r], k_curr[r][:c], v_curr[r][:c], causal=False
                )
                outs[r], lses[r] = update_out_and_lse(outs[r], lses[r], b_out, b_lse)
                pairs = (2 * c) * c
            else:
                # src = r - step + P > r: BOTH src chunks lie strictly between chunk_r and chunk_{2P-1-r}
                b_out, b_lse = _block_attention_and_lse(
                    q_local[r][c:], k_curr[r], v_curr[r], causal=False
                )
                outs[r], lses[r] = update_out_and_lse(
                    outs[r], lses[r], b_out, b_lse, row_slice=slice(c, None)
                )
                pairs = c * (2 * c)

            rank_pairs[r] += pairs
            step_pairs_r[r] = pairs

        step_max_pairs.append(max(step_pairs_r))

        if step + 1 != world_size:
            k_curr = [k_curr[(r - 1) % world_size] for r in range(world_size)]
            v_curr = [v_curr[(r - 1) % world_size] for r in range(world_size)]

    # Unshuffle 2P chunks back into canonical sequence order
    out_chunks: List[Optional[np.ndarray]] = [None] * (2 * world_size)
    for r in range(world_size):
        r_out = outs[r]
        assert r_out is not None
        out_chunks[r] = r_out[:c]
        out_chunks[2 * world_size - 1 - r] = r_out[c:]
    full_out = np.concatenate([ch for ch in out_chunks if ch is not None], axis=0)

    err = float(np.max(np.abs(full_out - ref_out))) if ref_out is not None else 0.0
    avg_p = sum(rank_pairs) / float(world_size)
    return RingRunResult(
        algorithm="zigzag_ring",
        world_size=world_size,
        seq_len=n,
        head_dim=d,
        output=full_out,
        max_abs_err_vs_full=err,
        per_rank_causal_pairs=tuple(rank_pairs),
        per_step_max_pairs=tuple(step_max_pairs),
        total_causal_pairs=sum(rank_pairs),
        ring_kv_tokens_sent_per_rank=(world_size - 1) * (2 * c),
        load_imbalance_max_over_avg=max(rank_pairs) / avg_p,
        load_imbalance_max_over_min=max(rank_pairs) / float(min(rank_pairs)),
    )


# ============================================================================
# 3. Cluster Scaling & Step-Time Speedup Model (P = 2..64 GPUs)
# ============================================================================


@dataclass(frozen=True)
class ClusterHardwareSpec:
    """Calibrated H100/B200 ring-attention cluster model."""

    seq_len_per_gpu: int = 8192  # Scales total context N = P * 8192 (16K at P=2 .. 512K at P=64)
    num_heads: int = 32
    head_dim: int = 128
    dtype_bytes: int = 2  # BF16/FP16
    gpu_tflops: float = 989.0  # H100 SXM BF16 Tensor Core peak
    kernel_mfu: float = 0.65  # FlashAttention-2/3 sustained utilization
    ring_link_bw_gbps: float = 450.0  # NVLink / multi-rail IB unidirectional ring BW (GB/s)
    ring_step_latency_us: float = 8.0  # Fixed NCCL P2P launch/sync overhead per step


@dataclass(frozen=True)
class ScalingRow:
    world_size: int
    total_seq_len: int
    contig_imbalance_max_avg: float
    contig_imbalance_max_min: float
    zigzag_imbalance_max_avg: float
    zigzag_imbalance_max_min: float
    comm_ratio_zigzag_over_contig: float
    contig_step_time_ms: float
    zigzag_step_time_ms: float
    step_time_speedup: float
    contig_compute_waste_pct: float


def simulate_cluster_scaling(
    world_sizes: Sequence[int] = (2, 4, 8, 16, 32, 64),
    spec: ClusterHardwareSpec = ClusterHardwareSpec(),
) -> List[ScalingRow]:
    """
    Evaluate exact causal FLOPs, load imbalance, ring KV communication overlap,
    and synchronized forward+backward step time across P = 2..64 GPUs.
    """
    rows: List[ScalingRow] = []
    effective_flops_per_s = spec.gpu_tflops * 1e12 * spec.kernel_mfu
    # Forward + backward attention FLOPs per causal (q, k) pair across all heads:
    # Fwd = 4 * H * d, Bwd = 2.5 * Fwd -> total 14 * H * d FLOPs per causal pair
    flops_per_pair = 14.0 * spec.num_heads * spec.head_dim

    for p in world_sizes:
        n = p * spec.seq_len_per_gpu
        c = n // (2 * p)  # = seq_len_per_gpu // 2
        block_len = 2 * c

        # Exact per-rank causal pairs for every rank r in 0..p-1
        contig_rank_pairs = [
            ((block_len * (block_len + 1)) // 2) + r * (block_len * block_len)
            for r in range(p)
        ]
        zigzag_rank_pairs = [
            ((2 * c * (2 * c + 1)) // 2) + (p - 1) * (2 * c * c)
            for _ in range(p)
        ]

        # Ring KV communication time per step (send K and V of length 2c, plus dK/dV in bwd -> 2x)
        kv_bytes_per_step = 2.0 * (2.0 * block_len * spec.num_heads * spec.head_dim * spec.dtype_bytes)
        comm_time_per_step_s = (
            kv_bytes_per_step / (spec.ring_link_bw_gbps * 1e9)
            + spec.ring_step_latency_us * 1e-6
        )

        # Synchronized ring step time: in each step, all ranks wait for max(step_compute, step_comm)
        # Contiguous: at step 0, all ranks do causal (2c x 2c); at step s in 1..p-1, ranks with
        # src = (r - s) % p < r (which exists for all s <= p-1 on rank p-1!) do full (2c x 2c)!
        # So in contiguous ring, rank p-1 is busy on EVERY step (1 causal + (p-1) full blocks),
        # while rank 0 is IDLE for ALL (p-1) off-diagonal steps!
        contig_step_s = 0.0
        zigzag_step_s = 0.0
        for step in range(p):
            has_comm = step + 1 != p
            c_comm = comm_time_per_step_s if has_comm else 0.0

            # Contiguous step max pairs across ranks
            if step == 0:
                c_pairs = (block_len * (block_len + 1)) // 2
            else:
                # At least rank p-1 has src = p - 1 - step < p - 1 -> full block_len^2 work
                c_pairs = block_len * block_len
            contig_step_s += max((c_pairs * flops_per_pair) / effective_flops_per_s, c_comm)

            # Zig-Zag step max pairs across ranks (IDENTICAL across all ranks!)
            if step == 0:
                z_pairs = (2 * c * (2 * c + 1)) // 2
            else:
                z_pairs = 2 * c * c  # Half of contiguous block_len^2 = 4*c^2!
            zigzag_step_s += max((z_pairs * flops_per_pair) / effective_flops_per_s, c_comm)

        avg_contig = sum(contig_rank_pairs) / float(p)
        avg_zigzag = sum(zigzag_rank_pairs) / float(p)
        c_max_avg = max(contig_rank_pairs) / avg_contig
        c_max_min = max(contig_rank_pairs) / float(min(contig_rank_pairs))
        z_max_avg = max(zigzag_rank_pairs) / avg_zigzag
        z_max_min = max(zigzag_rank_pairs) / float(min(zigzag_rank_pairs))
        # Wasted cluster compute fraction in contiguous = 1 - (avg / max)
        waste_pct = (1.0 - (avg_contig / float(max(contig_rank_pairs)))) * 100.0

        rows.append(
            ScalingRow(
                world_size=p,
                total_seq_len=n,
                contig_imbalance_max_avg=c_max_avg,
                contig_imbalance_max_min=c_max_min,
                zigzag_imbalance_max_avg=z_max_avg,
                zigzag_imbalance_max_min=z_max_min,
                comm_ratio_zigzag_over_contig=1.0,
                contig_step_time_ms=contig_step_s * 1e3,
                zigzag_step_time_ms=zigzag_step_s * 1e3,
                step_time_speedup=contig_step_s / zigzag_step_s,
                contig_compute_waste_pct=waste_pct,
            )
        )
    return rows


def run_numerical_parity_suite(seed: int = 2026) -> List[Tuple[int, int, int, float, float, float, float]]:
    """
    Verify exact FP64 numerical parity (< 1e-12) between Full Causal Attention,
    Contiguous Ring Attention, and Zig-Zag Ring Attention across multiple (P, N, D).
    """
    rng = np.random.default_rng(seed)
    configs = [
        (2, 64, 32),
        (4, 128, 32),
        (8, 256, 32),
        (16, 256, 16),
    ]
    results = []
    for p, n, d in configs:
        q = rng.standard_normal((n, d), dtype=np.float64)
        k = rng.standard_normal((n, d), dtype=np.float64)
        v = rng.standard_normal((n, d), dtype=np.float64)
        ref = full_causal_attention_fp64(q, k, v)
        res_c = contiguous_ring_attention_fp64(q, k, v, p, ref_out=ref)
        res_z = zigzag_ring_attention_fp64(q, k, v, p, ref_out=ref)
        results.append(
            (
                p,
                n,
                d,
                res_c.max_abs_err_vs_full,
                res_z.max_abs_err_vs_full,
                res_c.load_imbalance_max_over_avg,
                res_z.load_imbalance_max_over_avg,
            )
        )
    return results


def print_summary() -> None:
    print("=== 1. Exact FP64 Numerical Parity vs Full Causal Attention ===")
    for p, n, d, err_c, err_z, imb_c, imb_z in run_numerical_parity_suite():
        print(
            f"  P={p:2d}, N={n:3d}, D={d:2d} | "
            f"contig_err={err_c:.2e} (imb={imb_c:.3f}x) | "
            f"zigzag_err={err_z:.2e} (imb={imb_z:.3f}x)"
        )

    print("\n=== 2. P = 2..64 GPU Cluster Scaling (8192 tokens/GPU, H100 SXM) ===")
    for r in simulate_cluster_scaling():
        print(
            f"  P={r.world_size:2d} (N={r.total_seq_len:6d}) | "
            f"contig_imb={r.contig_imbalance_max_avg:.3f}x (max/min={r.contig_imbalance_max_min:5.1f}x, waste={r.contig_compute_waste_pct:4.1f}%) | "
            f"zigzag_imb={r.zigzag_imbalance_max_avg:.3f}x | "
            f"comm_ratio={r.comm_ratio_zigzag_over_contig:.3f}x | "
            f"time: {r.contig_step_time_ms:6.2f}ms -> {r.zigzag_step_time_ms:6.2f}ms ({r.step_time_speedup:.3f}x speedup)"
        )


if __name__ == "__main__":
    print_summary()
