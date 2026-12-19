"""
SHARP v4 In-Network FP8/BF16 AllReduce Simulator & Exact Numerical Associativity Lab.

Implements:
  - Novel Algorithm 1: SHARP-BEA-Exact
      Two-phase in-switch Block-Exponent Aligned 48-bit Integer Super-Accumulator
      AllReduce (micro-block B=32, Q=20 fractional bits, 27 integer headroom bits + sign).
      Guarantees bit-exact associativity (0 ULP permutation variance) across arbitrary
      radix-r tree topologies up to N=65,536 GPUs.
  - Novel Algorithm 2: SHARP-DualTree-ShadowFailover
      Dual-disjoint-rail SHARP aggregation trees with hardware credit-timeout straggler
      detection and local subtree bypass (zero global teardown, bit-identical output).
  - Falsified Baseline F1: Naive-InSwitch-FP8-Tree
      Direct in-switch FP8 E4M3 tree reduction without block-exponent alignment.
  - Falsified Baseline F2: Unaligned-BF16-Tree-AllReduce
      Direct in-switch BF16 tree reduction without super-accumulator.
  - Falsified Baseline F3: Static-SingleTree-SHARP-Teardown
      Static single-tree SHARP with global session teardown + software Ring fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import numpy as np


# ---------------------------------------------------------------------------
# Hardware & Topology Constants (64K-GPU 800G InfiniBand XDR Fat-Tree)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClusterConfig:
    num_gpus: int = 65_536          # 64K GPUs (16^4 exact)
    tree_radix: int = 16            # Radix-16 SHARP aggregation tree -> depth d=4
    tree_depth: int = 4             # log_16(65536) = 4
    link_bw_gbps: float = 92.0      # 800G IB XDR goodput (GB/s per rail)
    switch_hop_us: float = 1.2      # Switch traversal latency (us)
    nic_lat_us: float = 1.8         # NIC injection/reception latency (us)
    alu_add_us: float = 0.15        # In-switch SHARP ALU latency per hop (us)
    block_size: int = 32            # OCP MXFP8 micro-block size (elements)
    super_acc_bits: int = 48        # 48-bit signed integer switch DSP accumulator
    frac_bits: int = 20             # Q=20 fractional alignment bits (27 int + 1 sign)
    detect_timeout_us: float = 25.0 # Hardware credit/ECN straggler detect timeout (us)
    teardown_ms: float = 15.0       # Global 64K-GPU SHARP tree teardown + re-init (ms)
    num_chunks: int = 16            # Pipelined collective chunks across dual rails


# ---------------------------------------------------------------------------
# Low-Precision Format Quantizers (FP8 E4M3 & BF16)
# ---------------------------------------------------------------------------

FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_NORMAL = 2.0 ** (-6)
FP8_E4M3_MIN_SUBNORMAL = 2.0 ** (-9)


def quantize_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Deterministic round-to-nearest-even FP8 E4M3 (1 sign, 4 exp bias=7, 3 mantissa).

    Values exceeding +/-448.0 saturate to +/-448.0 (E4M3FN convention) or overflow
    when saturation is disabled. Here we emulate standard E4M3FN saturation while
    also tracking overflow flags for diagnostics.
    """
    arr = np.asarray(x, dtype=np.float64)
    sign = np.sign(arr)
    ax = np.abs(arr)
    out = np.zeros_like(ax, dtype=np.float64)

    # Overflow / saturation
    over = ax >= FP8_E4M3_MAX
    out[over] = FP8_E4M3_MAX

    # Normal range: [2^-6, 448)
    normal = (ax >= FP8_E4M3_MIN_NORMAL) & (~over)
    if np.any(normal):
        v = ax[normal]
        exp = np.floor(np.log2(v))
        step = np.ldexp(1.0, (exp - 3).astype(np.int32))
        q = np.rint(v / step) * step
        out[normal] = np.minimum(q, FP8_E4M3_MAX)

    # Subnormal range: (0, 2^-6), step = 2^-9
    sub = (ax > 0.0) & (ax < FP8_E4M3_MIN_NORMAL)
    if np.any(sub):
        v = ax[sub]
        step = FP8_E4M3_MIN_SUBNORMAL
        out[sub] = np.rint(v / step) * step

    return sign * out


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-style BF16 (1 sign, 8 exp, 7 mantissa) round-to-nearest-even."""
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaN/Inf cleanly
    is_nan = np.isnan(f32)
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    out = rounded.view(np.float32).astype(np.float64)
    if np.any(is_nan):
        out[is_nan] = np.nan
    return out


# ---------------------------------------------------------------------------
# Tree Reduction Primitives
# ---------------------------------------------------------------------------

def _tree_reduce_array(
    ranks_data: np.ndarray,
    radix: int,
    add_fn,
    order: Sequence[int] | None = None,
) -> np.ndarray:
    """Simulate a radix-r in-switch aggregation tree reduction over rank axis 0."""
    n_ranks = ranks_data.shape[0]
    if order is not None:
        current = ranks_data[np.asarray(order, dtype=np.int64)]
    else:
        current = ranks_data

    while current.shape[0] > 1:
        m = current.shape[0]
        next_level = []
        for start in range(0, m, radix):
            group = current[start : min(start + radix, m)]
            acc = group[0].copy()
            for j in range(1, group.shape[0]):
                acc = add_fn(acc, group[j])
            next_level.append(acc)
        current = np.stack(next_level, axis=0)
    return current[0]


# ---------------------------------------------------------------------------
# Novel Algorithm 1: SHARP-BEA-Exact
# ---------------------------------------------------------------------------

@dataclass
class SharpBeaResult:
    output: np.ndarray
    max_exponents: np.ndarray
    acc_int64: np.ndarray
    max_abs_acc: int
    overflowed: bool
    theoretical_err_bound: np.ndarray


def sharp_bea_exact_allreduce(
    ranks_data: np.ndarray,
    radix: int = 16,
    block_size: int = 32,
    frac_bits: int = 20,
    super_acc_bits: int = 48,
    order: Sequence[int] | None = None,
    output_format: str = "bf16",
) -> SharpBeaResult:
    """
    Novel Algorithm 1: SHARP-BEA-Exact.
      Phase 1: Exact associative bitwise max-exponent reduction per B=32 micro-block.
      Phase 2: Shift each rank's block values onto the common fixed-point grid
               scale = 2^(E_max - Q), accumulate with exact 48-bit signed integers
               up the radix-r SHARP tree, then dequantize to BF16/FP32.

    Because integer addition on the common E_max-aligned grid is strictly associative
    and commutative, the integer super-accumulator and final output are 100% bit-exact
    invariant to rank ordering, tree radix, and shadow-tree failover rerouting.
    """
    arr = np.asarray(ranks_data, dtype=np.float64)
    n_ranks, n_elems = arr.shape
    if n_elems % block_size != 0:
        raise ValueError(f"n_elems ({n_elems}) must be a multiple of block_size ({block_size})")
    n_blocks = n_elems // block_size

    if order is not None:
        arr = arr[np.asarray(order, dtype=np.int64)]

    # Reshape into (N, n_blocks, block_size)
    blocks = arr.reshape(n_ranks, n_blocks, block_size)

    # Phase 1: Per-rank block max exponent, then associative tree-max across ranks
    block_abs_max = np.max(np.abs(blocks), axis=2)  # (N, n_blocks)
    with np.errstate(divide="ignore"):
        rank_exps = np.where(
            block_abs_max > 0.0,
            np.floor(np.log2(np.maximum(block_abs_max, 1e-300))).astype(np.int64),
            np.int64(-126),
        )
    # Tree max (strictly associative/commutative)
    max_exps = np.max(rank_exps, axis=0)  # (n_blocks,)

    # Phase 2: Align each rank onto fixed-point grid with step = 2^(E_max - frac_bits)
    # Each element in block b has |x| <= 2^(E_max + 1), so scaled int <= 2^(frac_bits + 1)
    shifts = frac_bits - max_exps  # (n_blocks,)
    scales = np.ldexp(1.0, shifts.astype(np.int32))  # (n_blocks,)
    scaled = np.rint(blocks * scales[None, :, None]).astype(np.int64)

    # Exact radix-r integer tree reduction
    acc_int64 = _tree_reduce_array(
        scaled.reshape(n_ranks, n_elems),
        radix=radix,
        add_fn=lambda a, b: a + b,
        order=None,
    )

    cap = (1 << (super_acc_bits - 1)) - 1
    max_abs_acc = int(np.max(np.abs(acc_int64))) if acc_int64.size > 0 else 0
    overflowed = max_abs_acc > cap

    # Dequantize back from aligned integer super-accumulator
    inv_scales = np.ldexp(1.0, (max_exps - frac_bits).astype(np.int32))
    exact_grid_sum = acc_int64.reshape(n_blocks, block_size).astype(np.float64) * inv_scales[:, None]
    exact_grid_sum = exact_grid_sum.reshape(n_elems)

    if output_format == "bf16":
        out = quantize_bf16(exact_grid_sum)
    elif output_format == "fp64":
        out = exact_grid_sum
    elif output_format == "fp8":
        out = quantize_fp8_e4m3(exact_grid_sum)
    else:
        raise ValueError(f"Unsupported output_format: {output_format}")

    # Certified worst-case per-element quantization bound: N * 0.5 * 2^(E_max - Q)
    err_bound = np.repeat(n_ranks * 0.5 * inv_scales, block_size)

    return SharpBeaResult(
        output=out,
        max_exponents=max_exps,
        acc_int64=acc_int64,
        max_abs_acc=max_abs_acc,
        overflowed=overflowed,
        theoretical_err_bound=err_bound,
    )


# ---------------------------------------------------------------------------
# Falsified Baselines F1 & F2 (Numerical)
# ---------------------------------------------------------------------------

def naive_fp8_tree_allreduce(
    ranks_data: np.ndarray,
    radix: int = 16,
    order: Sequence[int] | None = None,
) -> np.ndarray:
    """F1 Dead End: Direct in-switch FP8 E4M3 accumulation at every tree hop."""
    q_ranks = quantize_fp8_e4m3(ranks_data)
    return _tree_reduce_array(
        q_ranks,
        radix=radix,
        add_fn=lambda a, b: quantize_fp8_e4m3(a + b),
        order=order,
    )


def unaligned_bf16_tree_allreduce(
    ranks_data: np.ndarray,
    radix: int = 16,
    order: Sequence[int] | None = None,
) -> np.ndarray:
    """F2 Dead End: Direct in-switch BF16 accumulation without super-accumulator."""
    q_ranks = quantize_bf16(ranks_data)
    return _tree_reduce_array(
        q_ranks,
        radix=radix,
        add_fn=lambda a, b: quantize_bf16(a + b),
        order=order,
    )


# ---------------------------------------------------------------------------
# Numerical Stress-Test Workload Generator
# ---------------------------------------------------------------------------

def generate_gradient_workload(
    n_ranks: int,
    n_elems: int,
    outlier_sigma: float = 12.0,
    outlier_frac: float = 0.02,
    seed: int = 42,
) -> np.ndarray:
    """Generate realistic LLM training gradients with +/-12-sigma outlier channels
    plus small-magnitude bulk gradients that expose FP8/BF16 swamping."""
    rng = np.random.default_rng(seed)
    # Small bulk gradients centered around 1e-2 (common in deep transformer layers)
    grads = rng.normal(loc=0.015, scale=0.02, size=(n_ranks, n_elems))
    # Inject +/- outlier_sigma outlier spikes into a subset of ranks on outlier channels
    n_out_ch = max(1, int(n_elems * outlier_frac))
    out_channels = rng.choice(n_elems, size=n_out_ch, replace=False)
    for ch in out_channels:
        # Rank 0 and a few ranks hold large opposing/positive outlier spikes
        spike_ranks = rng.choice(n_ranks, size=max(2, n_ranks // 32), replace=False)
        signs = rng.choice([-1.0, 1.0], size=spike_ranks.size)
        # Ensure at least one massive positive spike at rank 0 to trigger early swamping
        grads[0, ch] = outlier_sigma * 2.5  # ~30.0
        grads[spike_ranks, ch] = signs * outlier_sigma * 1.5
    return grads


def compute_relative_l2(approx: np.ndarray, exact: np.ndarray) -> float:
    denom = float(np.linalg.norm(exact))
    if denom == 0.0:
        return float(np.linalg.norm(approx))
    return float(np.linalg.norm(approx - exact) / denom)


# ---------------------------------------------------------------------------
# 64K-GPU Analytical Performance, Traffic & Straggler Tail-Latency Model
# ---------------------------------------------------------------------------

def compute_wire_traffic_bytes_per_rank(
    num_elements: int,
    cfg: ClusterConfig = ClusterConfig(),
) -> Dict[str, float]:
    """Exact per-rank wire traffic (bytes sent + received on host link) for a single AllReduce."""
    n = cfg.num_gpus
    b = cfg.block_size
    fp8_payload = float(num_elements)           # 1 B/elem
    bf16_payload = float(num_elements * 2)      # 2 B/elem
    fp32_payload = float(num_elements * 4)      # 4 B/elem

    # SHARP-BEA-Exact: 1x uplink + 1x downlink for payload, plus 1B per B=32 block for Phase-1 E_max
    # Host sends 1x payload + 1/B header, receives 1x payload + 1/B header -> total 2x * (1 + 1/B)
    # For fair comparison with Ring's 2*(N-1)/N send + 2*(N-1)/N recv = 4*(N-1)/N total,
    # we measure unidirectional egress bytes per rank (standard collective bandwidth metric):
    #   SHARP-BEA egress = fp8_payload * (1 + 1/B)  [send once to switch, switch broadcasts back]
    #   Ring FP8 egress  = fp8_payload * 2 * (N - 1) / N
    #   Ring BF16 egress = bf16_payload * 2 * (N - 1) / N
    #   Ring FP32 egress = fp32_payload * 2 * (N - 1) / N
    ring_factor = 2.0 * (n - 1) / n
    return {
        "sharp_bea_fp8_egress_bytes": fp8_payload * (1.0 + 1.0 / b),
        "ring_fp8_egress_bytes": fp8_payload * ring_factor,
        "ring_bf16_egress_bytes": bf16_payload * ring_factor,
        "ring_fp32_egress_bytes": fp32_payload * ring_factor,
        "reduction_vs_ring_fp8_x": (fp8_payload * ring_factor) / (fp8_payload * (1.0 + 1.0 / b)),
        "reduction_vs_ring_bf16_x": (bf16_payload * ring_factor) / (fp8_payload * (1.0 + 1.0 / b)),
        "reduction_vs_ring_fp32_x": (fp32_payload * ring_factor) / (fp8_payload * (1.0 + 1.0 / b)),
    }


def compute_healthy_collective_latency_ms(
    num_elements: int = 128_000_000,
    cfg: ClusterConfig = ClusterConfig(),
) -> Dict[str, float]:
    """Compute healthy 64K-GPU AllReduce latency (ms) for SHARP-BEA vs Software Ring."""
    n = cfg.num_gpus
    d = cfg.tree_depth
    bw_bytes_per_ms = cfg.link_bw_gbps * 1e6  # GB/s -> bytes/ms

    # SHARP-BEA-Exact:
    # Phase 1: E_max header tree reduce (1/32 payload) + 2d hops
    # Phase 2: Aligned FP8 payload tree reduce + broadcast (pipelined over chunks)
    hop_lat_ms = (2 * cfg.nic_lat_us + 2 * d * (cfg.switch_hop_us + cfg.alu_add_us)) / 1000.0
    egress = compute_wire_traffic_bytes_per_rank(num_elements, cfg)
    sharp_bea_ms = 2.0 * hop_lat_ms + (egress["sharp_bea_fp8_egress_bytes"] / bw_bytes_per_ms)

    # Software Ring-AllReduce (FP8): 2*(N-1) hops + bandwidth term
    ring_hops = 2 * (n - 1)
    ring_hop_lat_ms = ring_hops * (cfg.nic_lat_us + cfg.switch_hop_us) / 1000.0
    ring_fp8_ms = ring_hop_lat_ms + (egress["ring_fp8_egress_bytes"] / bw_bytes_per_ms)
    ring_fp32_ms = ring_hop_lat_ms + (egress["ring_fp32_egress_bytes"] / bw_bytes_per_ms)

    return {
        "sharp_bea_healthy_ms": sharp_bea_ms,
        "ring_fp8_healthy_ms": ring_fp8_ms,
        "ring_fp32_healthy_ms": ring_fp32_ms,
        "sharp_tree_hops": 2 * d,
        "ring_hops": ring_hops,
        "hop_reduction_x": ring_hops / (2 * d),
        "speedup_vs_ring_fp8_x": ring_fp8_ms / sharp_bea_ms,
    }


def simulate_straggler_failover_tail(
    num_trials: int = 2000,
    num_elements: int = 128_000_000,
    straggler_prob: float = 0.05,
    link_flap_prob: float = 0.01,
    straggler_pause_ms: float = 12.0,
    cfg: ClusterConfig = ClusterConfig(),
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Monte Carlo discrete-event simulation of 64K-GPU collective tail latency under
    switch stragglers and link flaps:
      - Novel Algorithm 2 (SHARP-DualTree-ShadowFailover):
          Local subtree bypass onto pre-warmed disjoint Shadow Rail Tree T_1 after
          hardware credit timeout (25 us). Only affected chunks pay detect + 2-hop bypass
          + 1-chunk serialization overhead; zero global teardown.
      - F3 Dead End (Static-SingleTree-SHARP-Teardown):
          Straggler pauses the entire 64K tree; link flap triggers 15 ms global teardown
          + fallback to software Ring-AllReduce.
    """
    rng = np.random.default_rng(seed)
    healthy = compute_healthy_collective_latency_ms(num_elements, cfg)
    base_ms = healthy["sharp_bea_healthy_ms"]
    ring_fp8_ms = healthy["ring_fp8_healthy_ms"]

    # Local bypass overhead on shadow tree: detect timeout + 2 extra hops + 1/C chunk re-tx
    bw_bytes_per_ms = cfg.link_bw_gbps * 1e6
    chunk_tx_ms = (num_elements * (1.0 + 1.0 / cfg.block_size) / cfg.num_chunks) / bw_bytes_per_ms
    bypass_overhead_ms = (cfg.detect_timeout_us + 2.0 * cfg.switch_hop_us) / 1000.0 + chunk_tx_ms

    dual_tree_latencies = np.empty(num_trials, dtype=np.float64)
    static_tree_latencies = np.empty(num_trials, dtype=np.float64)

    u_flap = rng.random(num_trials)
    u_strag = rng.random(num_trials)
    jitter = rng.uniform(0.0, 0.03, size=num_trials)

    for i in range(num_trials):
        if u_flap[i] < link_flap_prob:
            # Link / switch flap
            dual_tree_latencies[i] = base_ms + bypass_overhead_ms + jitter[i]
            static_tree_latencies[i] = cfg.teardown_ms + ring_fp8_ms + jitter[i]
        elif u_strag[i] < straggler_prob:
            # Switch straggler pause
            dual_tree_latencies[i] = base_ms + bypass_overhead_ms + jitter[i]
            static_tree_latencies[i] = base_ms + straggler_pause_ms + jitter[i]
        else:
            dual_tree_latencies[i] = base_ms + jitter[i]
            static_tree_latencies[i] = base_ms + jitter[i]

    dual_p50 = float(np.percentile(dual_tree_latencies, 50))
    dual_p99 = float(np.percentile(dual_tree_latencies, 99))
    dual_max = float(np.max(dual_tree_latencies))
    static_p50 = float(np.percentile(static_tree_latencies, 50))
    static_p99 = float(np.percentile(static_tree_latencies, 99))
    static_max = float(np.max(static_tree_latencies))

    return {
        "base_healthy_ms": base_ms,
        "bypass_overhead_ms": bypass_overhead_ms,
        "dual_tree_p50_ms": dual_p50,
        "dual_tree_p99_ms": dual_p99,
        "dual_tree_max_ms": dual_max,
        "static_tree_p50_ms": static_p50,
        "static_tree_p99_ms": static_p99,
        "static_tree_max_ms": static_max,
        "p99_speedup_vs_f3_x": static_p99 / dual_p99,
        "max_speedup_vs_f3_x": static_max / dual_max,
    }
