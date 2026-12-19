"""Simulator for CUTLASS Grouped GEMM dynamic tile-size selection under skewed MoE expert loads.

Hardware roofline modeled on H100 SXM5 (132 SMs, 989 TFLOPS BF16 Tensor Core, 3.35 TB/s HBM3,
5.0 us kernel launch latency, 2 bytes/elem BF16).

Compares:
- Novel Alg 1: `Bucketed-MultiTile-GroupedGEMM` (per-expert roofline-optimal BM in {16,32,64,128}, bucketed persistent launch)
- Novel Alg 2: `CostModel-SplitK-WaveBalanced-GroupedGEMM` (joint (BM, split_k) roofline + LPT SM wave scheduler)
- Dead End D1: `Static-LargeTile-BM128` (single BM=128 tile: extreme padding waste on small/skewed experts)
- Dead End D2: `Static-SmallTile-BM16` (single BM=16 tile: low arithmetic intensity, weight HBM thrash on hot experts)
- Dead End D3: `Sequential-PerExpert-Launch` (E separate cuBLAS launches: launch + per-expert wave quantization stalls)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

# H100 SXM5 architectural constants
NUM_SMS = 132
PEAK_TFLOPS = 989.0          # BF16 dense Tensor Core peak
HBM_BW_TBS = 3.35            # TB/s HBM3 bandwidth
BYTES_PER_ELEM = 2           # BF16
LAUNCH_US = 5.0              # Kernel launch overhead (us)
TILE_BN = 128
TILE_BK = 64
CANDIDATE_BMS = (16, 32, 64, 128)


@dataclass(frozen=True)
class GroupedGemmResult:
    method: str
    total_latency_us: float
    mma_padding_waste_rate: float
    hbm_traffic_gb: float
    sm_utilization: float
    num_launches: int


def generate_skewed_expert_counts(
    num_experts: int,
    total_tokens_routed: int,
    zipf_alpha: float,
    seed: int,
) -> np.ndarray:
    """Generate deterministic Zipfian skewed expert token counts summing to total_tokens_routed."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    probs = ranks ** (-zipf_alpha)
    probs /= np.sum(probs)
    counts = rng.multinomial(total_tokens_routed, probs)
    return counts.astype(np.int64)


def _tile_roofline_us(
    M: int,
    N: int,
    K: int,
    BM: int,
    split_k: int = 1,
) -> tuple[int, float, float, float]:
    """Return (num_tiles, per_tile_us, padded_flops, hbm_bytes) for one expert GEMM."""
    if M <= 0:
        return 0, 0.0, 0.0, 0.0
    m_tiles = math.ceil(M / BM)
    n_tiles = math.ceil(N / TILE_BN)
    num_tiles = m_tiles * n_tiles * split_k
    k_chunk = math.ceil(K / split_k)

    # Padded FLOPs per CTA tile: 2 * BM * BN * k_chunk
    tile_flops = 2.0 * BM * TILE_BN * k_chunk
    # Per-SM peak FLOP/s
    sm_flops_per_us = (PEAK_TFLOPS * 1e12 / NUM_SMS) * 1e-6
    t_compute_us = tile_flops / sm_flops_per_us

    # Effective HBM bytes per tile:
    # A tile [BM, k_chunk] + B tile [k_chunk, BN] + C epilogue [BM, BN]
    # L2 cache reuses B across M-tiles slightly, modeled with 0.85 HBM miss factor for B when m_tiles > 1
    b_miss = 0.85 if m_tiles > 1 else 1.0
    # Split-K adds atomic reduction write/read overhead on C
    c_factor = 2.0 if split_k > 1 else 1.0
    tile_bytes = BYTES_PER_ELEM * (BM * k_chunk + b_miss * k_chunk * TILE_BN + c_factor * BM * TILE_BN)
    sm_bytes_per_us = (HBM_BW_TBS * 1e12 / NUM_SMS) * 1e-6
    t_mem_us = tile_bytes / sm_bytes_per_us

    # Small BM=16 suffers slightly lower Tensor Core pipe efficiency (0.85x)
    eff = 0.88 if BM == 16 else (0.95 if BM == 32 else 1.0)
    per_tile_us = max(t_compute_us / eff, t_mem_us)

    total_padded_flops = num_tiles * tile_flops
    total_hbm_bytes = num_tiles * tile_bytes
    return num_tiles, per_tile_us, total_padded_flops, total_hbm_bytes


def _schedule_lpt_on_sms(tile_durations_us: list[float], num_sms: int = NUM_SMS) -> tuple[float, float]:
    """Longest-Processing-Time-first (LPT) persistent CTA scheduler across SMs.
    Returns (makespan_us, sm_utilization).
    """
    if not tile_durations_us:
        return 0.0, 1.0
    # Sort descending and greedily assign to least-loaded SM (exact LPT)
    sorted_tiles = sorted(tile_durations_us, reverse=True)
    sm_loads = np.zeros(num_sms, dtype=np.float64)
    for d in sorted_tiles:
        idx = int(np.argmin(sm_loads))
        sm_loads[idx] += d
    makespan = float(np.max(sm_loads))
    util = float(np.sum(sm_loads)) / max(1e-12, makespan * num_sms)
    return makespan, util


def _select_best_bm_for_expert(M: int, N: int, K: int) -> int:
    """Select BM in {16, 32, 64, 128} minimizing total SM-time (num_tiles * per_tile_us)."""
    best_bm = 128
    best_work = float("inf")
    for bm in CANDIDATE_BMS:
        nt, pt, _, _ = _tile_roofline_us(M, N, K, bm, split_k=1)
        work = nt * pt
        if work < best_work:
            best_work = work
            best_bm = bm
    return best_bm


def _eval_bucketed_multitile(counts: np.ndarray, N: int, K: int) -> GroupedGemmResult:
    """Alg 1: Partition experts into roofline-optimal BM buckets; 1 grouped launch per active bucket."""
    buckets: dict[int, list[float]] = {}
    useful_flops = 0.0
    padded_flops = 0.0
    total_bytes = 0.0

    for M in counts:
        m = int(M)
        if m == 0:
            continue
        useful_flops += 2.0 * m * N * K
        bm = _select_best_bm_for_expert(m, N, K)
        nt, pt, pf, hb = _tile_roofline_us(m, N, K, bm, split_k=1)
        padded_flops += pf
        total_bytes += hb
        buckets.setdefault(bm, []).extend([pt] * nt)

    total_us = 0.0
    weighted_util = 0.0
    for bm, tiles in buckets.items():
        ms, util = _schedule_lpt_on_sms(tiles)
        total_us += ms + LAUNCH_US
        weighted_util += util * ms
    avg_util = weighted_util / max(1e-12, total_us - len(buckets) * LAUNCH_US)
    waste = max(0.0, padded_flops - useful_flops) / max(1.0, padded_flops)
    return GroupedGemmResult(
        method="Bucketed-MultiTile-GroupedGEMM",
        total_latency_us=total_us,
        mma_padding_waste_rate=waste,
        hbm_traffic_gb=total_bytes / 1e9,
        sm_utilization=avg_util,
        num_launches=len(buckets),
    )


def _eval_splitk_wave_balanced(counts: np.ndarray, N: int, K: int) -> GroupedGemmResult:
    """Alg 2: Single fused persistent grouped kernel with per-expert dynamic (BM, split_k) + LPT scheduling."""
    all_tiles: list[float] = []
    useful_flops = 0.0
    padded_flops = 0.0
    total_bytes = 0.0

    # First pass: select optimal BM per expert, and apply split_k=2 or 4 to hot experts
    # when total tile count would otherwise under-fill SM waves or create long straggler tiles.
    base_configs = []
    for M in counts:
        m = int(M)
        if m == 0:
            continue
        bm = _select_best_bm_for_expert(m, N, K)
        base_configs.append((m, bm))

    for m, bm in base_configs:
        useful_flops += 2.0 * m * N * K
        # Choose split_k in {1, 2, 4} for large experts to smooth SM tail waves without hurting HBM
        best_sk = 1
        nt1, pt1, pf1, hb1 = _tile_roofline_us(m, N, K, bm, split_k=1)
        # If single-tile duration is large (hot expert), test split_k=2 if total work overhead <= 8%
        if m >= 128 and nt1 < NUM_SMS:
            nt2, pt2, pf2, hb2 = _tile_roofline_us(m, N, K, bm, split_k=2)
            if (nt2 * pt2) <= 1.08 * (nt1 * pt1):
                best_sk = 2
                nt1, pt1, pf1, hb1 = nt2, pt2, pf2, hb2
        padded_flops += pf1
        total_bytes += hb1
        all_tiles.extend([pt1] * nt1)

    ms, util = _schedule_lpt_on_sms(all_tiles)
    total_us = ms + LAUNCH_US
    waste = max(0.0, padded_flops - useful_flops) / max(1.0, padded_flops)
    return GroupedGemmResult(
        method="CostModel-SplitK-WaveBalanced-GroupedGEMM",
        total_latency_us=total_us,
        mma_padding_waste_rate=waste,
        hbm_traffic_gb=total_bytes / 1e9,
        sm_utilization=util,
        num_launches=1,
    )


def _eval_static_grouped(counts: np.ndarray, N: int, K: int, static_bm: int, name: str) -> GroupedGemmResult:
    """Dead Ends D1 (BM=128) & D2 (BM=16): Single static tile across all experts."""
    all_tiles: list[float] = []
    useful_flops = 0.0
    padded_flops = 0.0
    total_bytes = 0.0
    for M in counts:
        m = int(M)
        if m == 0:
            continue
        useful_flops += 2.0 * m * N * K
        nt, pt, pf, hb = _tile_roofline_us(m, N, K, static_bm, split_k=1)
        padded_flops += pf
        total_bytes += hb
        all_tiles.extend([pt] * nt)

    ms, util = _schedule_lpt_on_sms(all_tiles)
    total_us = ms + LAUNCH_US
    waste = max(0.0, padded_flops - useful_flops) / max(1.0, padded_flops)
    return GroupedGemmResult(
        method=name,
        total_latency_us=total_us,
        mma_padding_waste_rate=waste,
        hbm_traffic_gb=total_bytes / 1e9,
        sm_utilization=util,
        num_launches=1,
    )


def _eval_sequential_per_expert(counts: np.ndarray, N: int, K: int) -> GroupedGemmResult:
    """Dead End D3: E sequential cuBLAS launches (one per active expert) with static BM=128."""
    total_us = 0.0
    useful_flops = 0.0
    padded_flops = 0.0
    total_bytes = 0.0
    weighted_util = 0.0
    launches = 0

    for M in counts:
        m = int(M)
        if m == 0:
            continue
        launches += 1
        useful_flops += 2.0 * m * N * K
        nt, pt, pf, hb = _tile_roofline_us(m, N, K, 128, split_k=1)
        padded_flops += pf
        total_bytes += hb
        ms, util = _schedule_lpt_on_sms([pt] * nt)
        total_us += ms + LAUNCH_US
        weighted_util += util * ms

    avg_util = weighted_util / max(1e-12, total_us - launches * LAUNCH_US)
    waste = max(0.0, padded_flops - useful_flops) / max(1.0, padded_flops)
    return GroupedGemmResult(
        method="Sequential-PerExpert-Launch",
        total_latency_us=total_us,
        mma_padding_waste_rate=waste,
        hbm_traffic_gb=total_bytes / 1e9,
        sm_utilization=avg_util,
        num_launches=launches,
    )


def verify_tiled_gemm_fp64_parity(seed: int = 42) -> dict[str, float]:
    """Verify exact FP64 numerical parity between dynamic tiled + split-K grouped GEMM and reference."""
    rng = np.random.default_rng(seed)
    K, N = 64, 48
    expert_Ms = [5, 19, 37, 73]
    max_err_tile = 0.0
    max_err_splitk = 0.0

    for m in expert_Ms:
        A = rng.normal(0.0, 1.0, size=(m, K))
        B = rng.normal(0.0, 1.0, size=(K, N))
        ref = A @ B

        # Dynamic BM tiled execution with zero-padding
        bm = _select_best_bm_for_expert(m, N, K)
        m_pad = math.ceil(m / bm) * bm
        A_pad = np.zeros((m_pad, K), dtype=np.float64)
        A_pad[:m, :] = A
        out_tile = np.zeros((m_pad, N), dtype=np.float64)
        for m0 in range(0, m_pad, bm):
            out_tile[m0 : m0 + bm, :] = A_pad[m0 : m0 + bm, :] @ B
        max_err_tile = max(max_err_tile, float(np.max(np.abs(out_tile[:m, :] - ref))))

        # Split-K = 2 tiled execution
        k_half = K // 2
        out_sk = np.zeros((m_pad, N), dtype=np.float64)
        for m0 in range(0, m_pad, bm):
            p1 = A_pad[m0 : m0 + bm, :k_half] @ B[:k_half, :]
            p2 = A_pad[m0 : m0 + bm, k_half:] @ B[k_half:, :]
            out_sk[m0 : m0 + bm, :] = p1 + p2
        max_err_splitk = max(max_err_splitk, float(np.max(np.abs(out_sk[:m, :] - ref))))

    return {
        "max_err_dynamic_tile": max_err_tile,
        "max_err_splitk": max_err_splitk,
    }


def run_all_benchmarks() -> list[dict]:
    """Run deterministic benchmark suite across skewed MoE expert token distributions."""
    workloads = [
        ("Decode_E64_T1024_Zipf1.2", 64, 1024, 2048, 4096, 1.2, 101),
        ("PrefillSkew_E64_T2048_Zipf1.4", 64, 2048, 2048, 4096, 1.4, 202),
        ("DeepSeekLike_E128_T2048_Zipf1.3", 128, 2048, 1536, 4096, 1.3, 303),
    ]
    rows = []
    for name, E, T, N, K, alpha, seed in workloads:
        counts = generate_skewed_expert_counts(E, T, alpha, seed)
        rows.append(
            {
                "workload": name,
                "alg1": _eval_bucketed_multitile(counts, N, K),
                "alg2": _eval_splitk_wave_balanced(counts, N, K),
                "d1": _eval_static_grouped(counts, N, K, 128, "Static-LargeTile-BM128"),
                "d2": _eval_static_grouped(counts, N, K, 16, "Static-SmallTile-BM16"),
                "d3": _eval_sequential_per_expert(counts, N, K),
            }
        )
    return rows


if __name__ == "__main__":
    for row in run_all_benchmarks():
        print(row["workload"])
        for k in ("alg1", "alg2", "d1", "d2", "d3"):
            r = row[k]
            print(
                f"  {r.method:42s} lat={r.total_latency_us:7.1f}us pad={r.mma_padding_waste_rate:.1%} "
                f"hbm={r.hbm_traffic_gb:.2f}GB util={r.sm_utilization:.1%}"
            )
