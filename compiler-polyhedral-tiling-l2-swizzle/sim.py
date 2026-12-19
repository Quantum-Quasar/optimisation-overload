"""Deterministic 50 MiB H100 L2 Cache-Trace Simulator for L2Swizzle-TileOpt.

Models persistent CTA wave execution on H100 SXM5 (132 SMs, 50 MiB L2 LRU cache,
3.35 TB/s HBM3, 12 TB/s L2, 989 TFLOP/s BF16 peak) comparing 4 rasterization /
tiling policies across large GEMM shapes:

1. row_major          : Standard row-major CTA rasterization (G = 1)
2. col_major          : Standard column-major CTA rasterization
3. naive_oversized_g  : Naive oversized CTA swizzle group (G = 32 or GM, overflows 50 MiB L2)
4. l2swizzle_tileopt  : L2Swizzle-TileOpt (optimal L2-fitting group width G* + balanced tile)

Also includes a graveyard diagnostic comparing skinny rectangular tiles (32x512)
against square-balanced tiles (128x128) of identical area (16,384 elements).
"""

from collections import OrderedDict
from dataclasses import dataclass, asdict
import math
from typing import Any, Dict, List, Tuple

H100_L2_BYTES = 50 * 1024 * 1024  # 50 MiB = 52,428,800 bytes
H100_NUM_SMS = 132
H100_HBM_BW_GB_S = 3350.0
H100_L2_BW_GB_S = 12000.0
H100_PEAK_BF16_TFLOPS = 989.0
BF16_BYTES = 2

POLICIES = [
    "row_major",
    "col_major",
    "naive_oversized_g",
    "l2swizzle_tileopt",
]


@dataclass(frozen=True)
class GemmShape:
    name: str
    M: int
    N: int
    K: int
    bm: int = 128
    bn: int = 256
    bk: int = 64
    k_slab: int = 512  # K-slab granularity for fast, exact LRU L2 tracing


GEMM_SHAPES: Dict[str, GemmShape] = {
    "square_8192": GemmShape("square_8192", M=8192, N=8192, K=8192, bm=128, bn=256, bk=64),
    "tall_prefill_16384x4096": GemmShape("tall_prefill_16384x4096", M=16384, N=4096, K=8192, bm=256, bn=128, bk=64),
    "wide_vocab_4096x16384": GemmShape("wide_vocab_4096x16384", M=4096, N=16384, K=8192, bm=128, bn=256, bk=64),
    "massive_12288": GemmShape("massive_12288", M=12288, N=12288, K=8192, bm=128, bn=256, bk=64),
}


class LRUCache:
    """Exact capacity-bounded LRU cache tracking bytes, hits, misses, and DRAM traffic."""

    def __init__(self, capacity_bytes: int):
        self.capacity = capacity_bytes
        self.used = 0
        self.store: OrderedDict[Tuple[str, int, int], int] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.hit_bytes = 0
        self.miss_bytes = 0  # HBM DRAM traffic

    def access(self, key: Tuple[str, int, int], size_bytes: int) -> bool:
        if key in self.store:
            self.store.move_to_end(key)
            self.hits += 1
            self.hit_bytes += size_bytes
            return True
        self.misses += 1
        self.miss_bytes += size_bytes
        while self.used + size_bytes > self.capacity and self.store:
            _, evicted_sz = self.store.popitem(last=False)
            self.used -= evicted_sz
        if size_bytes <= self.capacity:
            self.store[key] = size_bytes
            self.used += size_bytes
        return False


def generate_cta_order(gm: int, gn: int, policy: str, group_m: int = 1) -> List[Tuple[int, int]]:
    """Generate CTA (m_tile, n_tile) launch order for a given rasterization policy."""
    order: List[Tuple[int, int]] = []
    if policy == "row_major":
        for m in range(gm):
            for n in range(gn):
                order.append((m, n))
    elif policy == "col_major":
        for n in range(gn):
            for m in range(gm):
                order.append((m, n))
    elif policy in ("naive_oversized_g", "l2swizzle_tileopt"):
        g = max(1, min(group_m, gm))
        for m0 in range(0, gm, g):
            m1 = min(gm, m0 + g)
            # Serpentine column sweep across groups maximizes L2 edge reuse between groups
            group_idx = m0 // g
            n_range = range(gn) if (group_idx % 2 == 0) else range(gn - 1, -1, -1)
            for n in n_range:
                for m in range(m0, m1):
                    order.append((m, n))
    else:
        raise ValueError(f"Unknown policy: {policy}")
    return order


def choose_optimal_group_m(
    shape: GemmShape,
    l2_bytes: int = H100_L2_BYTES,
    headroom_frac: float = 0.72,
) -> int:
    """Analytically select optimal CTA swizzle group width G* fitting in L2 cache.

    A group of G tile-rows needs `G * BM * K * 2` bytes for its A-rows across the full
    K-reduction, plus active B-columns (`>= 2 * BN * K * 2` bytes for wave overlap).
    """
    gm = math.ceil(shape.M / shape.bm)
    a_row_bytes = shape.bm * shape.K * BF16_BYTES
    b_col_bytes = shape.bn * shape.K * BF16_BYTES
    # Target budget for A-group strips leaving room for streaming B-columns inside L2
    avail_for_a = max(a_row_bytes, int(l2_bytes * headroom_frac) - 2 * b_col_bytes)
    g_star = max(1, min(gm, avail_for_a // a_row_bytes))
    # Cap at sqrt-balanced reuse if gm is small
    return int(g_star)


@dataclass(frozen=True)
class SimResult:
    shape: str
    policy: str
    group_m: int
    bm: int
    bn: int
    bk: int
    num_ctas: int
    l2_hit_rate: float
    dram_traffic_mb: float
    min_compulsory_mb: float
    dram_amplification: float
    dram_reduction_vs_row_major: float
    est_time_ms: float
    achieved_tflops: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def simulate_gemm_l2(
    shape: GemmShape,
    policy: str,
    group_m_override: int | None = None,
    l2_bytes: int = H100_L2_BYTES,
    num_sms: int = H100_NUM_SMS,
) -> SimResult:
    """Run exact LRU L2 trace simulation of persistent CTA waves for one (shape, policy)."""
    gm = math.ceil(shape.M / shape.bm)
    gn = math.ceil(shape.N / shape.bn)
    num_slabs = math.ceil(shape.K / shape.k_slab)

    if policy == "row_major":
        g = 1
    elif policy == "col_major":
        g = gm
    elif policy == "naive_oversized_g":
        # Deliberately oversized group width exceeding 50 MiB L2 capacity
        a_row_bytes = shape.bm * shape.K * BF16_BYTES
        overflow_g = max(4, (l2_bytes // a_row_bytes) + 12)
        g = min(gm, overflow_g) if group_m_override is None else group_m_override
    elif policy == "l2swizzle_tileopt":
        g = choose_optimal_group_m(shape, l2_bytes=l2_bytes) if group_m_override is None else group_m_override
    else:
        raise ValueError(f"Unknown policy: {policy}")

    cta_order = generate_cta_order(gm, gn, policy, group_m=g)
    cache = LRUCache(capacity_bytes=l2_bytes)

    a_slab_bytes = shape.bm * shape.k_slab * BF16_BYTES
    b_slab_bytes = shape.bn * shape.k_slab * BF16_BYTES

    # Execute CTAs in persistent waves of `num_sms` concurrent CTAs marching across K-slabs
    for w_start in range(0, len(cta_order), num_sms):
        wave = cta_order[w_start : w_start + num_sms]
        for k_s in range(num_slabs):
            for (m_id, n_id) in wave:
                cache.access(("A", m_id, k_s), a_slab_bytes)
                cache.access(("B", n_id, k_s), b_slab_bytes)

    total_req_bytes = cache.hit_bytes + cache.miss_bytes
    l2_hit_rate = cache.hit_bytes / max(total_req_bytes, 1)

    # Add compulsory C output writeback (M * N * 2 bytes) to DRAM traffic
    c_write_bytes = shape.M * shape.N * BF16_BYTES
    dram_bytes = cache.miss_bytes + c_write_bytes
    dram_mb = dram_bytes / (1024.0 * 1024.0)

    # Compulsory cold-miss minimum: read A once + read B once + write C once
    compulsory_bytes = (shape.M * shape.K + shape.K * shape.N + shape.M * shape.N) * BF16_BYTES
    compulsory_mb = compulsory_bytes / (1024.0 * 1024.0)
    dram_amp = dram_bytes / compulsory_bytes

    # Roofline latency model combining Tensor Core compute, HBM3 DRAM misses, and L2 traffic
    total_flops = 2.0 * shape.M * shape.N * shape.K
    t_compute_ms = (total_flops / (H100_PEAK_BF16_TFLOPS * 0.78 * 1e12)) * 1e3
    t_hbm_ms = (dram_bytes / (H100_HBM_BW_GB_S * 1e9)) * 1e3
    t_l2_ms = (total_req_bytes / (H100_L2_BW_GB_S * 1e9)) * 1e3
    t_mem_ms = max(t_hbm_ms, t_l2_ms)
    est_time_ms = max(t_compute_ms, t_mem_ms) + 0.18 * min(t_compute_ms, t_mem_ms)
    achieved_tflops = (total_flops / (est_time_ms * 1e-3)) / 1e12

    return SimResult(
        shape=shape.name,
        policy=policy,
        group_m=g,
        bm=shape.bm,
        bn=shape.bn,
        bk=shape.bk,
        num_ctas=len(cta_order),
        l2_hit_rate=l2_hit_rate,
        dram_traffic_mb=dram_mb,
        min_compulsory_mb=compulsory_mb,
        dram_amplification=dram_amp,
        dram_reduction_vs_row_major=1.0,  # filled in run_all_shapes
        est_time_ms=est_time_ms,
        achieved_tflops=achieved_tflops,
    )


def run_rectangular_tile_diagnostic() -> Dict[str, float]:
    """Graveyard probe: skinny rectangular tile (32x512) vs square tile (128x128) of equal area."""
    area = 128 * 128
    assert 32 * 512 == area
    sq = GemmShape("diag_square_128x128", M=8192, N=8192, K=8192, bm=128, bn=128, bk=64)
    rect = GemmShape("diag_rect_32x512", M=8192, N=8192, K=8192, bm=32, bn=512, bk=64)

    r_sq = simulate_gemm_l2(sq, "l2swizzle_tileopt")
    r_rect = simulate_gemm_l2(rect, "l2swizzle_tileopt")

    ai_sq = (128 * 128) / (128 + 128)  # 64.0 FLOPs/byte (BF16)
    ai_rect = (32 * 512) / (32 + 512)  # 30.12 FLOPs/byte (BF16)

    return {
        "square_ai_flops_per_byte": ai_sq,
        "rect_ai_flops_per_byte": ai_rect,
        "perimeter_ratio_rect_over_sq": (32 + 512) / (128 + 128),
        "square_dram_mb": r_sq.dram_traffic_mb,
        "rect_dram_mb": r_rect.dram_traffic_mb,
        "square_l2_hit_rate": r_sq.l2_hit_rate,
        "rect_l2_hit_rate": r_rect.l2_hit_rate,
    }


def run_all_benchmarks() -> Dict[str, Any]:
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sname, shape in GEMM_SHAPES.items():
        raw: Dict[str, SimResult] = {}
        for p in POLICIES:
            raw[p] = simulate_gemm_l2(shape, p)
        rm_dram = raw["row_major"].dram_traffic_mb
        out[sname] = {}
        for p, r in raw.items():
            d = r.to_dict()
            d["dram_reduction_vs_row_major"] = rm_dram / max(r.dram_traffic_mb, 1e-9)
            out[sname][p] = d
    return {
        "shapes": out,
        "rect_diagnostic": run_rectangular_tile_diagnostic(),
    }


if __name__ == "__main__":
    data = run_all_benchmarks()
    for sname, sdata in data["shapes"].items():
        print(f"\n=== {sname} ===")
        print(
            f"{'policy':<20} {'G':>3} {'L2_Hit%':>8} {'DRAM(MB)':>10} {'Amp':>6} "
            f"{'vsRM':>6} {'Time(ms)':>9} {'TFLOP/s':>8}"
        )
        for p, d in sdata.items():
            print(
                f"{p:<20} {d['group_m']:>3} {d['l2_hit_rate']*100:>7.2f}% "
                f"{d['dram_traffic_mb']:>10.1f} {d['dram_amplification']:>5.2f}x "
                f"{d['dram_reduction_vs_row_major']:>5.2f}x {d['est_time_ms']:>9.3f} "
                f"{d['achieved_tflops']:>8.1f}"
            )
    print("\n=== Rectangular vs Square Tile Diagnostic (equal area = 16,384) ===")
    for k, v in data["rect_diagnostic"].items():
        print(f"  {k}: {v:.4f}")
