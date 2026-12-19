"""Cache-coherent multi-resolution hash-grid encoding & Morton-ordered ray marching simulator.

Compares:
  1. Morton-ZOrder-Occupancy-RayBatcher (NOVEL / PROMISING):
     Hierarchical occupancy-grid empty-space skipping + 3D Morton Z-order sample
     sorting before hash-grid lookup, with exact inverse permutation back to ray order.
     Exact FP64 parity (<1e-13) with unsorted occupied-sample evaluation.
  2. CoarseDense-FineTiled-HashGrid (NOVEL / PROMISING):
     Direct 1-to-1 dense Morton-indexed coarse levels (0 hash collisions when
     (N_l+1)^3 <= T) + L2-coherent macro-voxel tiled fine hash tables so all 8
     trilinear corners and nearby rays share L2 cache lines.
  3. Naive-Unsorted-Uniform-RayMarch (BASELINE / NOT PROMISING):
     Uniform ray marching with no empty-space skipping and unsorted scanline access.
  4. RowMajor-PrimeXOR-HashOnly (BASELINE / NOT PROMISING):
     Prime-XOR hashing across all levels in unsorted ray order without Morton
     reordering or L2 cache tiling.
  5. Lossy-NearestNeighbor-Lookup (BASELINE / NOT PROMISING):
     Fetches only 1 nearest corner instead of 8 trilinear corners to save 8x
     bandwidth, breaking C^0 continuity and collapsing radiance PSNR.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np

PRIME_X = 1
PRIME_Y = 2654435761
PRIME_Z = 805459861


def _part1by2(n: np.ndarray) -> np.ndarray:
    """Spread lower 10 bits of integer array so each bit is separated by 2 zero bits."""
    x = n.astype(np.uint32) & np.uint32(0x3FF)
    x = (x ^ (x << np.uint32(16))) & np.uint32(0xFF0000FF)
    x = (x ^ (x << np.uint32(8))) & np.uint32(0x0300F00F)
    x = (x ^ (x << np.uint32(4))) & np.uint32(0x030C30C3)
    x = (x ^ (x << np.uint32(2))) & np.uint32(0x09249249)
    return x


def morton3d_encode(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Encode 10-bit 3D integer coordinates into 30-bit Morton Z-order codes."""
    return _part1by2(ix) | (_part1by2(iy) << np.uint32(1)) | (_part1by2(iz) << np.uint32(2))


def _compact1by2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32) & np.uint32(0x09249249)
    x = (x ^ (x >> np.uint32(2))) & np.uint32(0x030C30C3)
    x = (x ^ (x >> np.uint32(4))) & np.uint32(0x0300F00F)
    x = (x ^ (x >> np.uint32(8))) & np.uint32(0xFF0000FF)
    x = (x ^ (x >> np.uint32(16))) & np.uint32(0x000003FF)
    return x


def morton3d_decode(code: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode 30-bit Morton Z-order codes back into 10-bit (x, y, z) coordinates."""
    return _compact1by2(code), _compact1by2(code >> np.uint32(1)), _compact1by2(code >> np.uint32(2))


@dataclass(frozen=True)
class HashGridMetrics:
    pathway: str
    samples_evaluated: int
    empty_skip_ratio: float
    l2_miss_rate: float
    l2_misses: int
    total_accesses: int
    coarse_collisions: int
    rel_l2_error: float
    psnr_db: float
    est_frame_ms: float


def scene_occupancy_mask(pts: np.ndarray) -> np.ndarray:
    """Deterministic 3D scene occupancy (~20-25% occupied): two shells + central core."""
    d1 = np.linalg.norm(pts - np.array([0.45, 0.50, 0.50]), axis=1)
    d2 = np.linalg.norm(pts - np.array([0.65, 0.42, 0.58]), axis=1)
    occ = ((d1 > 0.14) & (d1 < 0.28)) | (d2 < 0.16)
    return occ


def generate_ray_samples(
    num_rays: int = 512,
    steps_per_ray: int = 16,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 3D ray-marching sample points in [0, 1)^3 and exact occupancy mask."""
    rng = np.random.default_rng(seed)
    # Stratified camera rays crossing the unit cube in pseudo-random tiled/jittered order
    origins = rng.uniform(0.05, 0.95, size=(num_rays, 3))
    dirs = rng.normal(size=(num_rays, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    ts = np.linspace(0.02, 0.65, steps_per_ray)

    pts = origins[:, None, :] + dirs[:, None, :] * ts[None, :, None]
    pts = np.mod(pts, 1.0).reshape(-1, 3)
    # Keep strictly inside [0, 0.9999]
    pts = np.clip(pts, 0.0, 0.9999)
    occ = scene_occupancy_mask(pts)
    return pts, occ


def prime_xor_hash(vx: np.ndarray, vy: np.ndarray, vz: np.ndarray, table_size: int) -> np.ndarray:
    h = (
        (vx.astype(np.uint64) * np.uint64(PRIME_X))
        ^ (vy.astype(np.uint64) * np.uint64(PRIME_Y))
        ^ (vz.astype(np.uint64) * np.uint64(PRIME_Z))
    )
    return (h % np.uint64(table_size)).astype(np.int64)


def coherent_tiled_hash(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    res: int,
    table_size: int,
    tile_bits: int = 2,
) -> np.ndarray:
    """Hybrid dense-coarse + L2-coherent macro-voxel tiled fine hash.

    - If (res + 1)^3 <= table_size: direct bijective Morton-local dense index (0 collisions).
    - Otherwise: partition table into tiles of size 2^(3*tile_bits) = 64 entries.
      Macro-voxel (vx>>tile_bits, vy>>tile_bits, vz>>tile_bits) hashes to a tile id,
      and local offset within the 4x4x4 tile is Morton-indexed so 8 trilinear corners
      mostly fall within the same 1-2 cache lines!
    """
    stride = res + 1
    if stride * stride * stride <= table_size:
        # Bijective dense indexing (exact 0 collisions)
        return (vx + stride * (vy + stride * vz)).astype(np.int64)

    tile_size = 1 << (3 * tile_bits)  # 64 entries = 4 cache lines (16 entries/line)
    num_tiles = table_size // tile_size
    mx = vx >> tile_bits
    my = vy >> tile_bits
    mz = vz >> tile_bits
    lx = vx & ((1 << tile_bits) - 1)
    ly = vy & ((1 << tile_bits) - 1)
    lz = vz & ((1 << tile_bits) - 1)

    tile_id = prime_xor_hash(mx, my, mz, num_tiles)
    local_morton = morton3d_encode(lx, ly, lz).astype(np.int64)
    return tile_id * tile_size + local_morton


def eval_hashgrid_trilinear(
    pts: np.ndarray,
    tables: List[np.ndarray],
    resolutions: List[int],
    use_coherent_tiled: bool = False,
    nearest_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate multi-resolution hash grid at 3D points `pts` in [0, 1)^3.

    Returns (features [N, L*F], accessed_line_ids [N*L*corners]) where cache line
    size is 16 entries (128B line for 8B FP32x2 feature entries).
    """
    n_pts = pts.shape[0]
    n_levels = len(resolutions)
    f_dim = tables[0].shape[1]
    out = np.empty((n_pts, n_levels * f_dim), dtype=np.float64)
    line_chunks: List[np.ndarray] = []

    entries_per_line = 16
    for lvl, (res, tbl) in enumerate(zip(resolutions, tables)):
        t_size = tbl.shape[0]
        scaled = pts * float(res)
        if nearest_only:
            v0 = np.clip(np.rint(scaled).astype(np.int64), 0, res)
            idx = (
                coherent_tiled_hash(v0[:, 0], v0[:, 1], v0[:, 2], res, t_size)
                if use_coherent_tiled
                else prime_xor_hash(v0[:, 0], v0[:, 1], v0[:, 2], t_size)
            )
            out[:, lvl * f_dim : (lvl + 1) * f_dim] = tbl[idx]
            line_chunks.append((lvl * (t_size // entries_per_line) + (idx // entries_per_line))[:, None])
        else:
            v0 = np.floor(scaled).astype(np.int64)
            w = scaled - v0.astype(np.float64)
            wx, wy, wz = w[:, 0:1], w[:, 1:2], w[:, 2:3]
            acc = np.zeros((n_pts, f_dim), dtype=np.float64)
            lvl_lines = np.empty((n_pts, 8), dtype=np.int64)
            c_idx = 0
            for dx in (0, 1):
                fx = wx if dx == 1 else (1.0 - wx)
                for dy in (0, 1):
                    fy = wy if dy == 1 else (1.0 - wy)
                    for dz in (0, 1):
                        fz = wz if dz == 1 else (1.0 - wz)
                        cx, cy, cz = v0[:, 0] + dx, v0[:, 1] + dy, v0[:, 2] + dz
                        idx = (
                            coherent_tiled_hash(cx, cy, cz, res, t_size)
                            if use_coherent_tiled
                            else prime_xor_hash(cx, cy, cz, t_size)
                        )
                        acc += (fx * fy * fz) * tbl[idx]
                        lvl_lines[:, c_idx] = lvl * (t_size // entries_per_line) + (idx // entries_per_line)
                        c_idx += 1
            out[:, lvl * f_dim : (lvl + 1) * f_dim] = acc
            line_chunks.append(lvl_lines)

    # Interleave level accesses per point so cache simulation reflects per-point streaming
    all_lines = np.concatenate(line_chunks, axis=1).reshape(-1)
    return out, all_lines


def simulate_lru_l2_cache(line_stream: np.ndarray, capacity_lines: int = 256) -> Tuple[int, int, float]:
    """Exact LRU L2 cache simulator returning (misses, total_accesses, miss_rate)."""
    cache: OrderedDict[int, None] = OrderedDict()
    misses = 0
    for line_id in line_stream.tolist():
        if line_id in cache:
            cache.move_to_end(line_id)
        else:
            misses += 1
            cache[line_id] = None
            if len(cache) > capacity_lines:
                cache.popitem(last=False)
    total = int(line_stream.size)
    return misses, total, (misses / total if total > 0 else 0.0)


def count_coarse_collisions(resolutions: List[int], table_size: int, use_coherent_tiled: bool) -> int:
    """Count exact hash collisions across all coarse levels where (N_l+1)^3 <= table_size."""
    collisions = 0
    for res in resolutions:
        stride = res + 1
        if stride * stride * stride <= table_size:
            grid = np.mgrid[0:stride, 0:stride, 0:stride].reshape(3, -1)
            idx = (
                coherent_tiled_hash(grid[0], grid[1], grid[2], res, table_size)
                if use_coherent_tiled
                else prime_xor_hash(grid[0], grid[1], grid[2], table_size)
            )
            unique_count = int(np.unique(idx).size)
            collisions += (stride * stride * stride) - unique_count
    return collisions


def verify_morton_exact_parity(seed: int = 42) -> Tuple[float, int]:
    """Verify exact FP64 parity of Morton sort/unsort and exact Morton roundtrip."""
    rng = np.random.default_rng(seed)
    resolutions = [16, 24, 32, 48, 64, 96]
    table_size = 16384
    tables = [rng.standard_normal((table_size, 2)) for _ in resolutions]
    pts, occ = generate_ray_samples(num_rays=128, steps_per_ray=16, seed=seed)
    occ_pts = pts[occ]

    # Exact Morton roundtrip on 10-bit coords
    q = np.floor(occ_pts * 1023.0).astype(np.uint32)
    codes = morton3d_encode(q[:, 0], q[:, 1], q[:, 2])
    dx, dy, dz = morton3d_decode(codes)
    roundtrip_mismatches = int(np.sum((dx != q[:, 0]) | (dy != q[:, 1]) | (dz != q[:, 2])))

    # Reference evaluation in original ray order
    ref_feats, _ = eval_hashgrid_trilinear(occ_pts, tables, resolutions, use_coherent_tiled=False)

    # Sort by Morton code, evaluate, and unsort back to ray order
    order = np.argsort(codes, kind="mergesort")
    sorted_feats, _ = eval_hashgrid_trilinear(occ_pts[order], tables, resolutions, use_coherent_tiled=False)
    unsorted_feats = np.empty_like(sorted_feats)
    unsorted_feats[order] = sorted_feats

    rel_err = float(np.linalg.norm(unsorted_feats - ref_feats) / (np.linalg.norm(ref_feats) + 1e-18))
    return rel_err, roundtrip_mismatches


def evaluate_all_pathways(
    num_rays: int = 512,
    steps_per_ray: int = 16,
    table_size: int = 16384,
    l2_capacity_lines: int = 256,
    seed: int = 42,
) -> Dict[str, HashGridMetrics]:
    """Evaluate all 5 pathways on identical 3D ray-marching scene."""
    rng = np.random.default_rng(seed)
    resolutions = [16, 24, 32, 64, 96, 128]
    tables = [rng.standard_normal((table_size, 2)) for _ in resolutions]

    pts, occ = generate_ray_samples(num_rays=num_rays, steps_per_ray=steps_per_ray, seed=seed)
    n_total = pts.shape[0]
    occ_pts = pts[occ]
    n_occ = occ_pts.shape[0]
    skip_ratio = 1.0 - (n_occ / n_total)

    # Reference exact features on occupied points (for prime-XOR layout)
    ref_occ_feats, _ = eval_hashgrid_trilinear(occ_pts, tables, resolutions, use_coherent_tiled=False)
    # Reference exact features on occupied points (for coherent-tiled layout)
    ref_tiled_feats, _ = eval_hashgrid_trilinear(occ_pts, tables, resolutions, use_coherent_tiled=True)

    # Smooth analytic radiance field for PSNR comparison of trilinear vs nearest-neighbor
    # Model latency (ms) for 1080p frame (2M rays scaled from sample counts + L2 miss penalty):
    # Base compute 0.08 ns/sample + 1.2 ns/L2-miss scaled to 200k active rays/frame
    scale_to_frame = 200000.0 / float(num_rays)

    def est_ms(n_eval: int, misses: int) -> float:
        # H100 roofline (3.35 TB/s HBM3, 128B cache line, 132 SMs fused TC-MLP):
        dram_ms = (scale_to_frame * misses * 128.0) / (3.35e12) * 1e3
        mlp_ms = (scale_to_frame * n_eval) / (5.0e8) * 1e3
        return dram_ms + mlp_ms

    def feat_psnr(got: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
        rel = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-18))
        mse = float(np.mean((got - ref) ** 2))
        if mse < 1e-24:
            return rel, 120.0
        peak = float(np.max(np.abs(ref)))
        return rel, float(20.0 * math.log10(peak / math.sqrt(mse)))

    coarse_coll_xor = count_coarse_collisions(resolutions, table_size, use_coherent_tiled=False)
    coarse_coll_tiled = count_coarse_collisions(resolutions, table_size, use_coherent_tiled=True)

    # Morton ordering of occupied points
    q = np.floor(occ_pts * 1023.0).astype(np.uint32)
    codes = morton3d_encode(q[:, 0], q[:, 1], q[:, 2])
    morton_order = np.argsort(codes, kind="mergesort")
    morton_pts = occ_pts[morton_order]

    results: Dict[str, HashGridMetrics] = {}

    # 1. Baseline: Naive-Unsorted-Uniform-RayMarch
    _, lines_naive = eval_hashgrid_trilinear(pts, tables, resolutions, use_coherent_tiled=False)
    m_naive, t_naive, mr_naive = simulate_lru_l2_cache(lines_naive, l2_capacity_lines)
    results["Naive-Unsorted-Uniform-RayMarch"] = HashGridMetrics(
        pathway="Naive-Unsorted-Uniform-RayMarch",
        samples_evaluated=n_total,
        empty_skip_ratio=0.0,
        l2_miss_rate=mr_naive,
        l2_misses=m_naive,
        total_accesses=t_naive,
        coarse_collisions=coarse_coll_xor,
        rel_l2_error=0.0,
        psnr_db=120.0,
        est_frame_ms=est_ms(n_total, m_naive),
    )

    # 2. Baseline: RowMajor-PrimeXOR-HashOnly (occupancy-skipped, unsorted)
    feats_rm, lines_rm = eval_hashgrid_trilinear(occ_pts, tables, resolutions, use_coherent_tiled=False)
    m_rm, t_rm, mr_rm = simulate_lru_l2_cache(lines_rm, l2_capacity_lines)
    rel_rm, psnr_rm = feat_psnr(feats_rm, ref_occ_feats)
    results["RowMajor-PrimeXOR-HashOnly"] = HashGridMetrics(
        pathway="RowMajor-PrimeXOR-HashOnly",
        samples_evaluated=n_occ,
        empty_skip_ratio=skip_ratio,
        l2_miss_rate=mr_rm,
        l2_misses=m_rm,
        total_accesses=t_rm,
        coarse_collisions=coarse_coll_xor,
        rel_l2_error=rel_rm,
        psnr_db=psnr_rm,
        est_frame_ms=est_ms(n_occ, m_rm),
    )

    # 3. Baseline: Lossy-NearestNeighbor-Lookup (occupancy-skipped + Morton, but nearest-neighbor)
    feats_nn_sorted, lines_nn = eval_hashgrid_trilinear(
        morton_pts, tables, resolutions, use_coherent_tiled=False, nearest_only=True
    )
    feats_nn = np.empty_like(feats_nn_sorted)
    feats_nn[morton_order] = feats_nn_sorted
    m_nn, t_nn, mr_nn = simulate_lru_l2_cache(lines_nn, l2_capacity_lines)
    rel_nn, psnr_nn = feat_psnr(feats_nn, ref_occ_feats)
    results["Lossy-NearestNeighbor-Lookup"] = HashGridMetrics(
        pathway="Lossy-NearestNeighbor-Lookup",
        samples_evaluated=n_occ,
        empty_skip_ratio=skip_ratio,
        l2_miss_rate=mr_nn,
        l2_misses=m_nn,
        total_accesses=t_nn,
        coarse_collisions=coarse_coll_xor,
        rel_l2_error=rel_nn,
        psnr_db=psnr_nn,
        est_frame_ms=est_ms(n_occ, m_nn),
    )

    # 4. Novel 1: Morton-ZOrder-Occupancy-RayBatcher
    feats_m_sorted, lines_m = eval_hashgrid_trilinear(morton_pts, tables, resolutions, use_coherent_tiled=False)
    feats_m = np.empty_like(feats_m_sorted)
    feats_m[morton_order] = feats_m_sorted
    m_m, t_m, mr_m = simulate_lru_l2_cache(lines_m, l2_capacity_lines)
    rel_m, psnr_m = feat_psnr(feats_m, ref_occ_feats)
    results["Morton-ZOrder-Occupancy-RayBatcher"] = HashGridMetrics(
        pathway="Morton-ZOrder-Occupancy-RayBatcher",
        samples_evaluated=n_occ,
        empty_skip_ratio=skip_ratio,
        l2_miss_rate=mr_m,
        l2_misses=m_m,
        total_accesses=t_m,
        coarse_collisions=coarse_coll_xor,
        rel_l2_error=rel_m,
        psnr_db=psnr_m,
        est_frame_ms=est_ms(n_occ, m_m),
    )

    # 5. Novel 2: CoarseDense-FineTiled-HashGrid (+ Morton Z-order ray batching)
    feats_t_sorted, lines_t = eval_hashgrid_trilinear(morton_pts, tables, resolutions, use_coherent_tiled=True)
    feats_t = np.empty_like(feats_t_sorted)
    feats_t[morton_order] = feats_t_sorted
    m_t, t_t, mr_t = simulate_lru_l2_cache(lines_t, l2_capacity_lines)
    rel_t, psnr_t = feat_psnr(feats_t, ref_tiled_feats)
    results["CoarseDense-FineTiled-HashGrid"] = HashGridMetrics(
        pathway="CoarseDense-FineTiled-HashGrid",
        samples_evaluated=n_occ,
        empty_skip_ratio=skip_ratio,
        l2_miss_rate=mr_t,
        l2_misses=m_t,
        total_accesses=t_t,
        coarse_collisions=coarse_coll_tiled,
        rel_l2_error=rel_t,
        psnr_db=psnr_t,
        est_frame_ms=est_ms(n_occ, m_t),
    )

    return results


if __name__ == "__main__":
    rel_err, mismatches = verify_morton_exact_parity(seed=42)
    print(f"Morton parity rel L2: {rel_err:.3e}, roundtrip mismatches: {mismatches}")
    metrics = evaluate_all_pathways()
    for name, m in metrics.items():
        print(
            f"{name:36s} | evals={m.samples_evaluated:5d} | skip={m.empty_skip_ratio*100:5.1f}% | "
            f"L2_miss={m.l2_miss_rate*100:5.2f}% ({m.l2_misses:6d}) | coll={m.coarse_collisions:4d} | "
            f"relL2={m.rel_l2_error:.2e} | PSNR={m.psnr_db:6.2f}dB | {m.est_frame_ms:6.3f}ms"
        )
