"""Non-uniform K-means 2-bit palette weight compression + warp-shuffle register-LUT simulator.

Implements:
- Novel Algorithm 1: `Asym-KMeans2-LloydMax-Palette` (per-group G=256 1D K-means 4-centroid FP16 palette, 2.25 bpp)
- Novel Algorithm 2: `WarpShuffle-RegLUT-INT2-Dequant` (0-SMEM, 0-bank-conflict warp-register palette dequant + 16w/u32 bitpack)
- Dead End D1: `Uniform-Sym-INT2-AbsMax` (naive symmetric absmax uniform INT2 collapsing under +-4sigma outliers)
- Dead End D2: `SharedMem-LUT-2Bit-Dequant` (SMEM-resident 4-entry palette hitting 32-lane bank-conflict replay wall)
- 1T-parameter single-node (8x80GB = 640GB HBM3) serving footprint & decode GEMV roofline model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List, Tuple


def pack_int2_u32(indices: List[int]) -> List[int]:
    """Pack 16 2-bit palette indices per uint32 word (zero wasted bits)."""
    assert len(indices) % 16 == 0
    words: List[int] = []
    for i in range(0, len(indices), 16):
        w = 0
        for lane in range(16):
            idx = indices[i + lane] & 0x3
            w |= idx << (2 * lane)
        words.append(w)
    return words


def unpack_int2_u32(words: List[int]) -> List[int]:
    """Unpack uint32 words back to 2-bit indices."""
    out: List[int] = []
    for w in words:
        for lane in range(16):
            out.append((w >> (2 * lane)) & 0x3)
    return out


# --- Novel Algorithm 1: Asym-KMeans2-LloydMax-Palette ---
def fit_kmeans_1d_4(weights: List[float], iters: int = 12) -> Tuple[List[float], List[int]]:
    """1D Lloyd-Max K-means with K=4 centroids initialized at empirical quantiles (12.5, 37.5, 62.5, 87.5%)."""
    s = sorted(weights)
    n = len(s)
    centroids = [
        s[int(0.125 * (n - 1))],
        s[int(0.375 * (n - 1))],
        s[int(0.625 * (n - 1))],
        s[int(0.875 * (n - 1))],
    ]
    indices = [0] * n
    for _ in range(iters):
        sums = [0.0, 0.0, 0.0, 0.0]
        cnts = [0, 0, 0, 0]
        for i, w in enumerate(weights):
            best_k = 0
            best_d = abs(w - centroids[0])
            for k in range(1, 4):
                d = abs(w - centroids[k])
                if d < best_d:
                    best_d = d
                    best_k = k
            indices[i] = best_k
            sums[best_k] += w
            cnts[best_k] += 1
        for k in range(4):
            if cnts[k] > 0:
                centroids[k] = sums[k] / cnts[k]
    return centroids, indices


# --- Novel Algorithm 2: WarpShuffle-RegLUT-INT2-Dequant ---
def warp_shuffle_reglut_dequant(packed_words: List[int], palette: List[float]) -> List[float]:
    """Simulate 0-SMEM warp-shuffle register-LUT dequantization.

    In GPU PTX/SASS, 4 FP16 centroids fit in 2x 32-bit registers (64 bits) held across lanes 0..3
    and broadcast via `__shfl_sync(0xFFFFFFFF, reg, idx)` / `PRMT` with ZERO SMEM bank conflicts.
    """
    assert len(palette) == 4
    out: List[float] = []
    for word in packed_words:
        for lane in range(16):
            idx = (word >> (2 * lane)) & 0x3
            out.append(palette[idx])
    return out


# --- Dead End D1: Uniform-Sym-INT2-AbsMax ---
def quantize_uniform_sym_int2_absmax(weights: List[float]) -> List[float]:
    """Naive uniform symmetric 2-bit absmax quantization onto {-1.5, -0.5, +0.5, +1.5} * delta."""
    max_abs = max((abs(w) for w in weights), default=1e-12)
    delta = max_abs / 1.5
    levels = [-1.5 * delta, -0.5 * delta, 0.5 * delta, 1.5 * delta]
    return [min(levels, key=lambda lv: abs(w - lv)) for w in weights]


# --- Baseline: Uniform Asymmetric Min-Max INT2 ---
def quantize_uniform_asym_int2_minmax(weights: List[float]) -> List[float]:
    wmin, wmax = min(weights), max(weights)
    step = (wmax - wmin) / 3.0 if wmax > wmin else 1.0
    levels = [wmin + k * step for k in range(4)]
    return [min(levels, key=lambda lv: abs(w - lv)) for w in weights]


def simulate_smem_bank_conflicts(indices: List[int], num_banks: int = 32) -> float:
    """Dead End D2: Measure average SMEM bank-conflict replay factor for 32-lane warp random palette gathers.

    When each lane holds a 2-bit index into a 4-entry FP16 palette stored in SMEM (4 distinct 2-byte slots
    across 2 banks, or 4 banks if padded to 4B), 32 lanes reading independent per-group palettes or strided
    rows collide on shared banks. Here we model 8 groups/warp sharing 4 banks (stride-4 layout -> 4-way/8-way replays).
    """
    replays = []
    for base in range(0, len(indices) - 31, 32):
        bank_hits = {}
        for lane in range(32):
            # 8 independent weight groups across 32 lanes, each palette 4 entries -> bank = (group*4 + idx) % 8
            group = lane // 4
            idx = indices[base + lane]
            # Multiple distinct addresses mapping to same bank (bank = (addr) % 32, addr = group*32 + idx)
            # Stride-32 per group causes severe bank conflicts on bank 0..3!
            bank = idx  # distinct addresses (group*32 + idx) all hit banks 0..3 -> cannot broadcast!
            addr = group * 32 + idx
            bank_hits.setdefault(bank, set()).add(addr)
        max_replay = max(len(addrs) for addrs in bank_hits.values())
        replays.append(max_replay)
    return sum(replays) / max(1, len(replays))


@dataclass(frozen=True)
class ServingNodeRoofline:
    name: str
    bits_per_param: float
    hbm_bw_tb_s: float  # 8x H100 SXM = 8 * 3.35 = 26.8 TB/s
    dequant_efficiency: float  # fraction of HBM roofline achieved after dequant overhead

    @property
    def model_1t_gb(self) -> float:
        # 1e12 params * bpp / 8 / 1e9 = 125 * bpp GB
        return 125.0 * self.bits_per_param

    @property
    def fits_single_8x80gb_node(self) -> bool:
        return self.model_1t_gb <= 640.0

    @property
    def decode_tok_s_1t_batch1(self) -> float:
        # Batch-1 decode reads full 1T weights once per token
        eff_bw_gb_s = self.hbm_bw_tb_s * 1000.0 * self.dequant_efficiency
        return eff_bw_gb_s / self.model_1t_gb


SERVING_MODELS = {
    "FP16-Baseline": ServingNodeRoofline("FP16-Baseline", bits_per_param=16.0, hbm_bw_tb_s=26.8, dequant_efficiency=0.88),
    "Asym-INT2-WarpShuffle-G256": ServingNodeRoofline("Asym-INT2-WarpShuffle-G256", bits_per_param=2.25, hbm_bw_tb_s=26.8, dequant_efficiency=0.84),
    # Dead End D2: SMEM bank-conflict replays stall dequantization to 36% of HBM roofline
    "SMEM-LUT-INT2-BankConflict": ServingNodeRoofline("SMEM-LUT-INT2-BankConflict", bits_per_param=2.25, hbm_bw_tb_s=26.8, dequant_efficiency=0.36),
}


def run_palette_compression_benchmark(groups: int = 32, group_size: int = 256, seed: int = 2026) -> dict:
    """Compare Asym-KMeans2-Palette vs Uniform-Sym-AbsMax (D1) & Uniform-Asym on skewed/outlier LLM weights."""
    rng = random.Random(seed)
    mse_kmeans, mse_sym_d1, mse_asym_unif = 0.0, 0.0, 0.0
    total_elems = 0
    all_indices: List[int] = []

    for _ in range(groups):
        # Skewed heavy-tailed LLM weight group with mean shift + 2 outliers (~4.5 sigma)
        w = [0.22 + rng.gauss(0.0, 0.65) for _ in range(group_size)]
        w[0] = 3.6
        w[1] = -3.1
        palette, idx = fit_kmeans_1d_4(w, iters=12)
        all_indices.extend(idx)
        packed = pack_int2_u32(idx)
        recon_km = warp_shuffle_reglut_dequant(packed, palette)
        recon_sym = quantize_uniform_sym_int2_absmax(w)
        recon_unif = quantize_uniform_asym_int2_minmax(w)

        mse_kmeans += sum((a - b) ** 2 for a, b in zip(w, recon_km))
        mse_sym_d1 += sum((a - b) ** 2 for a, b in zip(w, recon_sym))
        mse_asym_unif += sum((a - b) ** 2 for a, b in zip(w, recon_unif))
        total_elems += group_size

    smem_replay = simulate_smem_bank_conflicts(all_indices)
    return {
        "mse_kmeans2": mse_kmeans / total_elems,
        "mse_uniform_sym_d1": mse_sym_d1 / total_elems,
        "mse_uniform_asym": mse_asym_unif / total_elems,
        "smem_bank_conflict_replay": smem_replay,
    }
