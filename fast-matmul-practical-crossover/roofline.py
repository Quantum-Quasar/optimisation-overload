"""
Calibrated Hardware Roofline & Cache-Hierarchy Crossover Model for Fast Matrix Multiplication.

Models NVIDIA H100-SXM5 (FP16/BF16 & FP8), NVIDIA B200-SXM (FP16/BF16 & FP8),
and Intel Xeon Sapphire Rapids (AVX-512 FP32 & AMX-BF16), comparing:
  - Standard cuBLAS / WGMMA / BLAS3 GEMM
  - Unfused Classic Strassen (18 adds, alpha_mem = 38)
  - Unfused Winograd-Strassen (15 adds, alpha_mem = 33)
  - Epilogue-Fused LW-Winograd-TC (15 adds, 2-buffer in-place, alpha_mem = 18)
  - Epilogue-Fused SS-Strassen-TC (LW-Winograd-TC + fused diagonal equilibration + FP16-TC leaf)
  - AlphaTensor <4,5,5; 76>_R (76 mults vs 100 naive)
  - Galactic algorithms (omega = 2.371552 & omega = 9/4 = 2.25)
  - Rectangular LLM decode shapes (M << N, K)

Lab: fast-matmul-practical-crossover (Wave 12, Loop 8)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import math


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_tflops: float         # Peak dense Tensor Core / SIMD TFLOPS
    hbm_bw_gbs: float          # Main memory bandwidth (GB/s)
    l2_mb: float               # L2/L3 cache capacity (MB)
    l2_bw_gbs: float           # L2/L3 cache bandwidth (GB/s)
    elem_bytes: float          # Operand bytes per element (2.0 for FP16/BF16, 1.0 for FP8, 4.0 for FP32)
    add_bytes: float           # Addition-tree buffer bytes per element (2.0 FP16/BF16, 4.0 FP32)
    eta_max: float             # Asymptotic cuBLAS/WGMMA efficiency at large N
    n_half_eff: float          # Dimension where GEMM efficiency reaches 50% of (eta_max - eta_min)
    eta_min: float = 0.28      # Small-N efficiency floor due to wave quantization

    @property
    def ridge_point(self) -> float:
        """Peak arithmetic intensity ridge point (FLOP/byte) at eta_max."""
        return (self.eta_max * self.peak_tflops * 1e12) / (self.hbm_bw_gbs * 1e9)

    def gemm_efficiency(self, n: float) -> float:
        """Smooth calibrated cuBLAS/WGMMA efficiency curve eta(N) capturing wave quantization."""
        x = (n / self.n_half_eff) ** 1.6
        return self.eta_min + (self.eta_max - self.eta_min) * (x / (1.0 + x))

    def effective_bw_gbs(self, working_set_bytes: float) -> float:
        """Effective memory bandwidth blending L2/L3 cache hit rate when working set fits in L2."""
        l2_bytes = self.l2_mb * 1024.0 * 1024.0
        if working_set_bytes <= 0.75 * l2_bytes:
            return self.l2_bw_gbs
        hit_frac = min(0.75 * l2_bytes / working_set_bytes, 1.0)
        return 1.0 / (hit_frac / self.l2_bw_gbs + (1.0 - hit_frac) / self.hbm_bw_gbs)


HARDWARE_PROFILES: Dict[str, HardwareSpec] = {
    "H100_FP16": HardwareSpec(
        name="NVIDIA H100-SXM5 (FP16/BF16 TC)",
        peak_tflops=989.4,
        hbm_bw_gbs=3350.0,
        l2_mb=50.0,
        l2_bw_gbs=12000.0,
        elem_bytes=2.0,
        add_bytes=2.0,
        eta_max=0.84,
        n_half_eff=1024.0,
    ),
    "H100_FP8": HardwareSpec(
        name="NVIDIA H100-SXM5 (FP8 TC)",
        peak_tflops=1978.9,
        hbm_bw_gbs=3350.0,
        l2_mb=50.0,
        l2_bw_gbs=12000.0,
        elem_bytes=1.0,
        add_bytes=2.0,   # FP8 addition trees require >= FP16/BF16 buffers to avoid catastrophic quantization
        eta_max=0.80,
        n_half_eff=1280.0,
    ),
    "B200_FP16": HardwareSpec(
        name="NVIDIA B200-SXM (FP16/BF16 TC)",
        peak_tflops=2250.0,
        hbm_bw_gbs=8000.0,
        l2_mb=126.0,
        l2_bw_gbs=24000.0,
        elem_bytes=2.0,
        add_bytes=2.0,
        eta_max=0.86,
        n_half_eff=1280.0,
    ),
    "B200_FP8": HardwareSpec(
        name="NVIDIA B200-SXM (FP8 TC)",
        peak_tflops=4500.0,
        hbm_bw_gbs=8000.0,
        l2_mb=126.0,
        l2_bw_gbs=24000.0,
        elem_bytes=1.0,
        add_bytes=2.0,
        eta_max=0.82,
        n_half_eff=1536.0,
    ),
    "SPR_AVX512_FP32": HardwareSpec(
        name="Intel Xeon Sapphire Rapids 8480+ (AVX-512 FP32)",
        peak_tflops=3.6,
        hbm_bw_gbs=307.2,
        l2_mb=105.0,
        l2_bw_gbs=1800.0,
        elem_bytes=4.0,
        add_bytes=4.0,
        eta_max=0.82,
        n_half_eff=256.0,
    ),
    "SPR_AMX_BF16": HardwareSpec(
        name="Intel Xeon Sapphire Rapids 8480+ (AMX-BF16)",
        peak_tflops=114.0,
        hbm_bw_gbs=307.2,
        l2_mb=105.0,
        l2_bw_gbs=1800.0,
        elem_bytes=2.0,
        add_bytes=2.0,
        eta_max=0.78,
        n_half_eff=512.0,
    ),
}


@dataclass(frozen=True)
class AlgorithmCostModel:
    name: str
    alpha_mem: float                 # Quadrant-sized memory movements per recursion level (elements / (N/2)^2)
    add_bytes_override: float | None = None
    equilibration_passes: float = 0.0  # Extra O(N^2) HBM read passes for diagonal equilibration
    workspace_factor: float = 7.0 / 3.0
    kernel_launch_us: float = 6.0


ALGO_MODELS: Dict[str, AlgorithmCostModel] = {
    "unfused_strassen": AlgorithmCostModel(
        name="Unfused Classic Strassen (18 adds)",
        alpha_mem=38.0,
        workspace_factor=7.0 / 3.0,
    ),
    "unfused_winograd": AlgorithmCostModel(
        name="Unfused Winograd-Strassen (15 adds)",
        alpha_mem=33.0,
        workspace_factor=7.0 / 3.0,
    ),
    "lw_winograd_tc": AlgorithmCostModel(
        name="Epilogue-Fused LW-Winograd-TC (2-buf)",
        alpha_mem=18.0,
        workspace_factor=2.0 / 3.0,
    ),
    "ss_strassen_tc": AlgorithmCostModel(
        name="SS-Strassen-TC (Fused LW + Diag Eq + FP16-Leaf)",
        alpha_mem=18.0,
        add_bytes_override=2.0,    # FP32 register accumulation; HBM leaf/temp buffers in FP16
        equilibration_passes=1.0,  # 1 read pass for row-absmax(A) (static weight D_B precomputed; scaling fused into level-0 adds & epilogue)
        workspace_factor=2.0 / 3.0,
    ),
    "ss_strassen_tc_train": AlgorithmCostModel(
        name="SS-Strassen-TC Training (Dynamic A & B Eq)",
        alpha_mem=18.0,
        add_bytes_override=2.0,
        equilibration_passes=2.0,  # 2 read passes: row-absmax(A) + col-absmax(B), scaling fused into level-0 adds & epilogue
        workspace_factor=2.0 / 3.0,
    ),
}


def gemm_time_s(hw: HardwareSpec, m: int, n: int, k: int) -> float:
    """Roofline execution time (seconds) for standard dense GEMM (M x K) @ (K x N)."""
    flops = 2.0 * m * n * k
    eff_dim = (m * n * k) ** (1.0 / 3.0)
    eta = hw.gemm_efficiency(eff_dim)
    t_compute = flops / (eta * hw.peak_tflops * 1e12)

    bytes_io = (m * k + k * n + m * n) * hw.elem_bytes
    bw = hw.effective_bw_gbs(bytes_io) * 1e9
    t_mem = bytes_io / bw
    return max(t_compute, t_mem)


def strassen_time_s(
    hw: HardwareSpec,
    algo: AlgorithmCostModel,
    n: int,
    depth: int,
) -> Dict[str, float]:
    """Calibrated roofline + cache-hierarchy time breakdown for k-level Strassen/Winograd."""
    if depth == 0:
        t = gemm_time_s(hw, n, n, n)
        return {"total_s": t, "compute_s": t, "add_mem_s": 0.0, "eq_s": 0.0, "launch_s": 0.0, "workspace_mb": 0.0}

    leaf_n = n / (2 ** depth)
    leaf_flops = 2.0 * (leaf_n ** 3)
    leaf_eta = hw.gemm_efficiency(leaf_n)
    leaf_bytes = 3.0 * (leaf_n ** 2) * hw.elem_bytes
    leaf_bw = hw.effective_bw_gbs(leaf_bytes) * 1e9
    t_leaf = max(leaf_flops / (leaf_eta * hw.peak_tflops * 1e12), leaf_bytes / leaf_bw)
    t_compute = (7 ** depth) * t_leaf

    b_add = algo.add_bytes_override if algo.add_bytes_override is not None else hw.add_bytes
    t_add_mem = 0.0
    for j in range(depth):
        sub_n = n / (2 ** j)
        quad_elems = (sub_n / 2.0) ** 2
        ws_bytes = 6.0 * quad_elems * b_add
        bw_j = hw.effective_bw_gbs(ws_bytes) * 1e9
        vol_j = (7 ** j) * algo.alpha_mem * quad_elems * b_add
        t_add_mem += vol_j / bw_j

    t_eq = 0.0
    if algo.equilibration_passes > 0.0:
        eq_bytes = algo.equilibration_passes * (n ** 2) * hw.elem_bytes
        eq_bw = hw.effective_bw_gbs(3.0 * (n ** 2) * hw.elem_bytes) * 1e9
        t_eq = eq_bytes / eq_bw

    n_kernels = (7 ** depth) + (2 if algo.alpha_mem <= 20 else 6) * ((7 ** depth - 1) // 6)
    t_launch = n_kernels * algo.kernel_launch_us * 1e-6

    workspace_elems = algo.workspace_factor * (n ** 2) * (1.0 - 4.0 ** (-depth))
    workspace_mb = (workspace_elems * b_add) / (1024.0 * 1024.0)

    total = t_compute + t_add_mem + t_eq + t_launch
    return {
        "total_s": total,
        "compute_s": t_compute,
        "add_mem_s": t_add_mem,
        "eq_s": t_eq,
        "launch_s": t_launch,
        "workspace_mb": workspace_mb,
    }


def closed_form_crossover_n(hw: HardwareSpec, algo: AlgorithmCostModel, depth: int = 1) -> float:
    """
    Analytical closed-form crossover N*(k) in the large-N HBM-bound addition regime:
        N*(k) = I_ridge * (alpha_mem * b_add / 6) * ((7/4)^k - 1) / (1 - (7/8)^k)
                + I_ridge * (eq_passes * elem_bytes / 2) / (1 - (7/8)^k)
    """
    b_add = algo.add_bytes_override if algo.add_bytes_override is not None else hw.add_bytes
    num = ((7.0 / 4.0) ** depth) - 1.0
    den = 1.0 - ((7.0 / 8.0) ** depth)
    base = hw.ridge_point * (algo.alpha_mem * b_add / 6.0) * (num / den)
    eq_term = hw.ridge_point * (algo.equilibration_passes * hw.elem_bytes / 2.0) / den
    return base + eq_term


def numerical_crossover_n(hw: HardwareSpec, algo: AlgorithmCostModel, depth: int = 1) -> int:
    """Exact numerical crossover dimension N*(k) via binary search on the full roofline model."""
    lo, hi = 256, 262144
    if strassen_time_s(hw, algo, hi, depth)["total_s"] >= gemm_time_s(hw, hi, hi, hi):
        return -1
    while hi - lo > 64:
        mid = ((lo + hi) // 2 // 64) * 64
        if strassen_time_s(hw, algo, mid, depth)["total_s"] < gemm_time_s(hw, mid, mid, mid):
            hi = mid
        else:
            lo = mid
    return hi


def rectangular_decode_comparison(
    hw: HardwareSpec,
    m_values: List[int],
    n: int = 8192,
    k: int = 8192,
) -> List[Dict[str, float]]:
    """Compare standard GEMM/GEMV vs 1-level Strassen on rectangular LLM decode shapes (M << N, K)."""
    rows = []
    for m in m_values:
        t_gemm = gemm_time_s(hw, m, n, k)
        ai_gemm = (2.0 * m * n * k) / ((m * k + k * n + m * n) * hw.elem_bytes)
        m_pad = max(2, m + (m % 2))
        t_leaf = gemm_time_s(hw, m_pad // 2, n // 2, k // 2)
        t_leaves = 7.0 * t_leaf
        t_b_adds = (12.0 * (k * n / 4.0) * hw.add_bytes) / (hw.hbm_bw_gbs * 1e9)
        t_ac_adds = (12.0 * (m_pad * k / 4.0) + 14.0 * (m_pad * n / 4.0)) * hw.add_bytes / (hw.hbm_bw_gbs * 1e9)
        t_strassen = t_leaves + t_b_adds + t_ac_adds
        rows.append({
            "M": m,
            "AI_gemm": ai_gemm,
            "ridge_point": hw.ridge_point,
            "t_gemm_us": t_gemm * 1e6,
            "t_strassen_us": t_strassen * 1e6,
            "speedup": t_gemm / t_strassen,
        })
    return rows


def galactic_algorithm_crossover() -> List[Dict[str, float]]:
    """Theoretical crossover N* = (C_alg / 2)^(1 / (3 - omega)) for asymptotic fast matmul."""
    algos = [
        ("Strassen <2,2,2; 7>_R", math.log2(7), 6.0, "Practical above N* ~ 12K-21K on H100 FP16"),
        ("AlphaTensor <4,5,5; 76>_R", math.log(76) / (math.log(100) / 3.0), 18.0, "24% fewer mults per 4x5x5 block; high add overhead"),
        ("Coppersmith-Winograd (1990)", 2.375477, 1e10, "Galactic: laser method constant >= 10^10"),
        ("Alman-Williams / Duan-Wu-Zhou (2024)", 2.371552, 1e12, "Galactic: asymmetric hashing constant >> 10^12"),
        ("Hypothetical 9/4-Exponent (omega=2.25)", 2.25, 1e10, "Even with C=10^10, N* > 8.5e12 (>10^12)"),
    ]
    results = []
    for name, omega, c_const, note in algos:
        n_star = (c_const / 2.0) ** (1.0 / (3.0 - omega))
        mem_eb = (3.0 * (n_star ** 2) * 2.0) / 1e18
        results.append({
            "name": name,
            "omega": omega,
            "C_const": c_const,
            "N_star": n_star,
            "log10_N_star": math.log10(n_star),
            "mem_exabytes": mem_eb,
            "note": note,
        })
    return results


if __name__ == "__main__":
    print("=== Hardware Roofline Crossover N*(k=1, 2) ===")
    for hw_key, hw in HARDWARE_PROFILES.items():
        print(f"\n[{hw.name}] Peak={hw.peak_tflops} TF, BW={hw.hbm_bw_gbs} GB/s, Ridge={hw.ridge_point:.1f} FLOP/B")
        for a_key, algo in ALGO_MODELS.items():
            cf1 = closed_form_crossover_n(hw, algo, 1)
            num1 = numerical_crossover_n(hw, algo, 1)
            num2 = numerical_crossover_n(hw, algo, 2)
            t_g16 = gemm_time_s(hw, 16384, 16384, 16384)
            t_s16 = strassen_time_s(hw, algo, 16384, 1)["total_s"]
            t_g32 = gemm_time_s(hw, 32768, 32768, 32768)
            t_s32 = strassen_time_s(hw, algo, 32768, 2)["total_s"]
            print(f"  {a_key:20s}: N*(1) cf={cf1:7.0f} num={num1:6d} | N*(2) num={num2:6d} | "
                  f"16K(k=1)={t_g16/t_s16:.3f}x | 32K(k=2)={t_g32/t_s32:.3f}x")
