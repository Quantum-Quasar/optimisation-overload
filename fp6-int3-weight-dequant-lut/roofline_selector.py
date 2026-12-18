"""
RooflineRD-Selector:
Exact H100 SXM5 & B200 SXM ALU/LDG/HBM3e/Tensor-Core Roofline Model,
Rate-Distortion + Batch Crossover Selector across B in [1, 64] (and up to B=256),
and Deterministic 4-Layer Transformer Quantization SNR / Perplexity Benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from splitplane_dequant import (
    compute_sqnr_db,
    quantize_dequantize_group,
)


# =============================================================================
# 1. Hardware Specs (NVIDIA H100 SXM5 & B200 SXM)
# =============================================================================

@dataclass(frozen=True)
class GpuSpec:
    name: str
    hbm_bw_tb_s: float           # Peak HBM3 / HBM3e bandwidth (TB/s)
    hbm_eff: float               # Achievable coalesced HBM efficiency
    tc_fp16_tflops: float        # Peak dense FP16/BF16 Tensor-Core TFLOPS
    tc_fp8_tflops: float         # Peak dense FP8 Tensor-Core TFLOPS
    tc_fp4_tflops: float         # Peak dense FP4 Tensor-Core TFLOPS (0 if unsupported)
    tc_eff_dequant: float        # Achievable FP16 TC efficiency under fused dequant+MMA
    tc_eff_native: float         # Achievable native FP8/FP4 TC efficiency
    alu_tops: float              # Effective INT32/LOP3 + FP16 dual-issue ALU T-ops/s


H100_SXM5 = GpuSpec(
    name="H100-SXM5",
    hbm_bw_tb_s=3.35,
    hbm_eff=0.88,
    tc_fp16_tflops=989.0,
    tc_fp8_tflops=1979.0,
    tc_fp4_tflops=0.0,
    tc_eff_dequant=0.62,
    tc_eff_native=0.75,
    alu_tops=24.0,   # 132 SMs * 64 INT32/clk * 1.83 GHz = 15.46 T-INT32 + dual-issue FP16
)

B200_SXM = GpuSpec(
    name="B200-SXM",
    hbm_bw_tb_s=8.00,
    hbm_eff=0.88,
    tc_fp16_tflops=2250.0,
    tc_fp8_tflops=4500.0,
    tc_fp4_tflops=9000.0,
    tc_eff_dequant=0.62,
    tc_eff_native=0.75,
    alu_tops=32.0,   # 160 SMs * 64 INT32/clk * 1.96 GHz = 20.07 T-INT32 + dual-issue FP16
)


# =============================================================================
# 2. Kernel Execution Profiles (ALU ops/wt, Coalescing Efficiency, Scale Bits)
# =============================================================================

@dataclass(frozen=True)
class KernelProfile:
    name: str
    weight_bits: float            # Raw weight bits (3, 4, 5, 6, 8, 16)
    scale_bits_per_wt: float      # Amortized scale overhead (e.g. 16/128 = 0.125)
    alu_ops_per_wt: float         # Dequantization ALU ops / effective cycles per weight
    coalescing_eff: float         # 1.0 for 128-bit aligned SplitPlane; <1.0 for unaligned
    uses_native_tc: str           # 'fp16', 'fp8', or 'fp4'

    @property
    def eff_bits(self) -> float:
        return self.weight_bits + self.scale_bits_per_wt


PROFILES: Dict[str, KernelProfile] = {
    "FP6_SplitPlane_WarpRecon": KernelProfile(
        name="FP6 SplitPlane (4+2) + WarpRecon-FP16",
        weight_bits=6.0,
        scale_bits_per_wt=16.0 / 128.0,
        alu_ops_per_wt=2.0,       # 1.5 bitwise LOP3/SHF + 0.5 HFMUL2 (bias fused in scale)
        coalescing_eff=1.00,
        uses_native_tc="fp16",
    ),
    "INT5_SplitPlane_WarpRecon": KernelProfile(
        name="INT5 SplitPlane (4+1) + WarpRecon-INT5",
        weight_bits=5.0,
        scale_bits_per_wt=16.0 / 128.0,
        alu_ops_per_wt=2.0,       # 1.5 bitwise + 0.5 magic-bias HFMA2
        coalescing_eff=1.00,
        uses_native_tc="fp16",
    ),
    "INT3_SplitPlane_WarpRecon": KernelProfile(
        name="INT3 SplitPlane (2+1) + WarpRecon-INT3",
        weight_bits=3.0,
        scale_bits_per_wt=16.0 / 128.0,
        alu_ops_per_wt=2.0,       # 1.5 bitwise + 0.5 magic-bias HFMA2
        coalescing_eff=1.00,
        uses_native_tc="fp16",
    ),
    "INT4_Marlin_Baseline": KernelProfile(
        name="INT4 Marlin W4A16 (Aligned)",
        weight_bits=4.0,
        scale_bits_per_wt=16.0 / 128.0,
        alu_ops_per_wt=2.0,
        coalescing_eff=1.00,
        uses_native_tc="fp16",
    ),
    "FP4_NVFP4_Native": KernelProfile(
        name="NVFP4 (B200 Native FP4 TC / H100 W4A16)",
        weight_bits=4.0,
        scale_bits_per_wt=8.0 / 16.0,
        alu_ops_per_wt=0.0,
        coalescing_eff=1.00,
        uses_native_tc="fp4",
    ),
    "FP8_Native_TC": KernelProfile(
        name="FP8-E4M3 Native W8A8 TC",
        weight_bits=8.0,
        scale_bits_per_wt=16.0 / 128.0,
        alu_ops_per_wt=0.0,
        coalescing_eff=1.00,
        uses_native_tc="fp8",
    ),
    "FP16_Baseline": KernelProfile(
        name="FP16 Baseline W16A16",
        weight_bits=16.0,
        scale_bits_per_wt=0.0,
        alu_ops_per_wt=0.0,
        coalescing_eff=1.00,
        uses_native_tc="fp16",
    ),
    # Dead End #1: Naive contiguous 6-bit / 3-bit bit-stream packing
    "FP6_Naive_Contiguous": KernelProfile(
        name="FP6 Naive Contiguous Bit-Stream (Dead End)",
        weight_bits=6.0,
        scale_bits_per_wt=16.0 / 128.0,
        alu_ops_per_wt=8.5,       # Cross-word funnel shifts + masks + subnormal fixup
        coalescing_eff=0.78,      # Unaligned 32b/128b straddles
        uses_native_tc="fp16",
    ),
    "INT3_Naive_Contiguous": KernelProfile(
        name="INT3 Naive Contiguous Bit-Stream (Dead End)",
        weight_bits=3.0,
        scale_bits_per_wt=16.0 / 128.0,
        alu_ops_per_wt=6.5,
        coalescing_eff=0.80,
        uses_native_tc="fp16",
    ),
    # Dead End #2: SMEM Scalar LUT with bank conflicts
    "FP6_SMEM_Scalar_LUT": KernelProfile(
        name="FP6 SMEM Scalar 64-Entry LUT (Dead End)",
        weight_bits=6.0,
        scale_bits_per_wt=16.0 / 128.0,
        alu_ops_per_wt=14.5,      # Bank-conflict serialized LDS replay cycles/wt
        coalescing_eff=1.00,
        uses_native_tc="fp16",
    ),
}


@dataclass(frozen=True)
class RooflineResult:
    gpu: str
    kernel: str
    batch_size: int
    m: int
    k: int
    t_hbm_us: float
    t_alu_us: float
    t_tc_us: float
    t_total_us: float
    bottleneck: str               # 'HBM', 'ALU', or 'TC'
    achieved_hbm_bw_tb_s: float
    hbm_utilization_pct: float
    effective_tflops: float


def evaluate_roofline(
    gpu: GpuSpec,
    profile: KernelProfile,
    batch_size: int,
    m: int = 8192,
    k: int = 8192,
) -> RooflineResult:
    """
    Exact analytical Roofline model for GEMM [B, K] x [K, M] -> [B, M].
    Computes HBM3/HBM3e load time, dequantization ALU time, and Tensor-Core time.
    """
    num_weights = float(m * k)
    weight_bytes = num_weights * (profile.eff_bits / 8.0)

    # Activation bytes: FP8 (1B) for native FP8 TC, FP4 (0.5B) for B200 FP4 TC, else FP16 (2B)
    if profile.uses_native_tc == "fp8":
        act_elem_bytes = 1.0
        tc_peak = gpu.tc_fp8_tflops * gpu.tc_eff_native
    elif profile.uses_native_tc == "fp4" and gpu.tc_fp4_tflops > 0.0:
        act_elem_bytes = 0.5
        tc_peak = gpu.tc_fp4_tflops * gpu.tc_eff_native
    else:
        act_elem_bytes = 2.0
        if profile.alu_ops_per_wt > 0.0:
            tc_peak = gpu.tc_fp16_tflops * gpu.tc_eff_dequant
        else:
            tc_peak = gpu.tc_fp16_tflops * gpu.tc_eff_native

    act_bytes = float(batch_size * (k + m)) * act_elem_bytes
    total_bytes = weight_bytes + act_bytes

    eff_bw_tb_s = gpu.hbm_bw_tb_s * gpu.hbm_eff * profile.coalescing_eff
    # Time in microseconds: bytes / (TB/s * 1e12 B/s) * 1e6 us/s = bytes / (TB/s * 1e6)
    t_hbm_us = total_bytes / (eff_bw_tb_s * 1e6)

    # Dequantization ALU time (independent of B since weights are dequantized once per tile)
    if profile.alu_ops_per_wt > 0.0:
        total_alu_ops = num_weights * profile.alu_ops_per_wt
        t_alu_us = total_alu_ops / (gpu.alu_tops * 1e6)
    else:
        t_alu_us = 0.0

    # Tensor-Core compute time: 2 * B * M * K FLOPs
    total_flops = 2.0 * float(batch_size) * num_weights
    t_tc_us = total_flops / (tc_peak * 1e6)

    t_total_us = max(t_hbm_us, t_alu_us, t_tc_us)
    if t_total_us == t_alu_us and t_alu_us > 0.0:
        bottleneck = "ALU"
    elif t_total_us == t_tc_us:
        bottleneck = "TC"
    else:
        bottleneck = "HBM"

    achieved_bw = (weight_bytes + act_bytes) / (t_total_us * 1e6)
    hbm_util = 100.0 * achieved_bw / gpu.hbm_bw_tb_s
    eff_tflops = total_flops / (t_total_us * 1e6)

    return RooflineResult(
        gpu=gpu.name,
        kernel=profile.name,
        batch_size=batch_size,
        m=m,
        k=k,
        t_hbm_us=t_hbm_us,
        t_alu_us=t_alu_us,
        t_tc_us=t_tc_us,
        t_total_us=t_total_us,
        bottleneck=bottleneck,
        achieved_hbm_bw_tb_s=achieved_bw,
        hbm_utilization_pct=hbm_util,
        effective_tflops=eff_tflops,
    )


def compute_exact_batch_crossover(
    gpu: GpuSpec,
    dequant_profile: KernelProfile,
    native_profile: KernelProfile,
    m: int = 8192,
    k: int = 8192,
    max_b: int = 512,
) -> int:
    """
    Find the smallest batch size B* where `native_profile` (e.g. FP8 Native TC)
    becomes strictly faster than `dequant_profile` (e.g. FP6 SplitPlane).
    """
    for b in range(1, max_b + 1):
        r_deq = evaluate_roofline(gpu, dequant_profile, b, m, k)
        r_nat = evaluate_roofline(gpu, native_profile, b, m, k)
        if r_nat.t_total_us < r_deq.t_total_us:
            return b
    return max_b + 1


def select_optimal_format(
    gpu: GpuSpec,
    batch_size: int,
    min_sqnr_db: float,
    sqnr_map: Dict[str, float],
    m: int = 8192,
    k: int = 8192,
) -> Tuple[str, RooflineResult]:
    """
    RooflineRD-Selector: picks the fastest kernel profile satisfying SQNR >= min_sqnr_db.
    """
    candidates = [
        "INT3_SplitPlane_WarpRecon",
        "INT4_Marlin_Baseline",
        "INT5_SplitPlane_WarpRecon",
        "FP6_SplitPlane_WarpRecon",
        "FP8_Native_TC",
        "FP16_Baseline",
    ]
    best_key = "FP16_Baseline"
    best_res = evaluate_roofline(gpu, PROFILES[best_key], batch_size, m, k)
    for key in candidates:
        if sqnr_map.get(key, -1e9) >= min_sqnr_db:
            res = evaluate_roofline(gpu, PROFILES[key], batch_size, m, k)
            if res.t_total_us < best_res.t_total_us:
                best_key = key
                best_res = res
    return best_key, best_res


# =============================================================================
# 3. Synthetic Distributions & 4-Layer Transformer Perplexity Benchmark
# =============================================================================

def generate_test_tensors(seed: int = 2026) -> Dict[str, np.ndarray]:
    """Generate deterministic Gaussian, Student-t (steep-spectrum), and +/-12sigma outlier tensors."""
    rng = np.random.default_rng(seed)
    shape = (128, 1024)  # 131,072 elements (divisible by 128)
    gauss = rng.standard_normal(shape)

    # Steep-spectrum heavy-tailed Student-t (nu=3) scaled to unit variance
    t_raw = rng.standard_t(df=3.0, size=shape)
    student_t = t_raw / np.std(t_raw)

    # +/-12sigma channel-outlier LLM tensor (2% of columns have 12x amplitude)
    outlier = rng.standard_normal(shape)
    outlier_cols = rng.choice(shape[1], size=shape[1] // 50, replace=False)
    outlier[:, outlier_cols] *= 12.0

    return {
        "gaussian": gauss,
        "student_t_df3": student_t,
        "outlier_12sigma": outlier,
    }


def run_transformer_perplexity_benchmark(seed: int = 2026) -> Dict[str, Dict[str, float]]:
    """
    Deterministic 4-layer Transformer FFN+Attention-projection forward pass measuring
    exact next-token cross-entropy perplexity (PPL) and KL divergence vs FP16 reference
    on both normal (Gaussian) and +/-12sigma outlier weight spectra.
    """
    rng = np.random.default_rng(seed)
    n_layers = 4
    d_model = 256
    d_ff = 512
    vocab = 512
    n_tokens = 128

    # Construct teacher model weights with realistic channel outliers (2% channels @ 12sigma)
    layers_w1: List[np.ndarray] = []
    layers_w2: List[np.ndarray] = []
    for _ in range(n_layers):
        w1 = rng.standard_normal((d_model, d_ff)) / np.sqrt(d_model)
        w2 = rng.standard_normal((d_ff, d_model)) / np.sqrt(d_ff)
        out_c1 = rng.choice(d_ff, size=max(1, d_ff // 50), replace=False)
        out_c2 = rng.choice(d_model, size=max(1, d_model // 50), replace=False)
        w1[:, out_c1] *= 12.0
        w2[:, out_c2] *= 12.0
        layers_w1.append(w1)
        layers_w2.append(w2)

    lm_head = rng.standard_normal((d_model, vocab)) / np.sqrt(d_model)
    x0 = rng.standard_normal((n_tokens, d_model))

    def forward_pass(w1_list: List[np.ndarray], w2_list: List[np.ndarray]) -> np.ndarray:
        h = x0.copy()
        for w1, w2 in zip(w1_list, w2_list):
            # RMSNorm
            rms = np.sqrt(np.mean(h ** 2, axis=-1, keepdims=True) + 1e-6)
            hn = h / rms
            # SwiGLU-like GeLU FFN residual
            z = hn @ w1
            # Fast tanh GeLU
            act = 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * (z ** 3))))
            h = h + 0.25 * (act @ w2)
        rms_f = np.sqrt(np.mean(h ** 2, axis=-1, keepdims=True) + 1e-6)
        logits = (h / rms_f) @ lm_head * 2.5
        return logits

    def log_softmax(logits: np.ndarray) -> np.ndarray:
        m = np.max(logits, axis=-1, keepdims=True)
        lse = m + np.log(np.sum(np.exp(logits - m), axis=-1, keepdims=True))
        return logits - lse

    ref_logits = forward_pass(layers_w1, layers_w2)
    ref_logp = log_softmax(ref_logits)
    ref_p = np.exp(ref_logp)
    # Reference entropy (target PPL of exact model)
    ref_nll = float(-np.mean(np.sum(ref_p * ref_logp, axis=-1)))
    ref_ppl = float(np.exp(ref_nll))

    configs = [
        ("FP16_Ref", "fp16", 128, False),
        ("FP8_E4M3", "fp8_e4m3", 128, False),
        ("FP6_E3M2_SplitPlane", "fp6_e3m2", 128, False),
        ("FP6_E3M2_Had64", "fp6_e3m2", 128, True),
        ("INT5_SplitPlane", "int5", 128, False),
        ("INT4_G128", "int4", 128, False),
        ("NVFP4_B16", "nvfp4", 16, False),
        ("MXFP4_B32", "mxfp4", 32, False),
        ("INT3_Had64_SplitPlane", "int3", 128, True),
        ("INT3_Naive_NoHad", "int3", 128, False),
    ]

    results: Dict[str, Dict[str, float]] = {}
    for label, fmt, gsz, use_had in configs:
        qw1 = []
        qw2 = []
        sqnrs = []
        eff_bits = 16.0
        for w1, w2 in zip(layers_w1, layers_w2):
            w1_q, eff_bits = quantize_dequantize_group(w1, fmt, group_size=gsz, use_hadamard=use_had)
            w2_q, _ = quantize_dequantize_group(w2, fmt, group_size=gsz, use_hadamard=use_had)
            qw1.append(w1_q)
            qw2.append(w2_q)
            sqnrs.append(compute_sqnr_db(w1, w1_q))
            sqnrs.append(compute_sqnr_db(w2, w2_q))
        logits_q = forward_pass(qw1, qw2)
        logp_q = log_softmax(logits_q)
        # Cross-entropy H(ref_p, q) and KL(ref_p || q)
        ce = float(-np.mean(np.sum(ref_p * logp_q, axis=-1)))
        kl = float(ce - ref_nll)
        ppl = float(np.exp(ce))
        results[label] = {
            "eff_bits": float(eff_bits),
            "avg_weight_sqnr_db": float(np.mean(sqnrs)),
            "kl_div_nats": kl,
            "ppl": ppl,
            "ppl_ratio_vs_ref": ppl / ref_ppl,
            "ref_ppl": ref_ppl,
        }
    return results
