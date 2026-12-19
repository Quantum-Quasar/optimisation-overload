"""End-to-End Edge NPU Quantized Inference Simulator (`EdgeNPU-QuantSpecSim`).

Composes five coupled edge-NPU subsystems on mobile/edge unified-memory SoCs
(8 GB @ 5 W smartphone, 16 GB @ 10 W tablet/edge, 32 GB @ 15 W AI-PC/Jetson):
  1. LPDDR5X unified-memory bandwidth roofline & capacity feasibility
  2. Weight quantization formats (FP16, W8A8, W4A8, NVFP4, W2A8)
  3. KV-cache compression (FP16, INT8, INT4, INT2) across context lengths 2K..32K
  4. Speculative small-draft verification (gamma=0..8, acceptance alpha)
  5. First-order RC thermal ODE + DVFS clock throttling governor (burst vs sustained tok/s & J/tok)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class EdgeSoCProfile:
    """Hardware profile for a mobile/edge unified-memory NPU SoC."""

    name: str
    unified_mem_gb: float     # Total unified LPDDR5X capacity (8, 16, 32 GB)
    os_reserve_gb: float      # OS + background apps reservation
    lpddr5x_bw_gbs: float     # Peak LPDDR5X bandwidth (GB/s)
    bw_efficiency: float      # Effective sustained DRAM utilization (~0.80)
    npu_tops_int8: float      # Peak NPU INT8/FP8 TOPS at nominal boost clock
    npu_tops_fp4: float       # Peak NPU FP4/W4A8 TOPS (with native dequant/FP4 MACs)
    tdp_watts: float          # Sustained thermal power envelope (5, 10, 15 W)
    burst_power_cap_w: float  # Short-term peak SoC power before thermal trip (W)
    r_th_c_per_w: float       # Thermal resistance (deg C / W)
    c_th_j_per_c: float       # Thermal capacitance (J / deg C)
    t_amb_c: float = 25.0     # Ambient temperature (deg C)
    t_max_c: float = 85.0     # Junction/skin throttle threshold (deg C)

    @property
    def usable_mem_gb(self) -> float:
        return self.unified_mem_gb - self.os_reserve_gb

    @property
    def eff_bw_gbs(self) -> float:
        return self.lpddr5x_bw_gbs * self.bw_efficiency


@dataclass(frozen=True)
class QuantFormat:
    """Weight quantization format specification."""

    name: str
    eff_bpw: float            # Effective bits per weight (including microscales/zeros)
    tops_mode: str            # "fp16", "int8", or "fp4"
    ppl_delta_8b: float       # Calibrated WikiText-2 PPL delta on 8B model vs FP16 (5.45)
    energy_per_byte_pj: float # LPDDR5X + dequant energy per weight byte (pJ/B)


@dataclass(frozen=True)
class KVFormat:
    """KV-cache precision/compression format specification."""

    name: str
    eff_bits: float           # Effective bits per KV element (including group scales)
    ppl_delta_ctx16k: float   # Long-context (16K) PPL degradation vs FP16 KV


@dataclass(frozen=True)
class InferenceConfig:
    """Composed end-to-end edge inference configuration."""

    label: str
    model_params_b: float     # Target model size in billions (e.g., 7.5B / 8B)
    num_layers: int           # Target transformer layers (e.g., 32)
    kv_heads: int             # GQA KV heads (e.g., 8)
    head_dim: int             # Head dim (e.g., 128)
    context_len: int          # Active sequence length (e.g., 4096 or 16384)
    weight_fmt: QuantFormat
    kv_fmt: KVFormat
    spec_gamma: int           # Draft lookahead tokens (0 = autoregressive)
    spec_alpha: float         # Token acceptance rate alpha in (0, 1)
    draft_params_b: float     # Small draft model size in billions (e.g., 0.35B)
    thermal_governor: str     # "adaptive_dvfs" or "naive_burst_throttle"


@dataclass
class SimResult:
    """Full end-to-end simulated metrics for one (SoC, Config) pair."""

    soc_name: str
    config_label: str
    fits_memory: bool
    total_mem_gb: float
    usable_mem_gb: float
    weights_gb: float
    kv_gb: float
    draft_gb: float
    burst_tok_s: float
    sustained_tok_s: float
    throttle_ratio: float         # sustained_tok_s / burst_tok_s
    time_to_throttle_s: float     # Seconds until T(t) hits T_max (inf if never throttles)
    burst_power_w: float
    sustained_power_w: float
    steady_temp_c: float
    joules_per_token: float       # Sustained J/token = sustained_power_w / sustained_tok_s
    estimated_ppl: float
    ppl_delta_vs_fp16: float
    expected_accepted_tokens: float


# Standard Edge SoC Profiles (8-32 GB unified memory, 5-15 W TDP)
SOC_PROFILES: Dict[str, EdgeSoCProfile] = {
    "Mobile-8GB-5W": EdgeSoCProfile(
        name="Mobile-8GB-5W",
        unified_mem_gb=8.0,
        os_reserve_gb=2.2,
        lpddr5x_bw_gbs=76.8,      # Dual-channel LPDDR5X-9600
        bw_efficiency=0.80,
        npu_tops_int8=45.0,
        npu_tops_fp4=72.0,
        tdp_watts=5.0,
        burst_power_cap_w=11.5,
        r_th_c_per_w=12.0,        # 25 + 5*12 = 85 C exact steady-state TDP
        c_th_j_per_c=2.8,         # Compact phone chassis (~15-25s thermal constant)
    ),
    "Tablet-16GB-10W": EdgeSoCProfile(
        name="Tablet-16GB-10W",
        unified_mem_gb=16.0,
        os_reserve_gb=3.0,
        lpddr5x_bw_gbs=102.4,
        bw_efficiency=0.82,
        npu_tops_int8=68.0,
        npu_tops_fp4=115.0,
        tdp_watts=10.0,
        burst_power_cap_w=18.0,
        r_th_c_per_w=6.0,         # 25 + 10*6 = 85 C
        c_th_j_per_c=6.5,
    ),
    "EdgePC-32GB-15W": EdgeSoCProfile(
        name="EdgePC-32GB-15W",
        unified_mem_gb=32.0,
        os_reserve_gb=4.0,
        lpddr5x_bw_gbs=136.5,
        bw_efficiency=0.84,
        npu_tops_int8=95.0,
        npu_tops_fp4=165.0,
        tdp_watts=15.0,
        burst_power_cap_w=26.0,
        r_th_c_per_w=4.0,         # 25 + 15*4 = 85 C
        c_th_j_per_c=12.0,
    ),
}

QUANT_FORMATS: Dict[str, QuantFormat] = {
    "FP16": QuantFormat("FP16", eff_bpw=16.0, tops_mode="fp16", ppl_delta_8b=0.00, energy_per_byte_pj=92.0),
    "W8A8": QuantFormat("W8A8", eff_bpw=8.125, tops_mode="int8", ppl_delta_8b=0.04, energy_per_byte_pj=96.0),
    "W4A8": QuantFormat("W4A8", eff_bpw=4.25, tops_mode="fp4", ppl_delta_8b=0.22, energy_per_byte_pj=104.0),
    "NVFP4": QuantFormat("NVFP4", eff_bpw=4.50, tops_mode="fp4", ppl_delta_8b=0.11, energy_per_byte_pj=100.0),
    "W2A8": QuantFormat("W2A8", eff_bpw=2.25, tops_mode="fp4", ppl_delta_8b=3.85, energy_per_byte_pj=112.0),
}

KV_FORMATS: Dict[str, KVFormat] = {
    "FP16-KV": KVFormat("FP16-KV", eff_bits=16.0, ppl_delta_ctx16k=0.00),
    "INT8-KV": KVFormat("INT8-KV", eff_bits=8.25, ppl_delta_ctx16k=0.02),
    "INT4-KV": KVFormat("INT4-KV", eff_bits=4.35, ppl_delta_ctx16k=0.07),
    "INT2-KV": KVFormat("INT2-KV", eff_bits=2.35, ppl_delta_ctx16k=1.95),
}


def expected_accepted_tokens(alpha: float, gamma: int) -> float:
    """Exact speculative decoding expected accepted tokens per verification step."""
    if gamma <= 0:
        return 1.0
    if abs(1.0 - alpha) < 1e-9:
        return float(gamma + 1)
    return (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)


def simulate_thermal_transient(
    soc: EdgeSoCProfile,
    burst_power_w: float,
    horizon_s: float = 120.0,
    dt_s: float = 0.25,
) -> Tuple[float, float]:
    """Integrate 1st-order RC thermal ODE C_th * dT/dt = P - (T - T_amb) / R_th.

    Returns (time_to_throttle_s, unthrottled_steady_temp_c).
    """
    unthrottled_t_ss = soc.t_amb_c + burst_power_w * soc.r_th_c_per_w
    if unthrottled_t_ss <= soc.t_max_c:
        return float("inf"), unthrottled_t_ss

    # Analytical + numerical RC check: T(t) = T_amb + P*R_th*(1 - exp(-t / (R_th*C_th)))
    tau_th = soc.r_th_c_per_w * soc.c_th_j_per_c
    ratio = (soc.t_max_c - soc.t_amb_c) / (burst_power_w * soc.r_th_c_per_w)
    t_hit = -tau_th * math.log(max(1e-12, 1.0 - ratio))
    return t_hit, unthrottled_t_ss


def simulate_inference(
    soc: EdgeSoCProfile,
    cfg: InferenceConfig,
    base_fp16_ppl: float = 5.45,
) -> SimResult:
    """Simulate memory feasibility, LPDDR5X roofline, SpecDec amortization, and thermal steady-state."""
    # 1. Exact Unified Memory Breakdown (in GiB = 2^30 bytes; reported as GB)
    bytes_weights = cfg.model_params_b * 1e9 * (cfg.weight_fmt.eff_bpw / 8.0)
    # KV cache: 2 (K,V) * num_layers * kv_heads * head_dim * context_len * eff_bits / 8
    bytes_kv = (
        2.0 * cfg.num_layers * cfg.kv_heads * cfg.head_dim * cfg.context_len * (cfg.kv_fmt.eff_bits / 8.0)
    )
    bytes_draft = (
        cfg.draft_params_b * 1e9 * (4.50 / 8.0) if cfg.spec_gamma > 0 else 0.0
    )
    bytes_act = 0.22 * (1024.0 ** 3)  # ~220 MB scratchpad/activation buffers

    gb = 1024.0 ** 3
    weights_gb = bytes_weights / gb
    kv_gb = bytes_kv / gb
    draft_gb = bytes_draft / gb
    total_mem_gb = soc.os_reserve_gb + weights_gb + kv_gb + draft_gb + (bytes_act / gb)
    fits = total_mem_gb <= soc.unified_mem_gb

    ppl_delta = cfg.weight_fmt.ppl_delta_8b + cfg.kv_fmt.ppl_delta_ctx16k * (cfg.context_len / 16384.0)
    est_ppl = base_fp16_ppl + ppl_delta
    tau_acc = expected_accepted_tokens(cfg.spec_alpha, cfg.spec_gamma)

    if not fits:
        return SimResult(
            soc_name=soc.name,
            config_label=cfg.label,
            fits_memory=False,
            total_mem_gb=total_mem_gb,
            usable_mem_gb=soc.usable_mem_gb,
            weights_gb=weights_gb,
            kv_gb=kv_gb,
            draft_gb=draft_gb,
            burst_tok_s=0.0,
            sustained_tok_s=0.0,
            throttle_ratio=0.0,
            time_to_throttle_s=0.0,
            burst_power_w=0.0,
            sustained_power_w=0.0,
            steady_temp_c=soc.t_amb_c,
            joules_per_token=float("inf"),
            estimated_ppl=est_ppl,
            ppl_delta_vs_fp16=ppl_delta,
            expected_accepted_tokens=tau_acc,
        )

    # 2. LPDDR5X Bandwidth + NPU Compute Roofline (per verification step producing tau_acc tokens)
    # Target model reads weights once, plus KV cache (batched across gamma+1 query positions with
    # ~1.0 + 0.15*gamma effective KV bandwidth factor due to GQA KV reuse across verification tree)
    target_bytes_step = bytes_weights + bytes_kv * (1.0 + 0.12 * cfg.spec_gamma)
    draft_bytes_step = cfg.spec_gamma * (bytes_draft + 0.08 * bytes_kv)
    total_bytes_step = target_bytes_step + draft_bytes_step

    t_mem_s = total_bytes_step / (soc.eff_bw_gbs * 1e9)

    # NPU compute time for (gamma + 1) target tokens + gamma draft tokens (2 * params FLOPs/tok)
    flops_target = 2.0 * cfg.model_params_b * 1e9 * (cfg.spec_gamma + 1)
    flops_draft = 2.0 * cfg.draft_params_b * 1e9 * cfg.spec_gamma if cfg.spec_gamma > 0 else 0.0
    if cfg.weight_fmt.tops_mode == "fp16":
        eff_tops = soc.npu_tops_int8 * 0.45 * 0.65
    elif cfg.weight_fmt.tops_mode == "int8":
        eff_tops = soc.npu_tops_int8 * 0.70
    else:
        eff_tops = soc.npu_tops_fp4 * 0.72
    t_comp_s = (flops_target + flops_draft) / (eff_tops * 1e12)

    # Roofline step time (s) at nominal boost clock
    t_step_burst_s = max(t_mem_s, t_comp_s)
    burst_tok_s = tau_acc / t_step_burst_s

    # 3. Dynamic + Static SoC Power Model at Burst Clock
    p_static_w = 0.22 * soc.tdp_watts
    e_dram_j = total_bytes_step * (cfg.weight_fmt.energy_per_byte_pj * 1e-12)
    # Active NPU MAC + SRAM + interconnect compute energy (~1.8 pJ/OP on 3nm mobile NPU at boost Vdd)
    e_comp_j = (flops_target + flops_draft) * 1.8e-12
    p_dyn_burst_w = (e_dram_j + e_comp_j) / t_step_burst_s
    burst_power_w = min(soc.burst_power_cap_w, p_static_w + p_dyn_burst_w)

    # 4. Thermal Throttling Clock Governor (Steady-State sustained tok/s & J/token)
    t_hit_s, unthrottled_t_ss = simulate_thermal_transient(soc, burst_power_w)

    if burst_power_w <= soc.tdp_watts:
        sustained_power_w = burst_power_w
        sustained_tok_s = burst_tok_s
        steady_temp_c = unthrottled_t_ss
    else:
        sustained_power_w = soc.tdp_watts
        steady_temp_c = soc.t_amb_c + sustained_power_w * soc.r_th_c_per_w
        p_dyn_avail = max(0.2, sustained_power_w - p_static_w)
        dyn_ratio = min(1.0, p_dyn_avail / max(1e-9, burst_power_w - p_static_w))

        if cfg.thermal_governor == "adaptive_dvfs":
            # Optimal DVFS voltage+frequency scaling: P_dyn ~ f^2.1 -> f_scale = dyn_ratio^(1/2.1)
            # Gives sublinear throughput drop per Watt saved (huge J/tok advantage!)
            f_scale = dyn_ratio ** (1.0 / 2.1)
            sustained_tok_s = burst_tok_s * f_scale
        else:
            # Naive burst-and-hard-throttle (duty-cycle / hysteresis sawtooth at peak voltage):
            # P_dyn scales linearly with duty cycle (~1.0 exponent) + 12% hysteresis penalty
            f_scale = dyn_ratio * 0.88
            sustained_tok_s = burst_tok_s * f_scale

    throttle_ratio = sustained_tok_s / burst_tok_s if burst_tok_s > 0 else 0.0
    joules_per_tok = sustained_power_w / sustained_tok_s if sustained_tok_s > 0 else float("inf")

    return SimResult(
        soc_name=soc.name,
        config_label=cfg.label,
        fits_memory=True,
        total_mem_gb=total_mem_gb,
        usable_mem_gb=soc.usable_mem_gb,
        weights_gb=weights_gb,
        kv_gb=kv_gb,
        draft_gb=draft_gb,
        burst_tok_s=burst_tok_s,
        sustained_tok_s=sustained_tok_s,
        throttle_ratio=throttle_ratio,
        time_to_throttle_s=t_hit_s,
        burst_power_w=burst_power_w,
        sustained_power_w=sustained_power_w,
        steady_temp_c=steady_temp_c,
        joules_per_token=joules_per_tok,
        estimated_ppl=est_ppl,
        ppl_delta_vs_fp16=ppl_delta,
        expected_accepted_tokens=tau_acc,
    )


def build_benchmark_configs(context_len: int = 8192) -> List[InferenceConfig]:
    """Standard 7B/8B edge LLM configurations for Pareto & graveyard evaluation."""
    base_kwargs = dict(model_params_b=7.5, num_layers=32, kv_heads=8, head_dim=128, context_len=context_len)
    return [
        InferenceConfig("FP16 + FP16-KV (AR)", **base_kwargs, weight_fmt=QUANT_FORMATS["FP16"], kv_fmt=KV_FORMATS["FP16-KV"], spec_gamma=0, spec_alpha=0.0, draft_params_b=0.0, thermal_governor="adaptive_dvfs"),
        InferenceConfig("W8A8 + FP16-KV (AR)", **base_kwargs, weight_fmt=QUANT_FORMATS["W8A8"], kv_fmt=KV_FORMATS["FP16-KV"], spec_gamma=0, spec_alpha=0.0, draft_params_b=0.0, thermal_governor="adaptive_dvfs"),
        InferenceConfig("W4A8 + FP16-KV (AR)", **base_kwargs, weight_fmt=QUANT_FORMATS["W4A8"], kv_fmt=KV_FORMATS["FP16-KV"], spec_gamma=0, spec_alpha=0.0, draft_params_b=0.0, thermal_governor="adaptive_dvfs"),
        InferenceConfig("W4A8 + INT4-KV + Spec(g=4)", **base_kwargs, weight_fmt=QUANT_FORMATS["W4A8"], kv_fmt=KV_FORMATS["INT4-KV"], spec_gamma=4, spec_alpha=0.78, draft_params_b=0.35, thermal_governor="adaptive_dvfs"),
        InferenceConfig("NVFP4 + INT4-KV + Spec(g=4) [Ours]", **base_kwargs, weight_fmt=QUANT_FORMATS["NVFP4"], kv_fmt=KV_FORMATS["INT4-KV"], spec_gamma=4, spec_alpha=0.78, draft_params_b=0.35, thermal_governor="adaptive_dvfs"),
        InferenceConfig("NVFP4 + INT4-KV + NaiveThrottle", **base_kwargs, weight_fmt=QUANT_FORMATS["NVFP4"], kv_fmt=KV_FORMATS["INT4-KV"], spec_gamma=4, spec_alpha=0.78, draft_params_b=0.35, thermal_governor="naive_burst_throttle"),
        InferenceConfig("NVFP4 + INT4-KV + OverSpec(g=8)", **base_kwargs, weight_fmt=QUANT_FORMATS["NVFP4"], kv_fmt=KV_FORMATS["INT4-KV"], spec_gamma=8, spec_alpha=0.68, draft_params_b=0.35, thermal_governor="naive_burst_throttle"),
        InferenceConfig("W2A8 + INT2-KV (Collapsed)", **base_kwargs, weight_fmt=QUANT_FORMATS["W2A8"], kv_fmt=KV_FORMATS["INT2-KV"], spec_gamma=4, spec_alpha=0.55, draft_params_b=0.35, thermal_governor="adaptive_dvfs"),
    ]


def run_benchmark_suite(context_len: int = 8192) -> Dict[str, List[SimResult]]:
    """Run all configs across 8GB-5W, 16GB-10W, and 32GB-15W edge SoCs."""
    configs = build_benchmark_configs(context_len=context_len)
    return {
        soc_name: [simulate_inference(soc, cfg) for cfg in configs]
        for soc_name, soc in SOC_PROFILES.items()
    }


if __name__ == "__main__":
    suite = run_benchmark_suite(context_len=8192)
    for soc_name, results in suite.items():
        soc = SOC_PROFILES[soc_name]
        print(f"\n=== {soc_name} (Unified={soc.unified_mem_gb:.0f}GB, BW={soc.lpddr5x_bw_gbs:.1f}GB/s, TDP={soc.tdp_watts:.0f}W, ctx=8K) ===")
        for r in results:
            if not r.fits_memory:
                print(f"  {r.config_label:36s} | OOM ({r.total_mem_gb:5.2f} GB > {soc.unified_mem_gb:.0f} GB)")
            else:
                t_str = f"{r.time_to_throttle_s:4.1f}s" if math.isfinite(r.time_to_throttle_s) else "  inf"
                print(
                    f"  {r.config_label:36s} | mem={r.total_mem_gb:4.2f}GB | "
                    f"burst={r.burst_tok_s:5.1f} -> sust={r.sustained_tok_s:5.1f} tok/s ({r.throttle_ratio*100:4.0f}%) | "
                    f"t_thr={t_str} | {r.joules_per_token:5.3f} J/tok | PPL={r.estimated_ppl:5.2f} (+{r.ppl_delta_vs_fp16:4.2f})"
                )
