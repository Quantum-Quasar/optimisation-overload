"""
Physics-grounded GPU V-f / Power Model and Roofline LLM Step Estimator.

Calibrated to modern NVIDIA H100 SXM5 (700 W TDP, 80 GB HBM3, 3.35 TB/s) and
NVIDIA B200 SXM (1000 W TDP, 192 GB HBM3e, 8.0 TB/s) characteristics:
  - Dynamic SM power: P_dyn(f, u_sm) = C_eff * (alpha_clk + (1 - alpha_clk) * u_sm) * V(f)^2 * f
  - Voltage-frequency curve V(f): convex CMOS scaling above f_knee
  - Static / leakage power: P_board + P_leak0 * (V(f)/V_ref)^gamma_leak
  - HBM3/3e subsystem power: P_hbm_idle + u_mem * P_hbm_act (decoupled from SM clock)
  - Explicit separation of compute-bound prefill vs. memory-bandwidth-bound decode
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple


@dataclass(frozen=True)
class GPUSpec:
    """Physical and architectural parameters for a datacenter GPU."""

    name: str
    tdp_w: float
    f_min_mhz: float
    f_max_mhz: float
    f_knee_mhz: float
    v_min_v: float
    v_lin_span_v: float
    v_sup_span_v: float
    v_sup_exp: float
    peak_bf16_tflops: float
    peak_fp8_tflops: float
    hbm_bw_tb_s: float
    hbm_capacity_gb: float
    # Power decomposition parameters (calibrated to TDP at f_max, u_sm=1.0, u_mem=0.65)
    p_board_w: float
    p_leak_ref_w: float
    gamma_leak: float
    p_hbm_idle_w: float
    p_hbm_act_w: float
    alpha_clk: float  # Fraction of SM dynamic power burned by clock tree/ungated logic at u_sm=0
    eta_comp: float   # Achieved Tensor Core efficiency on dense GEMM (e.g., 0.72)
    eta_mem: float    # Achieved HBM bandwidth efficiency on decode GEMV (e.g., 0.80)
    step_overhead_ms: float  # Fixed per-step kernel launch/sync overhead (ms)
    c_eff: float      # Effective switched capacitance coefficient (W / (V^2 * GHz))

    def voltage(self, f_mhz: float) -> float:
        """Convex CMOS V(f) curve in Volts, clamped to [f_min, f_max]."""
        f = max(self.f_min_mhz, min(self.f_max_mhz, f_mhz))
        lin_frac = (f - self.f_min_mhz) / (self.f_max_mhz - self.f_min_mhz)
        if f > self.f_knee_mhz:
            sup_frac = (f - self.f_knee_mhz) / (self.f_max_mhz - self.f_knee_mhz)
        else:
            sup_frac = 0.0
        return self.v_min_v + self.v_lin_span_v * lin_frac + self.v_sup_span_v * (sup_frac ** self.v_sup_exp)

    def v_ref(self) -> float:
        return self.voltage(self.f_max_mhz)

    def peak_tflops(self, f_mhz: float, dtype: Literal["fp8", "bf16"] = "fp8") -> float:
        base = self.peak_fp8_tflops if dtype == "fp8" else self.peak_bf16_tflops
        return base * (f_mhz / self.f_max_mhz)

    def effective_ridge_point(self, dtype: Literal["fp8", "bf16"] = "fp8") -> float:
        """Effective roofline ridge point I*_eff (FLOP/Byte) at f_max."""
        peak = self.peak_fp8_tflops if dtype == "fp8" else self.peak_bf16_tflops
        return (self.eta_comp * peak) / (self.eta_mem * self.hbm_bw_tb_s)

    def ridge_frequency(self, arithmetic_intensity: float, dtype: Literal["fp8", "bf16"] = "fp8") -> float:
        """Exact SM frequency (MHz) where t_comp(f) == t_mem for a given arithmetic intensity."""
        i_star = self.effective_ridge_point(dtype=dtype)
        f_req = self.f_max_mhz * (arithmetic_intensity / i_star)
        return max(self.f_min_mhz, min(self.f_max_mhz, f_req))

    def power_breakdown(self, f_mhz: float, u_sm: float, u_mem: float) -> Tuple[float, float, float, float]:
        """
        Return (P_total, P_sm_dyn, P_static, P_hbm) in Watts.
        u_sm in [0, 1]: active Tensor Core / SM execution duty cycle.
        u_mem in [0, 1]: active HBM bandwidth utilization.
        """
        f = max(self.f_min_mhz, min(self.f_max_mhz, f_mhz))
        u_sm_c = max(0.0, min(1.0, u_sm))
        u_mem_c = max(0.0, min(1.0, u_mem))

        v = self.voltage(f)
        f_ghz = f / 1000.0
        act_factor = self.alpha_clk + (1.0 - self.alpha_clk) * u_sm_c
        p_sm_dyn = self.c_eff * act_factor * (v ** 2) * f_ghz
        p_leak = self.p_leak_ref_w * ((v / self.v_ref()) ** self.gamma_leak)
        p_static = self.p_board_w + p_leak
        p_hbm = self.p_hbm_idle_w + u_mem_c * self.p_hbm_act_w
        p_total = p_sm_dyn + p_static + p_hbm
        return p_total, p_sm_dyn, p_static, p_hbm

    def total_power(self, f_mhz: float, u_sm: float, u_mem: float) -> float:
        return self.power_breakdown(f_mhz, u_sm, u_mem)[0]

    def max_freq_under_power_cap(self, p_cap_w: float, u_sm: float, u_mem: float) -> float:
        """
        Solve P_total(f, u_sm, u_mem) <= p_cap_w via monotone bisection.
        Models hardware power-capping (`nvidia-smi -pl`).
        """
        if self.total_power(self.f_max_mhz, u_sm, u_mem) <= p_cap_w:
            return self.f_max_mhz
        if self.total_power(self.f_min_mhz, u_sm, u_mem) >= p_cap_w:
            return self.f_min_mhz
        lo, hi = self.f_min_mhz, self.f_max_mhz
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if self.total_power(mid, u_sm, u_mem) <= p_cap_w:
                lo = mid
            else:
                hi = mid
        return lo


def _calibrate_c_eff(
    tdp_w: float,
    f_max_mhz: float,
    v_max_v: float,
    p_board_w: float,
    p_leak_ref_w: float,
    p_hbm_idle_w: float,
    p_hbm_act_w: float,
    u_mem_tdp: float = 0.65,
) -> float:
    """Calibrate C_eff so full compute saturation (u_sm=1.0, u_mem=0.65) hits TDP at f_max."""
    p_non_dyn = p_board_w + p_leak_ref_w + p_hbm_idle_w + u_mem_tdp * p_hbm_act_w
    p_dyn_target = tdp_w - p_non_dyn
    return p_dyn_target / ((v_max_v ** 2) * (f_max_mhz / 1000.0))


# H100 SXM5 (700 W TDP, TSMC 4N, 80 GB HBM3 @ 3.35 TB/s)
# V(345) = 0.65 V, V(1200) ~ 0.775 V, V(1980) = 1.08 V
H100_SXM = GPUSpec(
    name="H100-SXM5-80GB",
    tdp_w=700.0,
    f_min_mhz=345.0,
    f_max_mhz=1980.0,
    f_knee_mhz=1150.0,
    v_min_v=0.65,
    v_lin_span_v=0.19,
    v_sup_span_v=0.24,
    v_sup_exp=2.0,
    peak_bf16_tflops=989.5,
    peak_fp8_tflops=1979.0,
    hbm_bw_tb_s=3.35,
    hbm_capacity_gb=80.0,
    p_board_w=70.0,
    p_leak_ref_w=65.0,
    gamma_leak=2.2,
    p_hbm_idle_w=35.0,
    p_hbm_act_w=90.0,
    alpha_clk=0.24,
    eta_comp=0.72,
    eta_mem=0.80,
    step_overhead_ms=0.45,
    c_eff=_calibrate_c_eff(
        tdp_w=700.0,
        f_max_mhz=1980.0,
        v_max_v=0.65 + 0.19 + 0.24,
        p_board_w=70.0,
        p_leak_ref_w=65.0,
        p_hbm_idle_w=35.0,
        p_hbm_act_w=90.0,
    ),
)

# B200 SXM (1000 W TDP, TSMC 4NP dual-die, 192 GB HBM3e @ 8.0 TB/s)
# V(345) = 0.64 V, V(1200) ~ 0.76 V, V(1965) = 1.06 V
B200_SXM = GPUSpec(
    name="B200-SXM-192GB",
    tdp_w=1000.0,
    f_min_mhz=345.0,
    f_max_mhz=1965.0,
    f_knee_mhz=1140.0,
    v_min_v=0.64,
    v_lin_span_v=0.18,
    v_sup_span_v=0.24,
    v_sup_exp=2.0,
    peak_bf16_tflops=2250.0,
    peak_fp8_tflops=4500.0,
    hbm_bw_tb_s=8.00,
    hbm_capacity_gb=192.0,
    p_board_w=105.0,
    p_leak_ref_w=95.0,
    gamma_leak=2.2,
    p_hbm_idle_w=55.0,
    p_hbm_act_w=155.0,
    alpha_clk=0.24,
    eta_comp=0.72,
    eta_mem=0.80,
    step_overhead_ms=0.35,
    c_eff=_calibrate_c_eff(
        tdp_w=1000.0,
        f_max_mhz=1965.0,
        v_max_v=0.64 + 0.18 + 0.24,
        p_board_w=105.0,
        p_leak_ref_w=95.0,
        p_hbm_idle_w=55.0,
        p_hbm_act_w=155.0,
    ),
)


@dataclass(frozen=True)
class LLMModelSpec:
    """Architectural parameters of a decoder-only Transformer LLM."""

    name: str
    params_b: float         # Total parameters in billions
    n_layers: int
    d_model: int
    n_kv_heads: int
    d_head: int
    weight_bytes: float     # Bytes per weight (1.0 for FP8, 2.0 for BF16)
    kv_bytes: float         # Bytes per KV element (1.0 for FP8, 2.0 for BF16)
    dtype: Literal["fp8", "bf16"] = "fp8"

    @property
    def weight_footprint_gb(self) -> float:
        return self.params_b * self.weight_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        """Total KV cache bytes per token across all layers (K + V)."""
        return 2.0 * self.n_layers * self.n_kv_heads * self.d_head * self.kv_bytes


LLAMA3_70B_FP8 = LLMModelSpec(
    name="Llama-3-70B-FP8",
    params_b=70.6,
    n_layers=80,
    d_model=8192,
    n_kv_heads=8,
    d_head=128,
    weight_bytes=1.0,
    kv_bytes=1.0,
    dtype="fp8",
)

LLAMA3_70B_BF16 = LLMModelSpec(
    name="Llama-3-70B-BF16",
    params_b=70.6,
    n_layers=80,
    d_model=8192,
    n_kv_heads=8,
    d_head=128,
    weight_bytes=2.0,
    kv_bytes=2.0,
    dtype="bf16",
)

LLAMA3_8B_FP8 = LLMModelSpec(
    name="Llama-3-8B-FP8",
    params_b=8.03,
    n_layers=32,
    d_model=4096,
    n_kv_heads=8,
    d_head=128,
    weight_bytes=1.0,
    kv_bytes=1.0,
    dtype="fp8",
)

LLAMA3_1B_FP8 = LLMModelSpec(
    name="Llama-3-1B-FP8",
    params_b=1.24,
    n_layers=16,
    d_model=2048,
    n_kv_heads=8,
    d_head=64,
    weight_bytes=1.0,
    kv_bytes=1.0,
    dtype="fp8",
)


@dataclass(frozen=True)
class StepMetrics:
    """Detailed timing, utilization, power, and energy metrics for one LLM forward step."""

    phase: str
    f_mhz: float
    flops: float
    hbm_bytes: float
    arithmetic_intensity: float
    ridge_freq_mhz: float
    t_comp_ms: float
    t_mem_ms: float
    t_step_ms: float
    u_sm: float
    u_mem: float
    p_total_w: float
    p_sm_dyn_w: float
    p_static_w: float
    p_hbm_w: float
    energy_j: float
    energy_per_token_j: float
    regime: Literal["memory_bound", "compute_bound"]


def evaluate_llm_step(
    gpu: GPUSpec,
    model: LLMModelSpec,
    f_mhz: float,
    batch_size: int,
    tokens_per_seq: int = 1,
    avg_kv_len: int = 1024,
    phase: Literal["decode", "prefill", "verify"] = "decode",
    roofline_smoothness: Optional[float] = None,
    power_cap_w: Optional[float] = None,
) -> StepMetrics:
    """
    Evaluate a single forward step (decode, prefill chunk, or speculative verify).

    Parameters:
        gpu: GPUSpec (H100_SXM or B200_SXM)
        model: LLMModelSpec
        f_mhz: Requested SM frequency (MHz)
        batch_size: Number of concurrent sequences B
        tokens_per_seq: Tokens processed per sequence in this step
            (1 for AR decode, L_chunk for prefill, K+1 for speculative verify)
        avg_kv_len: Average KV context length per sequence
        phase: "decode", "prefill", or "verify"
        roofline_smoothness: If None, exact roofline max(t_comp, t_mem);
            if float s > 0 (e.g. 6.0), smooth Lp-norm overlap (t_comp^s + t_mem^s)^(1/s).
        power_cap_w: Optional static power cap (`nvidia-smi -pl`). If set, SM frequency
            is throttled to satisfy P_total <= power_cap_w via fixed-point iteration.
    """
    n_tokens = max(1, batch_size * tokens_per_seq)

    # FLOPs: linear projections + attention
    flops_gemm = 2.0 * (model.params_b * 1e9) * n_tokens
    if phase == "prefill":
        # Causal self-attention across chunk of length tokens_per_seq attending to avg_kv_len + tokens_per_seq/2
        eff_ctx = avg_kv_len + 0.5 * tokens_per_seq
        flops_attn = 4.0 * model.n_layers * model.d_model * eff_ctx * n_tokens
    else:
        flops_attn = 4.0 * model.n_layers * model.d_model * avg_kv_len * n_tokens
    flops = flops_gemm + flops_attn

    # HBM traffic: weights read once per step + KV cache + intermediate activations
    bytes_weights = (model.params_b * 1e9) * model.weight_bytes
    if phase == "prefill":
        # Prefill writes new KV and reads prefix KV if any
        bytes_kv = batch_size * (avg_kv_len + tokens_per_seq) * model.kv_bytes_per_token
    else:
        bytes_kv = batch_size * avg_kv_len * model.kv_bytes_per_token
    bytes_act = 6.0 * model.n_layers * model.d_model * 2.0 * n_tokens
    hbm_bytes = bytes_weights + bytes_kv + bytes_act

    ai = flops / hbm_bytes
    f_ridge = gpu.ridge_frequency(ai, dtype=model.dtype)

    def _eval_at_freq(freq: float) -> Tuple[float, float, float, float, float, float, float, float, float]:
        eff_tflops = gpu.eta_comp * gpu.peak_tflops(freq, dtype=model.dtype)
        eff_bw_tb_s = gpu.eta_mem * gpu.hbm_bw_tb_s

        t_comp_ms = (flops / (eff_tflops * 1e12)) * 1e3
        t_mem_ms = (hbm_bytes / (eff_bw_tb_s * 1e12)) * 1e3

        if roofline_smoothness is None:
            t_exec_ms = max(t_comp_ms, t_mem_ms)
        else:
            s = roofline_smoothness
            t_exec_ms = ((t_comp_ms ** s) + (t_mem_ms ** s)) ** (1.0 / s)

        t_step_ms = gpu.step_overhead_ms + t_exec_ms
        # Average utilization over the active step window
        u_sm = min(1.0, t_comp_ms / t_step_ms)
        u_mem = min(1.0, t_mem_ms / t_step_ms)
        p_tot, p_dyn, p_stat, p_hbm = gpu.power_breakdown(freq, u_sm, u_mem)
        return t_comp_ms, t_mem_ms, t_step_ms, u_sm, u_mem, p_tot, p_dyn, p_stat, p_hbm

    f_eff = max(gpu.f_min_mhz, min(gpu.f_max_mhz, f_mhz))
    if power_cap_w is not None:
        # Fixed-point solve because u_sm(f) depends weakly on f when memory-bound
        for _ in range(12):
            _, _, _, u_sm_cur, u_mem_cur, p_cur, _, _, _ = _eval_at_freq(f_eff)
            if p_cur <= power_cap_w + 1e-3:
                break
            f_next = gpu.max_freq_under_power_cap(power_cap_w, u_sm_cur, u_mem_cur)
            if abs(f_next - f_eff) < 0.25:
                f_eff = f_next
                break
            f_eff = f_next

    t_comp_ms, t_mem_ms, t_step_ms, u_sm, u_mem, p_tot, p_dyn, p_stat, p_hbm = _eval_at_freq(f_eff)
    energy_j = p_tot * (t_step_ms * 1e-3)
    energy_per_tok_j = energy_j / n_tokens
    regime: Literal["memory_bound", "compute_bound"] = "compute_bound" if t_comp_ms >= t_mem_ms else "memory_bound"

    return StepMetrics(
        phase=phase,
        f_mhz=f_eff,
        flops=flops,
        hbm_bytes=hbm_bytes,
        arithmetic_intensity=ai,
        ridge_freq_mhz=f_ridge,
        t_comp_ms=t_comp_ms,
        t_mem_ms=t_mem_ms,
        t_step_ms=t_step_ms,
        u_sm=u_sm,
        u_mem=u_mem,
        p_total_w=p_tot,
        p_sm_dyn_w=p_dyn,
        p_static_w=p_stat,
        p_hbm_w=p_hbm,
        energy_j=energy_j,
        energy_per_token_j=energy_per_tok_j,
        regime=regime,
    )


def find_energy_optimal_frequency(
    gpu: GPUSpec,
    model: LLMModelSpec,
    batch_size: int,
    tokens_per_seq: int = 1,
    avg_kv_len: int = 1024,
    phase: Literal["decode", "prefill", "verify"] = "decode",
    max_t_step_ms: Optional[float] = None,
    grid_step_mhz: float = 15.0,
) -> StepMetrics:
    """
    Find the exact SM frequency minimizing Joules/step (and Joules/token)
    subject to an optional latency ceiling max_t_step_ms.
    """
    best: Optional[StepMetrics] = None
    n_steps = int(math.ceil((gpu.f_max_mhz - gpu.f_min_mhz) / grid_step_mhz)) + 1
    candidates = [min(gpu.f_max_mhz, gpu.f_min_mhz + i * grid_step_mhz) for i in range(n_steps)]
    # Always include exact ridge frequency in the search set
    probe = evaluate_llm_step(gpu, model, gpu.f_max_mhz, batch_size, tokens_per_seq, avg_kv_len, phase)
    candidates.append(probe.ridge_freq_mhz)

    for f in candidates:
        m = evaluate_llm_step(gpu, model, f, batch_size, tokens_per_seq, avg_kv_len, phase)
        if max_t_step_ms is not None and m.t_step_ms > max_t_step_ms + 1e-9:
            continue
        if best is None or m.energy_j < best.energy_j:
            best = m

    if best is None:
        # SLO cannot be met even at f_max; return f_max (fastest possible)
        return probe
    return best
