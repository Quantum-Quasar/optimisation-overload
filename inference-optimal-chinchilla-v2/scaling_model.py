"""
Core Scaling Law, Quantization-Overtraining, MoE Sparsity, and Lifetime Economics Model
for `inference-optimal-chinchilla-v2`.

Models:
1. Chinchilla parametric loss (Hoffmann et al. 2022) extended with:
   - MoE effective parameter capacity: N_eff = N_tot * rho^eta_moe = N_act * rho^(eta_moe - 1)
   - Quantization-overtraining degradation penalty (Kumar et al. 2024 + rate-distortion):
       Delta_L_quant(N_eff, D, b) = c_q(mode) * (D / N_eff)^gamma / 2^(2*b)
2. Joint Pre-Training + Lifetime Inference Cost in three consistent units:
   - FLOPs (effective compute-equivalent FLOPs)
   - Dollars (USD on H100/B200-class datacenter cluster)
   - Energy (kWh)
   Incorporating:
   - Active weight FLOPs and quantized HBM weight-bandwidth decode speedup
   - MoE coupon-collector weight-read amplification at finite decode batch size B_dec
   - KV-cache memory bandwidth and capacity cost scaling as N_act^psi (psi = 2/3)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Tuple

QuantMode = Literal["PTQ", "QAT"]
CostUnit = Literal["usd", "flops", "kwh"]


@dataclass(frozen=True)
class ScalingParams:
    """Parametric scaling law constants (Hoffmann et al. 2022 + Kumar et al. 2024 + MoE)."""

    # Chinchilla irreducible loss & power-law parameters (Hoffmann et al. 2022, Approach 3)
    E: float = 1.69
    A: float = 406.4
    alpha: float = 0.34
    B: float = 410.7
    beta: float = 0.28

    # Quantization-overtraining penalty: c_q * (D / N_eff)^gamma / 2^(2*b)
    c_q_ptq: float = 0.35
    c_q_qat: float = 0.08
    gamma: float = 0.65
    qat_train_flop_overhead: float = 1.05  # 5% extra training FLOPs for QAT

    # MoE effective capacity exponent: N_eff = N_tot * rho^eta_moe
    # With rho = N_act / N_tot in (0, 1], N_eff = N_act * rho^(eta_moe - 1) >= N_act.
    eta_moe: float = 0.32

    def c_q(self, mode: QuantMode) -> float:
        if mode == "PTQ":
            return self.c_q_ptq
        if mode == "QAT":
            return self.c_q_qat
        raise ValueError(f"Unknown quant mode: {mode}")

    def n_eff(self, n_act: float, rho: float = 1.0) -> float:
        """Effective parameter count N_eff from active parameters N_act and MoE active ratio rho."""
        if n_act <= 0.0:
            raise ValueError("n_act must be positive")
        if not (0.0 < rho <= 1.0):
            raise ValueError("rho must be in (0, 1]")
        return n_act * (rho ** (self.eta_moe - 1.0))

    def n_act_from_n_eff(self, n_eff: float, rho: float = 1.0) -> float:
        """Active parameter count N_act corresponding to N_eff and MoE active ratio rho."""
        if n_eff <= 0.0:
            raise ValueError("n_eff must be positive")
        if not (0.0 < rho <= 1.0):
            raise ValueError("rho must be in (0, 1]")
        return n_eff * (rho ** (1.0 - self.eta_moe))

    def n_tot_from_n_act(self, n_act: float, rho: float = 1.0) -> float:
        """Total parameter count N_tot = N_act / rho."""
        return n_act / rho

    def quant_penalty(
        self, n_eff: float, d_tokens: float, bitwidth: float, mode: QuantMode = "PTQ"
    ) -> float:
        """Quantization-overtraining loss penalty c_q * (D / N_eff)^gamma / 2^(2*b)."""
        if bitwidth >= 16.0:
            return 0.0
        ratio = d_tokens / n_eff
        return self.c_q(mode) * (ratio ** self.gamma) / (2.0 ** (2.0 * bitwidth))

    def loss(
        self,
        n_act: float,
        d_tokens: float,
        bitwidth: float = 16.0,
        rho: float = 1.0,
        mode: QuantMode = "PTQ",
    ) -> float:
        """Total cross-entropy loss L(N_act, D, b, rho, mode)."""
        ne = self.n_eff(n_act, rho)
        return (
            self.E
            + self.A * (ne ** (-self.alpha))
            + self.B * (d_tokens ** (-self.beta))
            + self.quant_penalty(ne, d_tokens, bitwidth, mode)
        )

    def loss_from_n_eff(
        self,
        n_eff: float,
        d_tokens: float,
        bitwidth: float = 16.0,
        mode: QuantMode = "PTQ",
    ) -> float:
        """Total cross-entropy loss directly in terms of (N_eff, D, b, mode)."""
        return (
            self.E
            + self.A * (n_eff ** (-self.alpha))
            + self.B * (d_tokens ** (-self.beta))
            + self.quant_penalty(n_eff, d_tokens, bitwidth, mode)
        )


# Effective memory-bandwidth decode cost multiplier relative to BF16 (1.0).
# Lower is faster/cheaper. Reflects HBM byte reduction minus dequantization/activation overhead.
BITWIDTH_DECODE_COST_FACTOR: Dict[int, float] = {
    16: 1.000,
    8: 0.540,   # ~1.85x decode speedup over BF16
    6: 0.410,   # ~2.44x decode speedup over BF16
    4: 0.3125,  # ~3.20x decode speedup over BF16 (FP4/INT4)
    3: 0.270,   # ~3.70x decode speedup (diminishing returns from LUT/dequant)
    2: 0.250,   # ~4.00x decode speedup (dequant + activation floor)
}


@dataclass(frozen=True)
class HardwareEconomics:
    """Datacenter GPU roofline & serving economics (H100-SXM5 80GB class)."""

    # GPU specs & pricing
    gpu_usd_per_hour: float = 2.50
    gpu_power_watts: float = 700.0
    gpu_hbm_bytes: float = 80e9

    # Effective sustained throughput (BF16/FP8 training, BF16-baseline decode)
    train_eff_flops_per_sec: float = 3.956e14  # 40% MFU on 989 TFLOPS
    decode_eff_flops_per_sec_bf16: float = 6.0e13  # Memory-bandwidth-limited decode (~6% MFU equiv)
    hbm_eff_bytes_per_sec: float = 2.4e12  # ~72% of 3.35 TB/s HBM3

    # Serving workload parameters
    decode_batch_size: int = 32
    context_length: int = 4096
    gqa_ratio: float = 0.25  # n_kv_heads / n_q_heads (e.g., GQA-4)
    kv_bitwidth: int = 8     # FP8/INT8 KV cache
    kv_scaling_exp: float = 2.0 / 3.0  # L * d_model ~ c_ld * N_act^(2/3)
    kv_ld_coeff: float = 0.032  # Calibrated: 8B -> L*d ~ 1.28e5; 70B -> L*d ~ 5.4e5

    # MoE all-to-all / routing overhead factor during training and serving
    moe_train_overhead: float = 1.08
    moe_serve_overhead: float = 1.10

    def train_usd_per_flop(self) -> float:
        flops_per_hour = self.train_eff_flops_per_sec * 3600.0
        return self.gpu_usd_per_hour / flops_per_hour

    def train_kwh_per_flop(self) -> float:
        flops_per_hour = self.train_eff_flops_per_sec * 3600.0
        return (self.gpu_power_watts / 1000.0) / flops_per_hour

    def decode_usd_per_byte(self) -> float:
        bytes_per_hour = self.hbm_eff_bytes_per_sec * 3600.0
        return self.gpu_usd_per_hour / bytes_per_hour

    def decode_kwh_per_byte(self) -> float:
        bytes_per_hour = self.hbm_eff_bytes_per_sec * 3600.0
        return (self.gpu_power_watts / 1000.0) / bytes_per_hour

    def moe_batch_weight_multiplier(self, rho: float) -> float:
        """
        Coupon-collector amplification of active weight reads across a decode batch of size B_dec.
        For dense (rho=1), returns 1.0.
        For MoE (rho<1), expected fraction of total experts activated in a batch of B_dec tokens is
        1 - (1 - rho)^B_dec, so bytes read per token relative to N_act is:
            [ (1 / rho) * (1 - (1 - rho)^B_dec) ] / B_dec * B_dec_ref_norm
        More precisely:
            bytes_per_token = (N_tot * (b/8) * (1 - (1 - rho)^B_dec)) / B_dec
                            = N_act * (b/8) * [ (1 - (1 - rho)^B_dec) / (rho * B_dec) ]
        Wait: for dense (rho=1), bytes_per_token = N_act * (b/8) / B_dec.
        So the ratio of MoE weight bytes read per token to dense N_act bytes read per token is:
            M_cc(rho, B_dec) = (1 - (1 - rho)^B_dec) / rho  (ranges from 1 at B_dec=1 up to 1/rho at large B_dec).
        Wait: at large B_dec, compute (2 * N_act) dominates HBM weight bandwidth!
        So we model decode time per token as max(compute_time, weight_bw_time) smoothed as
        a sum (roofline upper bound):
            t_weight_per_tok = (2 * N_act / peak_decode_compute) + (N_act * eff_bytes_per_param / (B_dec * hbm_bw))
        """
        if rho >= 1.0:
            return 1.0
        # Expected unique experts hit in batch of size B_dec divided by rho
        expected_active_frac = 1.0 - (1.0 - rho) ** self.decode_batch_size
        return expected_active_frac / rho

    def cost_coefficients(
        self,
        bitwidth: int,
        rho: float = 1.0,
        mode: QuantMode = "PTQ",
        scaling: ScalingParams = ScalingParams(),
        unit: CostUnit = "usd",
        include_kv_cache: bool = True,
    ) -> Tuple[float, float, float]:
        """
        Returns (c_tr, c_inf_w, c_inf_kv) such that:
            C_life(N_act, D; I_inf) = c_tr * N_act * D
                                    + c_inf_w * N_act * I_inf
                                    + c_inf_kv * (N_act ** psi) * I_inf
        in the requested unit ('usd', 'flops', or 'kwh').
        """
        if bitwidth not in BITWIDTH_DECODE_COST_FACTOR:
            raise ValueError(f"Unsupported bitwidth: {bitwidth}")

        qat_mult = scaling.qat_train_flop_overhead if (mode == "QAT" and bitwidth < 16) else 1.0
        moe_tr_mult = self.moe_train_overhead if rho < 1.0 else 1.0
        moe_sv_mult = self.moe_serve_overhead if rho < 1.0 else 1.0

        # 1. Pre-training coefficient per (N_act * D)
        train_flops_per_param_tok = 6.0 * qat_mult * moe_tr_mult

        # 2. Inference weight compute + quantized HBM bandwidth per (N_act * I_inf)
        # Roofline: compute floor (2 * N_act / train_eff_flops) + HBM weight read time
        bw_factor = BITWIDTH_DECODE_COST_FACTOR[bitwidth]
        # Effective BF16 weight bytes per active param read per token = 2.0 / B_dec * M_cc(rho, B_dec)
        # Scaled by bw_factor for quantized bitwidth
        m_cc = self.moe_batch_weight_multiplier(rho)
        eff_weight_bytes_per_param_tok = (2.0 * bw_factor * m_cc) / self.decode_batch_size
        # Convert compute floor to equivalent bytes using GPU ridge point (hbm_bw / compute_flops)
        ridge_bytes_per_flop = self.hbm_eff_bytes_per_sec / self.train_eff_flops_per_sec
        compute_equiv_bytes_per_param_tok = 2.0 * ridge_bytes_per_flop
        total_weight_equiv_bytes_per_param_tok = (
            (eff_weight_bytes_per_param_tok + compute_equiv_bytes_per_param_tok) * moe_sv_mult
        )

        # 3. KV-cache HBM bandwidth per (N_act^psi * I_inf)
        # KV bytes read per generated token = 2 (K & V) * L * d_model * gqa_ratio * S_ctx * (b_kv / 8)
        # where L * d_model = kv_ld_coeff * N_act^psi
        if include_kv_cache:
            kv_bytes_per_npsi_tok = (
                2.0
                * self.kv_ld_coeff
                * self.gqa_ratio
                * self.context_length
                * (self.kv_bitwidth / 8.0)
            )
        else:
            kv_bytes_per_npsi_tok = 0.0

        if unit == "usd":
            c_tr = train_flops_per_param_tok * self.train_usd_per_flop()
            c_inf_w = total_weight_equiv_bytes_per_param_tok * self.decode_usd_per_byte()
            c_inf_kv = kv_bytes_per_npsi_tok * self.decode_usd_per_byte()
        elif unit == "kwh":
            c_tr = train_flops_per_param_tok * self.train_kwh_per_flop()
            c_inf_w = total_weight_equiv_bytes_per_param_tok * self.decode_kwh_per_byte()
            c_inf_kv = kv_bytes_per_npsi_tok * self.decode_kwh_per_byte()
        elif unit == "flops":
            # Compute-equivalent FLOPs (converting HBM bytes via GPU ridge point)
            flops_per_byte = self.train_eff_flops_per_sec / self.hbm_eff_bytes_per_sec
            c_tr = train_flops_per_param_tok
            c_inf_w = total_weight_equiv_bytes_per_param_tok * flops_per_byte
            c_inf_kv = kv_bytes_per_npsi_tok * flops_per_byte
        else:
            raise ValueError(f"Unknown cost unit: {unit}")

        return c_tr, c_inf_w, c_inf_kv

    def lifetime_cost_breakdown(
        self,
        n_act: float,
        d_tokens: float,
        i_inf: float,
        bitwidth: int,
        rho: float = 1.0,
        mode: QuantMode = "PTQ",
        scaling: ScalingParams = ScalingParams(),
        unit: CostUnit = "usd",
        include_kv_cache: bool = True,
    ) -> Dict[str, float]:
        """Detailed breakdown of pre-training, inference weight, and KV-cache lifetime costs."""
        c_tr, c_inf_w, c_inf_kv = self.cost_coefficients(
            bitwidth=bitwidth,
            rho=rho,
            mode=mode,
            scaling=scaling,
            unit=unit,
            include_kv_cache=include_kv_cache,
        )
        c_train = c_tr * n_act * d_tokens
        c_weight = c_inf_w * n_act * i_inf
        c_kv = c_inf_kv * (n_act ** self.kv_scaling_exp) * i_inf
        total = c_train + c_weight + c_kv

        n_tot = scaling.n_tot_from_n_act(n_act, rho)
        weight_bytes = n_tot * (bitwidth / 8.0)
        kv_bytes_per_batch = (
            2.0
            * self.kv_ld_coeff
            * (n_act ** self.kv_scaling_exp)
            * self.gqa_ratio
            * self.context_length
            * (self.kv_bitwidth / 8.0)
            * self.decode_batch_size
        )
        return {
            "train_cost": c_train,
            "inf_weight_cost": c_weight,
            "inf_kv_cost": c_kv,
            "inf_total_cost": c_weight + c_kv,
            "total_cost": total,
            "weight_bytes": weight_bytes,
            "kv_batch_bytes": kv_bytes_per_batch,
            "total_hbm_bytes": weight_bytes + kv_bytes_per_batch,
            "min_gpus_hbm": math.ceil((weight_bytes + kv_bytes_per_batch) / (0.85 * self.gpu_hbm_bytes)),
        }
