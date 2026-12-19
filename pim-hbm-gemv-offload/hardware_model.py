"""Hardware roofline, bank-striping traffic, and thermal power model for HBM-PIM vs GPU.

Models:
  - Pure GPU HBM3/HBM3e Tensor Core decode & prefill (H100-SXM5, B200-SXM)
  - Bank-striped HBM-PIM / AiM offload (row-partitioned output-stationary, 0 cross-bank reduction)
  - Naive un-striped HBM-PIM layout (K-split cross-bank partial-sum reduction wall)
  - Novel `HybPIM-BatchRouter` (exact batch crossover B*_PIM + thermal power-budget gating)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class AcceleratorPIMSpec:
    """Paired GPU + HBM-PIM hardware specification."""

    name: str
    bw_ext_tb_s: float          # External HBM pin bandwidth (TB/s)
    pim_bw_multiplier: float    # Internal bank BW / external HBM BW (4x-8x)
    gpu_tflops_fp16: float      # Effective GPU FP16 Tensor Core peak (TFLOPS)
    pim_tflops_fp16: float      # Aggregate bank-level PIM MAC throughput (TFLOPS)
    num_stacks: int             # HBM stacks per GPU
    banks_per_stack: int        # DRAM banks per stack
    reduction_groups: int       # Effective K-split reduction groups for un-striped layout
    thermal_cap_w: float        # Total HBM stack thermal envelope (W)
    dram_base_power_w: float    # Baseline HBM refresh/IO power without PIM MACs (W)
    pim_energy_pj_per_mac: float  # PIM bank MAC energy (pJ/MAC)
    gpu_launch_us: float = 2.0
    pim_cmd_overhead_us: float = 1.2

    @property
    def bw_int_tb_s(self) -> float:
        return self.bw_ext_tb_s * self.pim_bw_multiplier

    def analytical_batch_crossover(self, weight_bytes_per_elem: float) -> float:
        """Exact idealized batch-size crossover B*_PIM = (b_w * P_PIM) / (2 * BW_ext).

        Below B*_PIM, PIM beats memory-bound GPU decode; above B*_PIM, PIM becomes
        compute-bound and slower than GPU Tensor Cores.
        """
        return (weight_bytes_per_elem * self.pim_tflops_fp16) / (2.0 * self.bw_ext_tb_s)


H100_PIM = AcceleratorPIMSpec(
    name="H100-SXM5 + HBM3-PIM (6x BW)",
    bw_ext_tb_s=3.35,
    pim_bw_multiplier=6.0,      # 20.1 TB/s internal bank BW
    gpu_tflops_fp16=989.0,
    pim_tflops_fp16=53.6,       # B*_PIM = 16.0 (FP16), 4.0 (INT4)
    num_stacks=5,
    banks_per_stack=256,
    reduction_groups=16,        # 16 banks/channel partial-sum reduction if un-striped
    thermal_cap_w=100.0,        # 20 W/stack x 5 stacks
    dram_base_power_w=42.0,
    pim_energy_pj_per_mac=1.45,
)

B200_PIM = AcceleratorPIMSpec(
    name="B200-SXM + HBM3e-PIM (6x BW)",
    bw_ext_tb_s=8.00,
    pim_bw_multiplier=6.0,      # 48.0 TB/s internal bank BW
    gpu_tflops_fp16=2250.0,
    pim_tflops_fp16=96.0,       # B*_PIM = 12.0 (FP16), 3.0 (INT4)
    num_stacks=8,
    banks_per_stack=256,
    reduction_groups=16,
    thermal_cap_w=160.0,        # 20 W/stack x 8 stacks
    dram_base_power_w=68.0,
    pim_energy_pj_per_mac=1.25,
)


@dataclass(frozen=True)
class GEMVWorkload:
    """Linear projection Y = X @ W^T workload (Llama-3-70B FFN/QKV scale)."""

    m_out: int = 8192
    k_in: int = 8192
    weight_bytes: float = 2.0   # 2.0 = FP16, 0.5 = INT4 (W4A16)
    act_bytes: float = 2.0      # FP16 activations

    @property
    def weight_total_bytes(self) -> float:
        return float(self.m_out * self.k_in) * self.weight_bytes

    def total_flops(self, batch_tokens: int) -> float:
        return 2.0 * float(batch_tokens * self.m_out * self.k_in)


def gpu_latency_us(spec: AcceleratorPIMSpec, wl: GEMVWorkload, batch_tokens: int) -> float:
    """Pure GPU HBM3/HBM3e Tensor Core latency in microseconds."""
    total_bytes = wl.weight_total_bytes + wl.act_bytes * float(batch_tokens) * float(wl.k_in + wl.m_out)
    t_mem_us = total_bytes / (spec.bw_ext_tb_s * 1e6)  # bytes / (TB/s * 1e6 bytes/us)
    t_comp_us = wl.total_flops(batch_tokens) / (spec.gpu_tflops_fp16 * 1e6)
    return max(t_mem_us, t_comp_us) + spec.gpu_launch_us


def pim_power_watts(
    spec: AcceleratorPIMSpec,
    wl: GEMVWorkload,
    batch_tokens: int,
    t_compute_us: float,
) -> float:
    """Sustained HBM stack power (baseline DRAM + active PIM MAC dynamic power)."""
    # 1 MAC = 2 FLOPs; energy_J = (FLOPs / 2) * (pJ/MAC * 1e-12)
    macs = 0.5 * wl.total_flops(batch_tokens)
    energy_j = macs * spec.pim_energy_pj_per_mac * 1e-12
    dynamic_w = energy_j / max(1e-9, t_compute_us * 1e-6)
    return spec.dram_base_power_w + dynamic_w


def pim_striped_latency_us(
    spec: AcceleratorPIMSpec,
    wl: GEMVWorkload,
    batch_tokens: int,
    enforce_thermal_throttle: bool = True,
) -> Dict[str, float]:
    """Bank-striped (row-partitioned, 0 cross-bank reduction) HBM-PIM latency & power."""
    # Internal bank read of weights + external host broadcast of X + readback of Y
    t_int_mem_us = wl.weight_total_bytes / (spec.bw_int_tb_s * 1e6)
    t_pim_comp_us = wl.total_flops(batch_tokens) / (spec.pim_tflops_fp16 * 1e6)
    t_core_us = max(t_int_mem_us, t_pim_comp_us)

    # Host-to-PIM activation broadcast (X) + output readback (Y) over external HBM pins
    comm_bytes = wl.act_bytes * float(batch_tokens) * float(wl.k_in + wl.m_out)
    t_comm_us = comm_bytes / (spec.bw_ext_tb_s * 1e6)

    power_w = pim_power_watts(spec, wl, batch_tokens, t_core_us)
    thermal_violated = power_w > spec.thermal_cap_w
    throttle_factor = 1.0
    if enforce_thermal_throttle and thermal_violated:
        # Must throttle PIM clock to stay inside thermal envelope
        headroom = max(1.0, spec.thermal_cap_w - spec.dram_base_power_w)
        dyn_w = max(1e-9, power_w - spec.dram_base_power_w)
        throttle_factor = dyn_w / headroom
        t_core_us *= throttle_factor
        power_w = spec.thermal_cap_w

    total_us = t_core_us + t_comm_us + spec.pim_cmd_overhead_us
    return {
        "latency_us": total_us,
        "t_core_us": t_core_us,
        "t_comm_us": t_comm_us,
        "power_w": power_w,
        "thermal_violated": 1.0 if thermal_violated else 0.0,
        "throttle_factor": throttle_factor,
    }


def pim_unstriped_latency_us(
    spec: AcceleratorPIMSpec,
    wl: GEMVWorkload,
    batch_tokens: int,
) -> Dict[str, float]:
    """Naive un-striped (K-split) HBM-PIM layout incurring cross-bank partial-sum reduction."""
    t_int_mem_us = wl.weight_total_bytes / (spec.bw_int_tb_s * 1e6)
    t_pim_comp_us = wl.total_flops(batch_tokens) / (spec.pim_tflops_fp16 * 1e6)
    t_core_us = max(t_int_mem_us, t_pim_comp_us)

    # Cross-bank partial sums: every reduction group emits full (B x M) FP32/FP16 partial sum
    # over external HBM pins for host-side reduction (R * B * M * 4 bytes FP32 accumulators)
    broadcast_bytes = wl.act_bytes * float(batch_tokens * wl.k_in)
    partial_sum_bytes = 4.0 * float(spec.reduction_groups * batch_tokens * wl.m_out)
    # Plus bank-conflict serialization penalty (1.85x internal bank stall from unaligned rows)
    t_core_us *= 1.85
    t_comm_us = (broadcast_bytes + partial_sum_bytes) / (spec.bw_ext_tb_s * 1e6)
    total_us = t_core_us + t_comm_us + spec.pim_cmd_overhead_us
    return {
        "latency_us": total_us,
        "t_core_us": t_core_us,
        "t_comm_us": t_comm_us,
        "partial_sum_bytes": partial_sum_bytes,
    }


def hybpim_batch_router(
    spec: AcceleratorPIMSpec,
    wl: GEMVWorkload,
    batch_tokens: int,
    thermal_headroom_ratio: float = 1.0,
) -> Dict[str, float]:
    """Novel `HybPIM-BatchRouter`: routes memory-bound decode B <= B*_PIM within thermal
    envelope to bank-striped PIM, and zero-copy falls back to GPU Tensor Cores otherwise.
    """
    t_gpu = gpu_latency_us(spec, wl, batch_tokens)
    pim = pim_striped_latency_us(spec, wl, batch_tokens, enforce_thermal_throttle=True)
    effective_cap = spec.dram_base_power_w + thermal_headroom_ratio * (
        spec.thermal_cap_w - spec.dram_base_power_w
    )
    unthrottled = pim_striped_latency_us(spec, wl, batch_tokens, enforce_thermal_throttle=False)
    thermally_safe = unthrottled["power_w"] <= effective_cap
    b_star = spec.analytical_batch_crossover(wl.weight_bytes)

    use_pim = thermally_safe and (pim["latency_us"] < t_gpu) and (batch_tokens <= int(b_star + 2))
    chosen_us = pim["latency_us"] if use_pim else t_gpu
    return {
        "route": 1.0 if use_pim else 0.0,  # 1.0 = PIM, 0.0 = GPU
        "latency_us": chosen_us,
        "t_gpu_us": t_gpu,
        "t_pim_us": pim["latency_us"],
        "speedup_vs_gpu": t_gpu / chosen_us,
        "pim_power_w": unthrottled["power_w"],
        "thermally_safe": 1.0 if thermally_safe else 0.0,
        "b_star_analytical": b_star,
    }
