"""Physics-grounded decode dataflow, SRAM capacity wall, and TCO/throughput simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from hardware import HardwareSpec
from models import ModelSpec


PRECISION_BYTES = {
    "fp16": 2.0,
    "fp8": 1.0,
    "fp4": 0.5,
}


@dataclass(frozen=True)
class CapacityWallResult:
    """Exact SRAM / memory capacity wall analysis for a fixed chip count."""

    hw_name: str
    model_name: str
    fixed_chips: int
    seq_len: int
    total_usable_gb: float
    weight_gb: float
    kv_headroom_gb: float
    kv_mb_per_user: float
    b_max: int  # max batch size before KV spills out of on-chip memory
    l_max_at_b1: int  # max context length at B=1
    weights_fit: bool


@dataclass(frozen=True)
class DecodeMetrics:
    """Complete per-step latency, throughput, power, and TCO metrics for one operating point."""

    hw_name: str
    arch_class: str
    model_name: str
    precision: str
    batch_size: int
    seq_len: int

    # Capacity & cluster sizing
    n_chips: int
    weights_gb: float
    kv_cache_gb: float
    total_mem_gb: float
    cluster_usable_mem_gb: float
    fits_in_primary_mem: bool
    kv_spill_gb: float
    memory_utilization: float
    kv_fraction_of_mem: float

    # Latency breakdown (ms per decode step = TPOT)
    t_compute_ms: float
    t_memory_ms: float
    t_stream_ms: float
    t_comm_ms: float
    t_kv_spill_ms: float
    t_step_ms: float  # TPOT in ms
    bottleneck: str

    # Throughput & efficiency
    tok_s_per_user: float
    cluster_tok_s: float
    cluster_power_kw: float
    tok_s_per_kw: float
    tok_s_per_40kw_rack: float

    # Cost & TCO
    cluster_capex_usd: float
    cluster_hourly_tco_usd: float
    cost_per_1m_tokens_usd: float
    tok_s_per_1k_usd_capex: float

    # Roofline diagnostic
    arithmetic_intensity: float
    hw_ridge_point_eff: float


def _align_gpu_chips(raw_chips: int) -> int:
    """Align GPU count to standard TP/HGX node increments (1, 2, 4, 8, 16, 24, ...)."""
    if raw_chips <= 1:
        return 1
    if raw_chips <= 2:
        return 2
    if raw_chips <= 4:
        return 4
    if raw_chips <= 8:
        return 8
    return int(math.ceil(raw_chips / 8.0) * 8)


def min_chips_required(
    hw: HardwareSpec,
    model: ModelSpec,
    batch_size: int,
    seq_len: int,
    precision: str = "fp8",
    kv_precision: str = "fp8",
) -> int:
    """Minimum number of chips/wafers needed to hold model weights + KV cache in primary memory."""
    w_bytes = model.weight_bytes(PRECISION_BYTES[precision.lower()])
    kv_bytes = model.kv_cache_bytes(batch_size, seq_len, PRECISION_BYTES[kv_precision.lower()])

    if hw.arch_class == "wafer_memoryx_stream":
        # Weights stay in off-wafer MemoryX; on-wafer SRAM holds KV cache + 2 double-buffered layers.
        active_layer_bytes = 2.0 * (w_bytes / model.n_layers)
        needed = active_layer_bytes + kv_bytes
        return max(1, int(math.ceil(needed / hw.usable_mem_bytes)))

    needed = w_bytes + kv_bytes
    raw = max(1, int(math.ceil(needed / hw.usable_mem_bytes)))
    if hw.arch_class == "hbm_gpu":
        return _align_gpu_chips(raw)
    return raw


def sram_capacity_wall(
    hw: HardwareSpec,
    model: ModelSpec,
    fixed_chips: int,
    seq_len: int,
    precision: str = "fp8",
    kv_precision: str = "fp8",
) -> CapacityWallResult:
    """Exact closed-form B_max(L) and L_max(B=1) before KV spills out of primary memory."""
    w_bytes = model.weight_bytes(PRECISION_BYTES[precision.lower()])
    kv_per_tok = model.kv_bytes_per_token(PRECISION_BYTES[kv_precision.lower()])
    total_usable_bytes = fixed_chips * hw.usable_mem_bytes

    if hw.arch_class == "wafer_memoryx_stream":
        resident_w_bytes = 2.0 * (w_bytes / model.n_layers)
    else:
        resident_w_bytes = w_bytes

    headroom = total_usable_bytes - resident_w_bytes
    weights_fit = headroom >= 0.0
    kv_per_user = seq_len * kv_per_tok

    if not weights_fit or kv_per_user <= 0.0:
        b_max = 0
        l_max_b1 = 0
    else:
        b_max = int(math.floor(headroom / kv_per_user))
        l_max_b1 = int(math.floor(headroom / kv_per_tok))

    return CapacityWallResult(
        hw_name=hw.name,
        model_name=model.name,
        fixed_chips=fixed_chips,
        seq_len=seq_len,
        total_usable_gb=total_usable_bytes / 1e9,
        weight_gb=resident_w_bytes / 1e9,
        kv_headroom_gb=max(0.0, headroom) / 1e9,
        kv_mb_per_user=kv_per_user / 1e6,
        b_max=b_max,
        l_max_at_b1=l_max_b1,
        weights_fit=weights_fit,
    )


def _compute_comm_time_s(
    hw: HardwareSpec,
    model: ModelSpec,
    batch_size: int,
    n_chips: int,
    act_dtype_bytes: float = 2.0,
) -> float:
    """Physics-grounded collective / pipeline / NoC communication latency per decode step (seconds)."""
    act_tensor_bytes = batch_size * model.d_model * act_dtype_bytes

    if hw.arch_class == "hbm_gpu":
        if n_chips <= 1:
            return 0.0
        tp = min(n_chips, hw.fast_domain_chips)
        pp = int(math.ceil(n_chips / tp))
        # 2 All-Reduce collectives per layer (post-Attn + post-MLP) across TP domain
        ar_bytes = 2.0 * ((tp - 1) / tp) * act_tensor_bytes
        ar_time_per_op = (
            ar_bytes / (hw.c2c_bw_gb_s * 1e9)
            + (hw.c2c_latency_us * 1e-6) * math.log2(max(2, tp))
        )
        t_tp = 2 * model.n_layers * ar_time_per_op
        # Pipeline handoffs across nodes if PP > 1
        t_pp = 0.0
        if pp > 1:
            p2p_time = act_tensor_bytes / (hw.scaleout_bw_gb_s * 1e9) + hw.scaleout_latency_us * 1e-6
            t_pp = (pp - 1) * p2p_time
        return t_tp + t_pp

    if hw.arch_class == "sram_lpu":
        if n_chips <= 1:
            return 0.0
        # Deterministic RealScale C2C fabric:
        # Local 8-chip node tensor-parallel reduction + cross-node pipeline/ring hops.
        tp_local = min(n_chips, 8)
        n_nodes = max(1, int(math.ceil(n_chips / tp_local)))
        # 2 reductions per layer across tp_local (deterministic ring/tree, low jitter)
        ar_bytes = 2.0 * ((tp_local - 1) / tp_local) * act_tensor_bytes
        local_ar = (
            ar_bytes / (hw.c2c_bw_gb_s * 1e9)
            + (hw.c2c_latency_us * 1e-6) * (tp_local - 1)
        )
        t_local = 2 * model.n_layers * local_ar
        # Inter-node deterministic pipeline/ring sync across n_nodes
        # Each layer crosses node boundaries when layers are sharded across nodes.
        ring_hops = max(0, n_nodes - 1)
        if n_chips <= hw.fast_domain_chips:
            t_ring = ring_hops * (
                act_tensor_bytes / (hw.c2c_bw_gb_s * 1e9) + hw.c2c_latency_us * 1e-6
            )
            # Per-layer synchronization barrier across sharded tensor slices
            t_sync = model.n_layers * (hw.c2c_latency_us * 1e-6) * math.ceil(math.log2(max(2, n_nodes)))
        else:
            # Exceeds single 576-chip deterministic pod: cross-pod scale-out links incur extra hops
            n_pods = int(math.ceil(n_chips / hw.fast_domain_chips))
            t_ring = ring_hops * (
                act_tensor_bytes / (hw.scaleout_bw_gb_s * 1e9) + hw.scaleout_latency_us * 1e-6
            )
            t_sync = model.n_layers * (
                (hw.c2c_latency_us * 1e-6) * math.ceil(math.log2(max(2, n_nodes)))
                + (n_pods - 1) * (hw.scaleout_latency_us * 1e-6)
            )
        return t_local + t_ring + t_sync

    if hw.arch_class in ("wafer_sram_pinned", "wafer_memoryx_stream"):
        # On-wafer 2D mesh NoC reduction latency across 900K cores (~4.5 us per layer)
        t_on_wafer_noc = model.n_layers * 4.5e-6
        if n_chips <= 1:
            return t_on_wafer_noc
        # Inter-wafer SwarmX activation handoffs (pipeline across n_chips wafers)
        if n_chips <= hw.fast_domain_chips:
            bw = hw.c2c_bw_gb_s * 1e9
            lat = hw.c2c_latency_us * 1e-6
        else:
            bw = hw.scaleout_bw_gb_s * 1e9
            lat = hw.scaleout_latency_us * 1e-6
        # Pipeline handoffs between wafers + light inter-wafer reduction if sharded per layer
        t_inter = (n_chips - 1) * (act_tensor_bytes / bw + lat) + (
            0.25 * model.n_layers * (act_tensor_bytes / bw + lat)
        )
        return t_on_wafer_noc + t_inter

    raise ValueError(f"Unknown arch_class: {hw.arch_class}")


def simulate_decode_step(
    hw: HardwareSpec,
    model: ModelSpec,
    batch_size: int,
    seq_len: int,
    precision: str = "fp8",
    kv_precision: str = "fp8",
    n_chips: Optional[int] = None,
    stream_bw_override_tb_s: Optional[float] = None,
    kv_spill_bw_gb_s: float = 64.0,  # PCIe Gen5 / host DRAM spill bandwidth when fixed cluster overflows
) -> DecodeMetrics:
    """Simulate a single autoregressive decode step on `hw` serving `model` at (B, L)."""
    p_w = PRECISION_BYTES[precision.lower()]
    p_kv = PRECISION_BYTES[kv_precision.lower()]

    w_bytes = model.weight_bytes(p_w)
    kv_bytes = model.kv_cache_bytes(batch_size, seq_len, p_kv)
    act_bytes = model.decode_activation_bytes(batch_size, act_dtype_bytes=2.0)

    if n_chips is None:
        n_chips = min_chips_required(hw, model, batch_size, seq_len, precision, kv_precision)

    cluster_usable_bytes = n_chips * hw.usable_mem_bytes

    if hw.arch_class == "wafer_memoryx_stream":
        resident_bytes = 2.0 * (w_bytes / model.n_layers) + kv_bytes
    else:
        resident_bytes = w_bytes + kv_bytes

    fits_in_primary = resident_bytes <= cluster_usable_bytes
    kv_spill_bytes = max(0.0, resident_bytes - cluster_usable_bytes)

    # 1. Compute time (roofline)
    total_flops = model.decode_total_flops(batch_size, seq_len)
    eff_flops_s = n_chips * hw.peak_tflops(precision) * 1e12 * hw.eta_comp
    t_compute_s = total_flops / eff_flops_s

    # 2. Primary memory bandwidth time (HBM or on-chip SRAM)
    if hw.arch_class == "wafer_memoryx_stream":
        # On-wafer SRAM reads active KV + activations + layer weights once loaded into SRAM
        on_wafer_bytes = kv_bytes + batch_size * model.kv_bytes_per_token(p_kv) + act_bytes + w_bytes
        eff_mem_bw = n_chips * hw.mem_bw_tb_s * 1e12 * hw.eta_mem
        t_memory_s = on_wafer_bytes / eff_mem_bw
    else:
        total_mem_bytes = model.decode_total_bytes(batch_size, seq_len, p_w, p_kv)
        # Subtract spilled KV bytes from primary memory read (they are read over spill link)
        primary_bytes = max(0.0, total_mem_bytes - kv_spill_bytes)
        eff_mem_bw = n_chips * hw.mem_bw_tb_s * 1e12 * hw.eta_mem
        t_memory_s = primary_bytes / eff_mem_bw

    # 3. Off-wafer weight streaming time (only for wafer_memoryx_stream)
    t_stream_s = 0.0
    if hw.arch_class == "wafer_memoryx_stream":
        stream_bw = (
            stream_bw_override_tb_s
            if stream_bw_override_tb_s is not None
            else (hw.off_wafer_stream_bw_tb_s or 1.2)
        )
        # Weights streamed once per decode step across all layers (amortized across batch B,
        # but at B=1 there is zero cross-request reuse!).
        t_stream_s = w_bytes / (n_chips * stream_bw * 1e12) + (
            model.n_layers * hw.off_wafer_layer_overhead_us * 1e-6
        )

    # 4. KV spill penalty if fixed cluster overflows primary memory
    t_kv_spill_s = 0.0
    if kv_spill_bytes > 0.0:
        t_kv_spill_s = kv_spill_bytes / (n_chips * kv_spill_bw_gb_s * 1e9)

    # 5. Inter-chip communication / NoC overhead
    t_comm_s = _compute_comm_time_s(hw, model, batch_size, n_chips, act_dtype_bytes=2.0)

    # Overlap compute, primary memory, and off-wafer streaming via double-buffering;
    # expose communication & spill latency.
    t_exec_s = max(t_compute_s, t_memory_s, t_stream_s)
    t_step_s = t_exec_s + t_comm_s + t_kv_spill_s

    # Identify dominant bottleneck
    components = {
        "compute": t_compute_s,
        "memory_bw": t_memory_s,
        "off_wafer_stream": t_stream_s,
        "comm_fabric": t_comm_s,
        "kv_spill": t_kv_spill_s,
    }
    bottleneck = max(components, key=lambda k: components[k])

    # Throughput, power, and TCO
    t_step_ms = t_step_s * 1e3
    tok_s_per_user = 1.0 / t_step_s
    cluster_tok_s = batch_size * tok_s_per_user

    cluster_power_kw = n_chips * hw.rack_amortized_kw
    tok_s_per_kw = cluster_tok_s / cluster_power_kw
    tok_s_per_40kw_rack = tok_s_per_kw * hw.standard_rack_kw

    cluster_capex_usd = n_chips * hw.capex_usd_per_unit
    cluster_hourly_tco_usd = n_chips * hw.hourly_tco_usd
    effective_tokens_per_hr = cluster_tok_s * 3600.0 * hw.utilization_factor
    cost_per_1m_tokens_usd = (cluster_hourly_tco_usd / effective_tokens_per_hr) * 1e6
    tok_s_per_1k_usd_capex = cluster_tok_s / (cluster_capex_usd / 1000.0)

    ai = model.arithmetic_intensity(batch_size, seq_len, p_w, p_kv)
    ridge_eff = hw.ridge_point(precision, effective=True)

    return DecodeMetrics(
        hw_name=hw.name,
        arch_class=hw.arch_class,
        model_name=model.name,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        n_chips=n_chips,
        weights_gb=w_bytes / 1e9,
        kv_cache_gb=kv_bytes / 1e9,
        total_mem_gb=resident_bytes / 1e9,
        cluster_usable_mem_gb=cluster_usable_bytes / 1e9,
        fits_in_primary_mem=fits_in_primary,
        kv_spill_gb=kv_spill_bytes / 1e9,
        memory_utilization=resident_bytes / cluster_usable_bytes,
        kv_fraction_of_mem=kv_bytes / max(1.0, resident_bytes),
        t_compute_ms=t_compute_s * 1e3,
        t_memory_ms=t_memory_s * 1e3,
        t_stream_ms=t_stream_s * 1e3,
        t_comm_ms=t_comm_s * 1e3,
        t_kv_spill_ms=t_kv_spill_s * 1e3,
        t_step_ms=t_step_ms,
        bottleneck=bottleneck,
        tok_s_per_user=tok_s_per_user,
        cluster_tok_s=cluster_tok_s,
        cluster_power_kw=cluster_power_kw,
        tok_s_per_kw=tok_s_per_kw,
        tok_s_per_40kw_rack=tok_s_per_40kw_rack,
        cluster_capex_usd=cluster_capex_usd,
        cluster_hourly_tco_usd=cluster_hourly_tco_usd,
        cost_per_1m_tokens_usd=cost_per_1m_tokens_usd,
        tok_s_per_1k_usd_capex=tok_s_per_1k_usd_capex,
        arithmetic_intensity=ai,
        hw_ridge_point_eff=ridge_eff,
    )
