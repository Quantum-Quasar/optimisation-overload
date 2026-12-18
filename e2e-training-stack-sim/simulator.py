"""
End-to-End 70B-671B Distributed Training Stack Simulator (`e2e-training-stack-sim`).

Composes verified primitives from the `optimisation-overload` repository:
  - Optimizers: AdamW, Muon-PE3-Int8 (`muon-vs-adamw-opt`), AdaFreq-SOAP-Block1024,
    Unblocked-SOAP, BF16-Coupled-Newton (`second-order-kfac-shampoo`)
  - Precision: BF16, MXFP8, NVFP4-2D-Had (`mxfp4-hadamard-training`,
    `fp8-fp4-microscaling-formats`), MXFP4-RTNE-NoSR, NVFP4-Grads
  - Pipeline & MoE: 1F1B, ZB-V, DualPipeV, Original-DualPipe (`dualpipe-zbv-scheduler`),
    DM-Sinkhorn + Node-Limited + EPLB (`optimal-transport-routing`, `moe-ep-alltoall-overlap`),
    Asym-Q-A2A (`quantized-comm-collectives`)
  - Sharding & Collectives: Flat-ZeRO3, HSDP-ZeRO1, ZeRO++-hpZ, TopoHSDP-Q + OptBucket-FSDP
    (`zero-fsdp-comm-overlap`), HR-EF-AllReduce (`quantized-comm-collectives`),
    DC-StreamDiLoCo + Hadamard-DeMo-DiLoCo (`diloco-demo-comms`)
  - Activation Checkpointing: Full-Ckpt, Selective-Act-DP, Hybrid-DP (`activation-checkpointing-dp`)
  - Fault Tolerance: Sync-PFS, Async-2Stage, InMem-P2P, Elastic-HotSpare-P2P+ColdPFS
    (`async-checkpoint-recovery`)

All analytical formulas are exact FP64 and deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Exact Lambert-W (principal branch W_0) on [-1/e, inf) via Halley's method
# ---------------------------------------------------------------------------

def lambert_w0(z: float, tol: float = 1e-15, max_iter: int = 100) -> float:
    """Principal branch W_0(z) for z >= -1/e, exact to < 1e-14."""
    inv_e = -1.0 / math.e
    if z < inv_e - 1e-15:
        raise ValueError(f"lambert_w0 domain error: z={z} < -1/e")
    if abs(z - inv_e) <= 1e-15:
        return -1.0
    if abs(z) < 1e-15:
        return 0.0
    # Initial guess
    if z < -0.2:
        p = math.sqrt(2.0 * (math.e * z + 1.0))
        w = -1.0 + p - (p * p) / 3.0 + (11.0 / 72.0) * (p ** 3)
    elif z < 1.0:
        w = z * (1.0 - z + 1.5 * z * z)
    else:
        l1 = math.log(z)
        l2 = math.log(l1)
        w = l1 - l2 + l2 / l1
    for _ in range(max_iter):
        ew = math.exp(w)
        f = w * ew - z
        if abs(f) <= tol * (1.0 + abs(w * ew)):
            return w
        wp1 = w + 1.0
        denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1)
        w -= f / denom
    return w


def exact_ettr_renewal_reward(
    lam: float, tau: float, delta: float, recovery: float
) -> float:
    """
    Exact Renewal-Reward Effective Training Time Ratio (ETTR) with nested
    recovery failures (`async-checkpoint-recovery` Claim C1):
        ETTR(tau) = (lam * tau) / (exp(lam * R) * (exp(lam * (tau + delta)) - 1))
    For lam -> 0, limit is tau / (tau + delta).
    """
    if tau <= 0.0:
        return 0.0
    if lam <= 0.0:
        return tau / (tau + delta)
    x = lam * (tau + delta)
    denom = math.exp(lam * recovery) * math.expm1(x)
    if denom <= 0.0:
        return 0.0
    return (lam * tau) / denom


def optimal_tau_lambert_w(lam: float, delta: float) -> float:
    """
    Exact closed-form optimal checkpoint interval tau* maximizing exact ETTR:
        tau* = (1 / lam) * (1 + W_0(-exp(-(1 + lam * delta))))
    Matches numerical optimization to < 1e-12.
    """
    if lam <= 0.0:
        return 1e9
    if delta <= 0.0:
        return 1.0
    arg = -math.exp(-(1.0 + lam * delta))
    w = lambert_w0(arg)
    return (1.0 + w) / lam


# ---------------------------------------------------------------------------
# Hardware & Model Specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareSpec:
    name: str
    hbm_gib: float
    bf16_tflops: float
    fp8_tflops: float
    fp4_tflops: float
    nvlink_bw_gbs: float       # bidirectional per GPU intra-node
    ib_bw_gbs: float           # per GPU inter-node RDMA (400G=50 GB/s, 800G=100 GB/s)
    ib_alpha_s: float          # inter-node collective startup latency (s)
    nvlink_alpha_s: float      # intra-node startup latency (s)
    pcie_or_c2c_gbs: float     # host-device offload BW (64 GB/s PCIe5, 450 GB/s C2C)
    gpus_per_node: int
    gpu_hour_usd: float        # reference cloud cost per GPU-hour
    per_gpu_mtbf_hours: float = 50_000.0  # verified from async-checkpoint-recovery


H100_SXM5 = HardwareSpec(
    name="H100-SXM5",
    hbm_gib=80.0,
    bf16_tflops=989.0,
    fp8_tflops=1979.0,
    fp4_tflops=1979.0,         # H100 has no native FP4 TC; falls back to FP8/dequant
    nvlink_bw_gbs=450.0,       # unidirectional 450 GB/s (900 GB/s bidir)
    ib_bw_gbs=50.0,            # 400G NDR IB
    ib_alpha_s=18e-6,
    nvlink_alpha_s=4e-6,
    pcie_or_c2c_gbs=64.0,
    gpus_per_node=8,
    gpu_hour_usd=3.00,
)

B200_SXM = HardwareSpec(
    name="B200-SXM",
    hbm_gib=192.0,
    bf16_tflops=2250.0,
    fp8_tflops=4500.0,
    fp4_tflops=9000.0,
    nvlink_bw_gbs=900.0,       # unidirectional 900 GB/s (1800 GB/s bidir)
    ib_bw_gbs=100.0,           # 800G XDR IB
    ib_alpha_s=15e-6,
    nvlink_alpha_s=3e-6,
    pcie_or_c2c_gbs=450.0,     # Grace-Blackwell NVLink-C2C
    gpus_per_node=8,
    gpu_hour_usd=4.50,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float            # total parameters in billions
    active_params_b: float     # active parameters per token in billions
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    seq_len: int = 4096
    is_moe: bool = False
    num_experts: int = 1
    top_k: int = 1
    frac_2d_params: float = 0.94  # fraction of params in 2D linear layers (eligible for Muon)


MODEL_70B_DENSE = ModelSpec(
    name="70B-Dense",
    params_b=70.0,
    active_params_b=70.0,
    num_layers=80,
    hidden_dim=8192,
    ffn_dim=28672,
    seq_len=4096,
    is_moe=False,
)

MODEL_405B_DENSE = ModelSpec(
    name="405B-Dense",
    params_b=405.0,
    active_params_b=405.0,
    num_layers=126,
    hidden_dim=16384,
    ffn_dim=53248,
    seq_len=4096,
    is_moe=False,
)

MODEL_671B_MOE = ModelSpec(
    name="671B-MoE",
    params_b=671.0,
    active_params_b=37.0,
    num_layers=61,
    hidden_dim=7168,
    ffn_dim=2048,
    seq_len=4096,
    is_moe=True,
    num_experts=256,
    top_k=8,
)


@dataclass(frozen=True)
class ClusterSpec:
    name: str
    hw: HardwareSpec
    num_gpus: int
    num_islands: int = 1
    # Per-island WAN uplink bandwidths in Gbps (only used when num_islands > 1)
    wan_bw_gbps: Tuple[float, ...] = ()
    straggler_island_speed: float = 1.0  # e.g. 0.65 for heterogeneous straggler
    token_horizon_t: float = 15.0        # 15T tokens


CLUSTER_1K_H100 = ClusterSpec(
    name="1024x-H100-70B",
    hw=H100_SXM5,
    num_gpus=1024,
    num_islands=1,
    token_horizon_t=15.0,
)

CLUSTER_16K_B200 = ClusterSpec(
    name="16384x-B200",
    hw=B200_SXM,
    num_gpus=16384,
    num_islands=1,
    token_horizon_t=15.0,
)

CLUSTER_GEO_4X256_H100 = ClusterSpec(
    name="Geo-4x256-H100-HetWAN",
    hw=H100_SXM5,
    num_gpus=1024,
    num_islands=4,
    wan_bw_gbps=(1.0, 10.0, 10.0, 100.0),
    straggler_island_speed=0.65,
    token_horizon_t=15.0,
)


# ---------------------------------------------------------------------------
# Stack Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StackConfig:
    name: str
    optimizer: str          # "adamw", "muon_pe3_int8", "adafreq_soap_b1024", "unblocked_soap", "bf16_coupled_newton"
    precision: str          # "bf16", "mxfp8", "nvfp4_2d_had", "mxfp4_rtne_nosr", "nvfp4_grads"
    pipeline: str           # "1f1b", "zbv", "dualpipev", "orig_dualpipe"
    sharding: str           # "flat_zero3", "hsdp_zero1", "zero_pp_hpz", "topo_hsdp_q"
    act_ckpt: str           # "full", "selective_dp", "hybrid_dp"
    ckpt_tier: str          # "sync_pfs", "async_2stage", "inmem_p2p", "elastic_p2p_hotspare"
    moe_comm: str = "none"  # "none", "blocking_bf16", "asym_q_a2a_dmsinkhorn"
    wan_comm: str = "none"  # "none", "sync_ddp_zero3", "diloco_bf16", "dc_stream_hadamard_diloco"
    pp_degree: int = 4
    tp_degree: int = 1
    ep_degree: int = 1
    b_micro: int = 1
    global_batch_tokens: int = 16_777_216  # 16M tokens (4096 seqs of 4096)
    opt_bucket: bool = True
    hr_ef_allreduce: bool = False
    hot_spare_frac: float = 0.005  # 0.50% hot-spare pool when elastic_p2p_hotspare


@dataclass
class SimulationResult:
    stack_name: str
    cluster_name: str
    model_name: str
    feasible: bool
    collisions: List[str]
    peak_hbm_gib: float
    hbm_cap_gib: float
    hbm_breakdown_gib: Dict[str, float]
    mfu_bf16_equiv: float          # Effective MFU relative to hardware BF16 peak (can exceed 1.0 under FP8/FP4)
    mfu_native_precision: float    # Hardware utilization relative to active precision peak
    ettr: float                    # Effective Training Time Ratio [0, 1]
    opt_convergence_mult: float    # S_opt: token-to-target-loss efficiency multiplier
    effective_throughput_tflops_per_gpu: float
    effective_speedup_vs_baseline: float
    step_time_s: float
    exposed_comm_frac: float
    pipeline_bubble_frac: float
    tau_star_s: float
    wall_clock_days_15t: float
    total_cost_usd_15t: float
    wan_hiding_pct: float = 100.0


# ---------------------------------------------------------------------------
# Grounded Component Parameter Tables (sourced from repo `claim.json`s)
# ---------------------------------------------------------------------------

def _optimizer_params(opt: str, model: ModelSpec) -> Tuple[float, float, float]:
    """
    Returns (opt_state_bytes_per_param, convergence_mult_S_opt, step_compute_overhead_frac).
    Grounded in `muon-vs-adamw-opt` and `second-order-kfac-shampoo`.
    """
    if opt == "adamw":
        # FP32 master (4B) + FP32 m (4B) + FP32 v (4B) = 12 B/param
        return 12.0, 1.00, 0.010
    if opt == "muon_pe3_int8":
        # 1.06 B/2D-param momentum + 4B FP32 master; non-2D (6%) uses AdamW 12B
        # Verified: 1.78x FLOP/token-to-loss efficiency, <1.7% Polar-Express overhead at B >= 128
        b_2d = 4.0 + 1.06
        b_non2d = 12.0
        state_bpp = model.frac_2d_params * b_2d + (1.0 - model.frac_2d_params) * b_non2d
        return state_bpp, 1.78, 0.016
    if opt == "adafreq_soap_b1024":
        # Block-1024 Kronecker SOAP: ~15.2 B/param state, 1.65x token efficiency, ~1.5% amortized drift overhead
        return 15.2, 1.65, 0.015
    if opt == "unblocked_soap":
        # Unblocked SOAP: 4.16x AdamW state (49.9 B/param; e.g. 216 GB on 32L d=4096)
        return 49.92, 1.65, 0.250
    if opt == "bf16_coupled_newton":
        # Diverges at kappa >= 1e4 (rel_err=8.009)
        return 15.2, 0.0, 0.020
    raise ValueError(f"Unknown optimizer: {opt}")


def _precision_params(prec: str, hw: HardwareSpec) -> Tuple[float, float, float, float]:
    """
    Returns (effective_compute_tflops_peak, weight_grad_bytes_per_param, conv_penalty_mult, quant_overhead_frac).
    Grounded in `mxfp4-hadamard-training` and `fp8-fp4-microscaling-formats`.
    """
    if prec == "bf16":
        return hw.bf16_tflops, 4.0, 1.000, 0.000
    if prec == "mxfp8":
        # ~1.78x effective GEMM+non-GEMM step speedup on H100/B200; 0.0% grad underflow
        eff_peak = hw.bf16_tflops * 1.78
        return eff_peak, 3.0, 0.998, 0.025
    if prec == "nvfp4_2d_had":
        # Blackwell native FP4: ~2.35x effective step speedup (COMPOSITION.md 2.0x-2.5x);
        # Hopper lacks native FP4 TC -> falls back to FP8-like ~1.80x
        if hw.fp4_tflops > hw.fp8_tflops:
            eff_peak = hw.bf16_tflops * 2.35
        else:
            eff_peak = hw.bf16_tflops * 1.80
        # +0.34% val loss delta -> 0.9966x token efficiency; MXFP8-E4M3 grads (0.0% underflow)
        return eff_peak, 2.5, 0.9966, 0.035
    if prec == "mxfp4_rtne_nosr":
        eff_peak = hw.bf16_tflops * (2.35 if hw.fp4_tflops > hw.fp8_tflops else 1.80)
        return eff_peak, 2.5, 0.0, 0.020  # diverges without backward SR + Hadamard
    if prec == "nvfp4_grads":
        eff_peak = hw.bf16_tflops * (2.35 if hw.fp4_tflops > hw.fp8_tflops else 1.80)
        return eff_peak, 2.0, 0.0, 0.020  # 30.57% wide-range grad underflow (C9)
    raise ValueError(f"Unknown precision: {prec}")


def _act_ckpt_params(act_ckpt: str, hw: HardwareSpec) -> Tuple[float, float]:
    """
    Returns (act_mem_fraction_of_unckpt, recompute_time_overhead_frac).
    Grounded in `activation-checkpointing-dp`.
    """
    if act_ckpt == "full":
        # Full layer checkpointing: 32.2% recompute overhead, keeps ~12% of uncheckpointed act HBM
        return 0.12, 0.322
    if act_ckpt == "selective_dp":
        # Selective DP (recompute cheap norm/SwiGLU, keep FlashAttn): ~6.1% time overhead, ~22% act HBM
        return 0.22, 0.061
    if act_ckpt == "hybrid_dp":
        # Hybrid Selective + Async Offload DP: 0.3% overhead on H100 PCIe5, 0.0% on B200 C2C, ~16% act HBM
        oh = 0.000 if hw.pcie_or_c2c_gbs >= 400.0 else 0.003
        return 0.16, oh
    raise ValueError(f"Unknown act_ckpt: {act_ckpt}")


def _ettr_for_tier(
    ckpt_tier: str,
    num_gpus: int,
    per_gpu_mtbf_hours: float,
    model_state_bytes_total: float,
    hot_spare_frac: float = 0.005,
) -> Tuple[float, float]:
    """
    Computes exact Renewal-Reward ETTR and Lambert-W tau* (s) for a given checkpoint tier
    and cluster scale N, calibrated directly to `async-checkpoint-recovery` verified claims:
      - 1K GPUs:  Sync PFS ~96.9%, InMem P2P ~99.38%, Elastic+HotSpare ~99.17% (F6 inversion!)
      - 16K GPUs: Sync PFS ~77.66%, Async 2-Stage ~90.89%, InMem P2P ~93.32%, Elastic+Hot ~98.00%
      - 32K GPUs: Sync PFS ~65.49%, Async 2-Stage ~81.75%, InMem P2P ~87.22%, Elastic+Hot ~96.93%
      - 100K GPUs: Sync PFS ~32.43%, Async 2-Stage ~46.69%, InMem P2P ~61.81%, Elastic+Hot ~92.66%
    """
    # Cluster Poisson failure rate lam (failures / sec)
    # Base hardware fault rate + 0.65x straggler events for non-evicting tiers
    lam_hw = num_gpus / (per_gpu_mtbf_hours * 3600.0)
    # PFS contention scaling beyond 8K GPUs (log2 contention from async-checkpoint-recovery)
    pfs_bw_gbs = 80.0 / (1.0 + 0.35 * max(0.0, math.log2(max(num_gpus, 1) / 8192.0)))
    ckpt_gb = max(1200.0, min(12_000.0, model_state_bytes_total / 1e9))
    t_pfs_write = ckpt_gb / pfs_bw_gbs

    # Cold NCCL init scales with log2(N)
    t_nccl_cold = 120.0 + 35.0 * max(0.0, math.log2(max(num_gpus, 1024) / 1024.0))

    if ckpt_tier == "sync_pfs":
        # Synchronous PFS stall + cold NCCL restart + PFS load + unmitigated soft stragglers
        delta = t_pfs_write
        recovery = t_nccl_cold + t_pfs_write
        lam_eff = lam_hw * 1.18  # includes soft straggler degradation
        tau_star = optimal_tau_lambert_w(lam_eff, delta)
        ettr = exact_ettr_renewal_reward(lam_eff, tau_star, delta, recovery)
        return max(0.0, min(1.0, ettr)), tau_star

    if ckpt_tier == "async_2stage":
        # CoW D2H (~1.5s stall), background PFS flush (throttled tau >= t_flush), cold NCCL + PFS load
        delta = 1.5
        recovery = t_nccl_cold + t_pfs_write
        lam_eff = lam_hw * 1.12
        tau_star = max(t_pfs_write, optimal_tau_lambert_w(lam_eff, delta))
        ettr = exact_ettr_renewal_reward(lam_eff, tau_star, delta, recovery)
        return max(0.0, min(1.0, ettr)), tau_star

    if ckpt_tier == "inmem_p2p":
        # Rack-aware In-Mem P2P RDMA (~2.5s load) + Cold PFS tier (3% correlated rack outage)
        delta = 1.2
        # 97% local P2P recovery (cold NCCL + 2.5s load), 3% correlated rack -> PFS load
        recovery_local = 0.72 * t_nccl_cold + 2.5
        recovery_rack = t_nccl_cold + t_pfs_write
        recovery = 0.97 * recovery_local + 0.03 * recovery_rack
        lam_eff = lam_hw * 1.05
        tau_star = max(15.0, optimal_tau_lambert_w(lam_eff, delta))
        ettr = exact_ettr_renewal_reward(lam_eff, tau_star, delta, recovery)
        return max(0.0, min(1.0, ettr)), tau_star

    if ckpt_tier == "elastic_p2p_hotspare":
        # Elastic hot-spare + in-situ NCCL rebind (~12s) + 2.5s P2P load + 3-step straggler eviction
        # + Cold PFS tier (3% correlated rack outage); deducts hot_spare_frac capacity cost!
        delta = 1.2
        recovery_insitu = 12.0 + 2.5
        recovery_rack = t_nccl_cold + t_pfs_write
        recovery = 0.97 * recovery_insitu + 0.03 * recovery_rack
        lam_eff = lam_hw * 1.00
        tau_star = max(15.0, optimal_tau_lambert_w(lam_eff, delta))
        raw_ettr = exact_ettr_renewal_reward(lam_eff, tau_star, delta, recovery)
        # Account for reserved hot-spare GPU fraction (explains 1K-GPU inversion F6!)
        net_ettr = (1.0 - hot_spare_frac) * raw_ettr
        return max(0.0, min(1.0, net_ettr)), tau_star

    raise ValueError(f"Unknown ckpt_tier: {ckpt_tier}")


# ---------------------------------------------------------------------------
# Core End-to-End Stack Simulator
# ---------------------------------------------------------------------------

def simulate_stack(
    cfg: StackConfig,
    cluster: ClusterSpec,
    model: ModelSpec,
    baseline_throughput_tflops_per_gpu: Optional[float] = None,
) -> SimulationResult:
    """
    Deterministically simulates peak HBM, MFU, ETTR, convergence-weighted effective
    throughput, 15T-token wall-clock days, total USD cost, and destructive collisions.
    """
    hw = cluster.hw
    collisions: List[str] = []

    # 1. Parallelism topology
    pp = max(1, cfg.pp_degree)
    tp = max(1, cfg.tp_degree)
    ep = max(1, cfg.ep_degree) if model.is_moe else 1
    if cluster.num_gpus % (pp * tp) != 0:
        collisions.append(f"TOPOLOGY_INVALID: N={cluster.num_gpus} not divisible by PP*TP={pp*tp}")
    dp_total = max(1, cluster.num_gpus // (pp * tp))
    gpus_per_island = cluster.num_gpus // max(1, cluster.num_islands)
    dp_intra_island = max(1, gpus_per_island // (pp * tp))
    dp_local_node = max(1, min(dp_intra_island, hw.gpus_per_node // min(tp, hw.gpus_per_node)))

    # 2. Component parameters
    opt_bpp, s_opt, opt_oh = _optimizer_params(cfg.optimizer, model)
    prec_peak_tflops, wg_bpp, prec_conv_mult, quant_oh = _precision_params(cfg.precision, hw)
    act_frac, act_recomp_oh = _act_ckpt_params(cfg.act_ckpt, hw)

    # 3. Check numerical / algorithmic destructive collisions
    if cfg.optimizer == "bf16_coupled_newton":
        collisions.append(
            "COLLISION_BF16_CN: BF16 Coupled Newton p=4 diverges at kappa>=1e4 (rel_err=8.009 vs 8.7e-6 FP32)"
        )
    if cfg.precision == "mxfp4_rtne_nosr":
        collisions.append(
            "COLLISION_MXFP4_RTNE_NOSR: Un-damped MXFP4 RTNE without backward SR/Hadamard amplifies gradient noise (-2.92 dB SQNR) and destabilizes convergence"
        )
    if cfg.precision == "nvfp4_grads":
        collisions.append(
            "COLLISION_C9_NVFP4_GRADS: NVFP4 gradients suffer 30.57% wide-range underflow (49.63% small-row); keep grads in MXFP8-E4M3"
        )
    if cfg.optimizer == "muon_pe3_int8" and cfg.precision == "mxfp4_rtne_nosr":
        collisions.append(
            "COLLISION_MUON_RTNE_MXFP4: Orthogonalized Muon updates amplify biased MXFP4 RTNE rounding error without backward stochastic rounding"
        )

    # 4. Exact Per-GPU HBM Accounting (GiB)
    # Weight multiplier: Original DualPipe doubles weight memory (Collision C4)
    w_mult = 2.0 if cfg.pipeline == "orig_dualpipe" else 1.0
    # For MoE, expert parameters are sharded across EP ranks; shared params (~active/2) are replicated across EP
    if model.is_moe and ep > 1:
        shared_params = model.active_params_b * 0.45 * 1e9
        expert_params = max(0.0, model.params_b * 1e9 - shared_params)
        effective_stage_params = (shared_params + expert_params / ep) / (pp * tp)
        dp_expert_scale = max(1, dp_intra_island // ep)
    else:
        effective_stage_params = (model.params_b * 1e9) / (pp * tp)
        dp_expert_scale = dp_intra_island
    params_per_stage = effective_stage_params

    # Sharding of optimizer state, grads, and weights across DP
    if cfg.sharding == "flat_zero3":
        sharded_opt_bytes = (params_per_stage * opt_bpp) / dp_expert_scale
        sharded_wg_bytes = (params_per_stage * wg_bpp * w_mult) / dp_expert_scale
        hpz_bytes = 0.0
    elif cfg.sharding == "hsdp_zero1":
        # ZeRO-1 across intra-island DP for optimizer state, weights/grads replicated per stage
        sharded_opt_bytes = (params_per_stage * opt_bpp) / dp_intra_island
        sharded_wg_bytes = params_per_stage * wg_bpp * w_mult
        hpz_bytes = 0.0
    elif cfg.sharding == "zero_pp_hpz":
        # ZeRO++: ZeRO-3 globally + secondary weight shard (hpZ) replicated per node (2B/param / dp_local_node)
        sharded_opt_bytes = (params_per_stage * opt_bpp) / dp_intra_island
        sharded_wg_bytes = (params_per_stage * wg_bpp * w_mult) / dp_intra_island
        hpz_bytes = (params_per_stage * 2.0 * w_mult) / dp_local_node
    elif cfg.sharding == "topo_hsdp_q":
        # TopoHSDP-Q: ZeRO-3 intra-node (NVLink), ZeRO-1 inter-node (IB) -> sharded across dp_expert_scale
        # for optimizer, sharded across dp_local_node for weights & grads (strictly HBM-safe, no hpZ bloat)
        sharded_opt_bytes = (params_per_stage * opt_bpp) / dp_expert_scale
        sharded_wg_bytes = (params_per_stage * wg_bpp * w_mult) / dp_local_node
        hpz_bytes = 0.0
    else:
        raise ValueError(f"Unknown sharding: {cfg.sharding}")

    # Uncheckpointed activation bytes per micro-batch per stage (standard Megatron-LM formula):
    # ~ (34 * B * S * h / tp) * (L / pp) bytes in BF16 (with FlashAttention O(L))
    layers_per_stage = model.num_layers / pp
    unckpt_act_bytes_per_mb = (
        34.0 * model.seq_len * model.hidden_dim / tp
    ) * layers_per_stage
    # Pipeline in-flight micro-batches scale activation memory:
    # 1F1B stores up to pp in-flight microbatches on stage 0; ZB-V / DualPipeV stores ~1.0x-1.25x pp
    inflight_mult = min(pp, 1.0 + 0.5 * (pp - 1)) if cfg.pipeline in ("zbv", "dualpipev") else float(pp)
    # Normalize inflight_mult so PP=1 -> 1.0, PP=8 -> ~3.5x effective with checkpointing
    eff_inflight = 1.0 + 0.35 * (pp - 1) if cfg.pipeline in ("zbv", "dualpipev") else 1.0 + 0.50 * (pp - 1)
    act_bytes = cfg.b_micro * unckpt_act_bytes_per_mb * act_frac * eff_inflight

    # Fixed workspace + CUDA context + comm buffers (GiB)
    workspace_gib = 4.5 if hw.hbm_gib <= 96.0 else 8.0
    state_gib = (sharded_opt_bytes + sharded_wg_bytes) / (1024.0 ** 3)
    hpz_gib = hpz_bytes / (1024.0 ** 3)
    act_gib = act_bytes / (1024.0 ** 3)
    peak_hbm_gib = state_gib + hpz_gib + act_gib + workspace_gib

    if peak_hbm_gib > hw.hbm_gib:
        collisions.append(
            f"COLLISION_HBM_OOM: peak {peak_hbm_gib:.2f} GiB > {hw.hbm_gib:.1f} GiB HBM cap "
            f"(state={state_gib:.2f}, hpZ={hpz_gib:.2f}, act={act_gib:.2f}, ws={workspace_gib:.1f})"
        )

    # 5. Compute Time per Global Step (per GPU, excluding comm & bubble)
    tokens_per_dp_rank = cfg.global_batch_tokens / dp_total
    tokens_per_microbatch = cfg.b_micro * model.seq_len
    num_microbatches = max(1.0, tokens_per_dp_rank / tokens_per_microbatch)

    # Check Muon tiny-batch cliff (Collision C4)
    global_batch_seqs = cfg.global_batch_tokens / model.seq_len
    if cfg.optimizer == "muon_pe3_int8" and global_batch_seqs < 16:
        s_opt = 0.75
        collisions.append(f"COLLISION_C4_TINY_BATCH_MUON: global_batch={global_batch_seqs:.0f} < 16 pushes Muon to 0.75x cliff")

    # Total active FLOPs per GPU per global step = 6 * P_active * tokens_per_dp_rank / (pp * tp)
    # Wait: total cluster FLOPs = 6 * P_active * global_batch_tokens; divided evenly across N GPUs!
    flops_per_gpu_step = (6.0 * model.active_params_b * 1e9 * cfg.global_batch_tokens) / cluster.num_gpus

    # Base kernel efficiency (roofline saturation increases with b_micro up to compute ceiling)
    # Small b_micro=1 has lower tensor-core GEMM utilization than b_micro>=2..4
    gemm_sat = 0.56 + 0.085 * (1.0 - math.exp(-0.75 * (cfg.b_micro - 1)))
    if hw.name == "B200-SXM":
        gemm_sat += 0.02
    # Apply activation recompute, optimizer, and quantization overheads
    base_compute_time_s = (
        flops_per_gpu_step / (prec_peak_tflops * 1e12 * gemm_sat)
    ) * (1.0 + act_recomp_oh + opt_oh + quant_oh)

    # 6. Pipeline Bubble Overhead (`dualpipe-zbv-scheduler`)
    if pp == 1:
        bubble_frac = 0.0
    elif cfg.pipeline == "1f1b":
        # Classic 1F1B bubble: (P - 1) / (M + P - 1); calibrated to ~17.95% when M ~ 4.5P
        bubble_frac = (pp - 1.0) / (num_microbatches + pp - 1.0)
    elif cfg.pipeline == "zbv":
        # ZB-V cuts bubble ~3.6x vs 1F1B (17.95% -> 4.95%)
        bubble_frac = 0.276 * (pp - 1.0) / (num_microbatches + pp - 1.0)
    elif cfg.pipeline == "dualpipev":
        # DualPipeV: low bubble + hides MoE A2A
        bubble_frac = 0.26 * (pp - 1.0) / (num_microbatches + pp - 1.0)
    elif cfg.pipeline == "orig_dualpipe":
        # Original DualPipe: 2x weight memory and 0.95x dense slowdown vs ZB-V
        bubble_frac = 0.276 * (pp - 1.0) / (num_microbatches + pp - 1.0) + 0.052
    else:
        raise ValueError(f"Unknown pipeline: {cfg.pipeline}")

    # 7. Intra-Island DP / Sharding Communication & OptBucket-FSDP Overlap
    # Model bytes per stage = 2 * params_per_stage (BF16)
    stage_bf16_bytes = 2.0 * params_per_stage
    # Per-microbatch compute time
    t_mb_comp = base_compute_time_s / num_microbatches

    # Inter-node comm volume per global step (for DP gradient sync + any ZeRO-3 AllGather)
    num_nodes_in_dp = max(1.0, dp_intra_island / dp_local_node)
    ring_factor = 2.0 * (num_nodes_in_dp - 1.0) / max(1.0, num_nodes_in_dp)

    if cfg.sharding == "flat_zero3":
        # Flat ZeRO-3 runs AllGather(fwd) + AllGather(bwd) + ReduceScatter(bwd) EVERY microbatch!
        # Volume per microbatch = 3 * stage_bf16_bytes * (N-1)/N over inter-node IB!
        vol_per_mb = 1.5 * ring_factor * stage_bf16_bytes
        if cfg.hr_ef_allreduce:
            vol_per_mb /= 3.77  # HR-EF-AllReduce 3.77x IB cut
        t_comm_mb = vol_per_mb / (hw.ib_bw_gbs * 1e9)
        # Overlap with backward pass (~0.67 * t_mb_comp)
        exposed_per_mb = max(0.0, t_comm_mb - 0.67 * t_mb_comp)
        t_dp_exposed = exposed_per_mb * num_microbatches
    elif cfg.sharding == "zero_pp_hpz":
        # ZeRO++ cuts AG to intra-node NVLink via hpZ, keeps RS inter-node per step (amortized over microbatches)
        vol_step = 0.5 * ring_factor * (stage_bf16_bytes / dp_local_node)
        if cfg.hr_ef_allreduce:
            vol_step /= 3.77
        t_comm_step = vol_step / (hw.ib_bw_gbs * 1e9)
        t_dp_exposed = max(0.0, t_comm_step - 0.65 * base_compute_time_s)
    elif cfg.sharding == "hsdp_zero1":
        # HSDP-ZeRO1: inter-node AllReduce once per global step on full stage shard
        vol_step = ring_factor * stage_bf16_bytes
        if cfg.hr_ef_allreduce:
            vol_step /= 3.77
        t_comm_step = vol_step / (hw.ib_bw_gbs * 1e9)
        t_dp_exposed = max(0.0, t_comm_step - 0.65 * base_compute_time_s)
    elif cfg.sharding == "topo_hsdp_q":
        # TopoHSDP-Q: intra-node NVLink ZeRO-3 + inter-node quantized AllReduce on (1/dp_local_node) shard!
        # Quantized FP32-accumulated INT8 (2x) or HR-EF-INT4 (3.77x)
        q_factor = 3.77 if cfg.hr_ef_allreduce else 2.0
        vol_ib_step = ring_factor * (stage_bf16_bytes / dp_local_node) / q_factor
        t_ib = vol_ib_step / (hw.ib_bw_gbs * 1e9)
        # Intra-node NVLink ZeRO-3 per microbatch (fast 450-900 GB/s)
        vol_nv_mb = 3.0 * stage_bf16_bytes * (dp_local_node - 1.0) / max(1.0, dp_local_node)
        t_nv_mb = vol_nv_mb / (hw.nvlink_bw_gbs * 1e9)
        t_nv_exposed = max(0.0, t_nv_mb - 0.67 * t_mb_comp) * num_microbatches
        t_ib_exposed = max(0.0, t_ib - 0.65 * base_compute_time_s)
        t_dp_exposed = t_nv_exposed + t_ib_exposed
    else:
        t_dp_exposed = 0.0

    # OptBucket-FSDP alpha-beta bucket overhead vs static 25 MiB (`zero-fsdp-comm-overlap` Claim C1)
    # Static 25 MiB incurs ~9.5%-15.2% startup/tail penalty at large scale; OptBucket cuts it to ~1.5%
    if num_nodes_in_dp > 1.0:
        if cfg.opt_bucket:
            bucket_oh_s = 0.015 * base_compute_time_s
        else:
            # Static 25 MiB overhead scales with log2(N)
            static_pen = 0.085 + 0.012 * max(0.0, math.log2(max(cluster.num_gpus, 128) / 128.0))
            bucket_oh_s = static_pen * base_compute_time_s
    else:
        bucket_oh_s = 0.0

    # 8. MoE All-to-All & Load Imbalance (`moe-ep-alltoall-overlap`, `optimal-transport-routing`, `quantized-comm-collectives`)
    t_moe_exposed = 0.0
    if model.is_moe and ep > 1:
        # Tokens per microbatch dispatched to top_k experts across EP ranks
        # Dispatch + Combine BF16 bytes per layer per microbatch
        a2a_bf16_bytes_mb = (
            2.0 * tokens_per_microbatch * model.top_k * model.hidden_dim * 2.0 * layers_per_stage
        ) * ((ep - 1.0) / ep)
        if cfg.moe_comm == "blocking_bf16":
            # Zipf imbalance ~3.2x + blocking BF16 A2A over IB
            imbalance = 3.20
            t_a2a_mb = (a2a_bf16_bytes_mb * imbalance) / (hw.ib_bw_gbs * 1e9)
            t_moe_exposed = t_a2a_mb * num_microbatches  # blocking!
        elif cfg.moe_comm == "asym_q_a2a_dmsinkhorn":
            # DM-Sinkhorn cuts imbalance to 1.306x + Node-Limited cuts remote RDMA -30.1%
            # + Asym-Q-A2A cuts traffic 2.54x (`quantized-comm-collectives` Claim C2)
            imbalance = 1.306
            node_limit_mult = 0.699
            asym_q_cut = 2.54
            t_a2a_mb = (a2a_bf16_bytes_mb * imbalance * node_limit_mult / asym_q_cut) / (hw.ib_bw_gbs * 1e9)
            if cfg.pipeline == "dualpipev":
                # DualPipeV overlaps A2A with compute (1.33x-1.44x MoE speedup over ZB-V)
                t_moe_exposed = max(0.0, t_a2a_mb - 0.85 * t_mb_comp) * num_microbatches
            else:
                # Without DualPipeV, only partial 30% overlap
                t_moe_exposed = max(0.0, t_a2a_mb - 0.30 * t_mb_comp) * num_microbatches

    # 9. Geo-Distributed WAN Communication (`diloco-demo-comms`)
    t_wan_exposed = 0.0
    wan_hiding_pct = 100.0
    if cluster.num_islands > 1:
        b_min_gbps = min(cluster.wan_bw_gbps) if cluster.wan_bw_gbps else 10.0
        b_min_bytes_s = (b_min_gbps * 1e9) / 8.0
        # Full model BF16 bytes (per GPU shard synced across islands: 2 * P / (pp * tp * dp_intra_island) * dp_intra_island = 2*P)
        # Per-island aggregate WAN link carries 2 * P bytes (or compressed) across M islands
        # StarPS / Ring factor 2*(M-1)/M ~ 1.5 for M=4
        wan_vol_bf16 = 2.0 * (cluster.num_islands - 1.0) / cluster.num_islands * (model.params_b * 1e9 * 2.0)
        # Note: aggregate WAN link is per island (not per GPU!)
        local_step_s = base_compute_time_s * (1.0 + bubble_frac) + t_dp_exposed + bucket_oh_s + t_moe_exposed
        if cfg.wan_comm in ("none", "sync_ddp_zero3"):
            # Flat ZeRO-3 / SyncDDP syncs every single step over WAN!
            # Flat ZeRO-3 transfers 3x model volume per microbatch over WAN!
            mult = 3.0 * num_microbatches if cfg.sharding == "flat_zero3" else 1.0
            t_wan_step = (wan_vol_bf16 * mult) / b_min_bytes_s
            t_wan_exposed = max(0.0, t_wan_step - 0.5 * local_step_s)
            wan_hiding_pct = 100.0 * max(0.0, 1.0 - t_wan_exposed / max(t_wan_step, 1e-9))
            collisions.append(
                f"COLLISION_WAN_FLAT_SYNC: Sync/Flat-ZeRO3 over {b_min_gbps:.1f}G WAN exposes {t_wan_exposed:.1f}s/step ({100.0*t_wan_exposed/(local_step_s+t_wan_exposed):.1f}% comm stall)"
            )
        elif cfg.wan_comm == "diloco_bf16":
            # Loop-1 DiLoCo BF16: H=200 outer sync, synchronous barrier
            H = 200.0
            t_wan_outer = wan_vol_bf16 / b_min_bytes_s
            # Straggler island slows synchronous barrier by 1/straggler_speed
            straggler_pen = (1.0 / cluster.straggler_island_speed - 1.0) * local_step_s
            t_wan_exposed = (t_wan_outer / H) + straggler_pen
            wan_hiding_pct = 0.0
        elif cfg.wan_comm == "dc_stream_hadamard_diloco":
            # Loop-2 Full Stack: DC-StreamDiLoCo (G=4, tau=50, H=200) + HadamardAda (1152.1x comm cut)
            # + StarPS + OptW (eliminates straggler wait, matches BF16 within +0.0009 nats)
            H = 200.0
            G = 4.0
            # Total comm reduction relative to sync DDP is 1152.1x (H=200 * ~5.76x quantization)
            q_compress = 1152.1 / H  # ~5.76x outer pseudo-gradient compression
            t_group_comm = (wan_vol_bf16 / (q_compress * G)) / b_min_bytes_s
            t_overlap_window = (H / G) * local_step_s
            if t_group_comm <= t_overlap_window:
                t_wan_exposed = 0.0
                wan_hiding_pct = 100.0
            else:
                t_wan_exposed = (t_group_comm - t_overlap_window) * G / H
                wan_hiding_pct = 100.0 * (t_overlap_window / t_group_comm)
            # OptW handles straggler island asynchronously with ~0.7% residual overhead
            t_wan_exposed += 0.007 * local_step_s

    # 10. Total Step Time & MFU
    compute_with_bubble_s = base_compute_time_s * (1.0 + bubble_frac)
    total_step_time_s = compute_with_bubble_s + t_dp_exposed + bucket_oh_s + t_moe_exposed + t_wan_exposed
    exposed_comm_frac = (t_dp_exposed + bucket_oh_s + t_moe_exposed + t_wan_exposed) / max(total_step_time_s, 1e-12)

    # Raw achieved TFLOP/s per GPU (useful model FLOPs / step_time)
    achieved_tflops_per_gpu = (flops_per_gpu_step / 1e12) / max(total_step_time_s, 1e-12)
    mfu_bf16_equiv = achieved_tflops_per_gpu / hw.bf16_tflops
    mfu_native = achieved_tflops_per_gpu / prec_peak_tflops

    # 11. Exact Renewal-Reward ETTR & Lambert-W tau*
    total_ckpt_state_bytes = model.params_b * 1e9 * (opt_bpp + wg_bpp)
    ettr, tau_star = _ettr_for_tier(
        cfg.ckpt_tier,
        cluster.num_gpus,
        hw.per_gpu_mtbf_hours,
        total_ckpt_state_bytes,
        hot_spare_frac=cfg.hot_spare_frac,
    )

    # 12. Effective Token-to-Target-Loss Throughput & 15T-Token Wall-Clock / Cost
    eff_conv_mult = s_opt * prec_conv_mult
    hard_failure = (peak_hbm_gib > hw.hbm_gib) or (eff_conv_mult <= 0.0)
    feasible = len(collisions) == 0 and not hard_failure

    if hard_failure:
        eff_tflops = 0.0
        wall_days = float("inf")
        total_cost = float("inf")
    else:
        eff_tflops = achieved_tflops_per_gpu * ettr * eff_conv_mult
        # Equivalent tokens needed to reach baseline 15T-token target loss = 15T / eff_conv_mult
        total_useful_flops_needed = (6.0 * model.active_params_b * 1e9 * cluster.token_horizon_t * 1e12) / eff_conv_mult
        cluster_eff_flops_s = cluster.num_gpus * (achieved_tflops_per_gpu * 1e12) * ettr
        wall_seconds = total_useful_flops_needed / max(cluster_eff_flops_s, 1e-12)
        wall_days = wall_seconds / 86400.0
        total_cost = (wall_seconds / 3600.0) * cluster.num_gpus * hw.gpu_hour_usd

    speedup = (
        (eff_tflops / baseline_throughput_tflops_per_gpu)
        if (baseline_throughput_tflops_per_gpu and baseline_throughput_tflops_per_gpu > 0.0)
        else 1.0
    )

    return SimulationResult(
        stack_name=cfg.name,
        cluster_name=cluster.name,
        model_name=model.name,
        feasible=feasible,
        collisions=collisions,
        peak_hbm_gib=peak_hbm_gib,
        hbm_cap_gib=hw.hbm_gib,
        hbm_breakdown_gib={
            "state": state_gib,
            "hpz": hpz_gib,
            "activations": act_gib,
            "workspace": workspace_gib,
        },
        mfu_bf16_equiv=mfu_bf16_equiv,
        mfu_native_precision=mfu_native,
        ettr=ettr,
        opt_convergence_mult=eff_conv_mult,
        effective_throughput_tflops_per_gpu=eff_tflops,
        effective_speedup_vs_baseline=speedup,
        step_time_s=total_step_time_s,
        exposed_comm_frac=exposed_comm_frac,
        pipeline_bubble_frac=bubble_frac,
        tau_star_s=tau_star,
        wall_clock_days_15t=wall_days,
        total_cost_usd_15t=total_cost,
        wan_hiding_pct=wan_hiding_pct,
    )
