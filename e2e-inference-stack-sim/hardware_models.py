"""
Physics-grounded hardware, model, interconnect, and component roofline models
for `e2e-inference-stack-sim` (Wave 13, Loop 9/10).

All component parameters are grounded in verified `claim.json` contracts from:
  - `mla-nsa-attention-lab` (Absorbed MLA 1,152 B/tok/layer; Hybrid MLA+NSA 1,224 B/tok/layer, 39.9x-47.9x attn speedup @ 128K)
  - `kv-eviction-quant-lab` (KIVI-2b+Quest 5.71x KV cap / 96.11% BW cut; KIVI-3b+Quest 4.21x KV cap / 95.95% BW cut)
  - `disaggregated-pd-routing` (Layer-wise pipelined makespan, 4.663x MLA/GQA KV ratio, 100G Eth=11 GB/s / 400G IB=45 GB/s, 0.25s elastic drain)
  - `speculative-tree-medusa-eagle` (Batch-adaptive EAGLE-3 tree crossover B*(N), H100/B200 speedups, TVD=0)
  - `fused-topp-xgrammar` (13.00 -> 4.46 us @ B=1, 47.37 -> 8.43 us @ B=64, 99.53% 1-pass spec grammar)
  - `dvfs-energy-pareto` (H100 700W / B200 1000W V-f power law, f_ridge(I), Op-KKT-DVFS, Rack-PD-PowerShift, SpecDec-DVFS alpha*)
  - `kv-tiering-cxl-nvme` (delta* = ceil(T_fetch / T_layer), p*_reuse = (T_write + T_read) / T_recompute, 2 MB coalesced RAID0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class RackHardwareSpec:
    name: str
    num_gpus: int
    hbm_gb_per_gpu: float
    hbm_bw_tb_s: float
    bf16_tflops: float
    fp8_tflops: float
    tc_eff: float
    tdp_w: float
    p_static_w: float
    p_hbm_w: float
    f_min_mhz: float
    f_max_mhz: float
    v_min: float
    v_max: float
    rack_gpu_power_cap_w: float
    gpu_capex_usd: float
    cxl_dram_gb_per_rack: float
    cxl_bw_gb_s: float
    nvme_raid0_bw_gb_s: float
    nvme_write_bw_gb_s: float
    electricity_usd_per_kwh: float = 0.10

    @property
    def total_hbm_gb(self) -> float:
        return self.num_gpus * self.hbm_gb_per_gpu

    @property
    def rack_capex_usd_per_s(self) -> float:
        # 3-year amortization with 1.35x server/network/PUE factor
        total_capex = self.num_gpus * self.gpu_capex_usd * 1.35
        return total_capex / (3.0 * 365.0 * 24.0 * 3600.0)

    def voltage(self, freq_mhz: float) -> float:
        f = max(self.f_min_mhz, min(self.f_max_mhz, freq_mhz))
        frac = (f - self.f_min_mhz) / max(1.0, self.f_max_mhz - self.f_min_mhz)
        return self.v_min + (self.v_max - self.v_min) * (frac ** 0.65)

    def _k_dyn(self) -> float:
        p_dyn_max = self.tdp_w - self.p_static_w - self.p_hbm_w
        return p_dyn_max / (self.v_max * self.v_max * self.f_max_mhz)

    def gpu_power_w(self, freq_mhz: float, sm_activity: float = 1.0) -> float:
        """Calibrated V^2 f dynamic + HBM + static power model (exact TDP at f_max, u=1.0)."""
        f = max(self.f_min_mhz, min(self.f_max_mhz, freq_mhz))
        v = self.voltage(f)
        u = max(0.25, min(1.0, sm_activity))
        p_dyn = self._k_dyn() * (v * v) * f * u
        return self.p_static_w + self.p_hbm_w + p_dyn

    def max_freq_for_power_w(self, power_cap_w: float, sm_activity: float = 1.0) -> float:
        """Inverse of gpu_power_w via exact monotone bisection."""
        if power_cap_w >= self.gpu_power_w(self.f_max_mhz, sm_activity):
            return self.f_max_mhz
        if power_cap_w <= self.gpu_power_w(self.f_min_mhz, sm_activity):
            return self.f_min_mhz
        lo, hi = self.f_min_mhz, self.f_max_mhz
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if self.gpu_power_w(mid, sm_activity) <= power_cap_w:
                lo = mid
            else:
                hi = mid
        return lo

    def eff_tflops(self, precision: str, freq_mhz: float) -> float:
        peak = self.fp8_tflops if precision in ("fp8", "mxfp4") else self.bf16_tflops
        return peak * self.tc_eff * (freq_mhz / self.f_max_mhz)

    def ridge_intensity(self, precision: str) -> float:
        peak = self.fp8_tflops if precision in ("fp8", "mxfp4") else self.bf16_tflops
        return (peak * self.tc_eff * 1e12) / (self.hbm_bw_tb_s * 1e12)

    def ridge_frequency_mhz(self, arithmetic_intensity: float, precision: str) -> float:
        """Exact roofline ridge frequency f_ridge(I) from dvfs-energy-pareto."""
        i_star = self.ridge_intensity(precision)
        f_req = self.f_max_mhz * (arithmetic_intensity / max(1e-9, i_star))
        return max(self.f_min_mhz, min(self.f_max_mhz, f_req))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    d_model: int
    num_q_heads: int
    num_kv_heads: int
    d_head: int
    vocab_size: int
    is_moe: bool
    has_native_mla: bool
    mla_bytes_per_tok_layer_bf16: float = 1152.0  # DeepSeek-V3 absorbed MLA
    mla_nsa_bytes_per_tok_layer_bf16: float = 1224.0  # Hybrid MLA+NSA

    def weight_bytes_total(self, weight_precision: str) -> float:
        b_per_param = {"bf16": 2.0, "fp8": 1.0, "mxfp4": 0.55}[weight_precision]
        return self.total_params_b * 1e9 * b_per_param

    def active_weight_bytes_per_step(self, weight_precision: str) -> float:
        b_per_param = {"bf16": 2.0, "fp8": 1.0, "mxfp4": 0.55}[weight_precision]
        return self.active_params_b * 1e9 * b_per_param

    def kv_bytes_per_token(self, kv_mode: str) -> float:
        """Total KV cache bytes/token across all layers, grounded in repo ledgers."""
        gqa_bf16 = float(self.num_layers * 2 * self.num_kv_heads * self.d_head * 2)
        if kv_mode == "gqa_bf16":
            return gqa_bf16
        if kv_mode == "gqa_fp8":
            return gqa_bf16 * 0.5
        if kv_mode == "kivi3b_quest":
            # kv-eviction-quant-lab: 4.21x capacity compression vs BF16, 91.7% dense passkey
            return gqa_bf16 / 4.21
        if kv_mode == "kivi2b_quest":
            # kv-eviction-quant-lab: 5.71x capacity compression vs BF16, 1.00 NIAH
            return gqa_bf16 / 5.71
        if kv_mode == "mla_bf16":
            # mla-nsa-attention-lab: 1,152 B/tok/layer (4.663x smaller than GQA-8 BF16)
            return self.num_layers * self.mla_bytes_per_tok_layer_bf16
        if kv_mode == "mla_nsa_fp8":
            # mla-nsa-attention-lab: 1,224 B/tok/layer BF16 -> 612 B/tok/layer FP8
            return self.num_layers * self.mla_nsa_bytes_per_tok_layer_bf16 * 0.5
        raise ValueError(f"Unknown kv_mode: {kv_mode}")

    def kv_decode_bw_fraction(self, kv_mode: str, seq_len: int) -> float:
        """Fraction of dense KV bytes actually streamed from HBM during decode."""
        if kv_mode in ("gqa_bf16", "gqa_fp8", "mla_bf16"):
            return 1.0
        if kv_mode in ("kivi3b_quest", "kivi2b_quest"):
            # Quest sparse page skipping activates strongly at long context (95.95%-96.11% BW cut at 32K+)
            if seq_len <= 2048:
                return 0.35
            if seq_len <= 16384:
                return 0.12
            return 0.0405 if kv_mode == "kivi3b_quest" else 0.0389
        if kv_mode == "mla_nsa_fp8":
            # Hybrid MLA+NSA: 39.9x-47.9x attention speedup vs GQA-8 at 128K
            # Already ~8.8x smaller KV bytes (FP8 MLA) -> sparse read factor ~0.18 at 128K
            if seq_len <= 2048:
                return 0.55
            if seq_len <= 16384:
                return 0.25
            return 0.16
        raise ValueError(f"Unknown kv_mode: {kv_mode}")


# Grounded Rack Hardware Profiles
H100_SXM5_8X = RackHardwareSpec(
    name="8x_H100_SXM5",
    num_gpus=8,
    hbm_gb_per_gpu=80.0,
    hbm_bw_tb_s=3.35,
    bf16_tflops=989.0,
    fp8_tflops=1979.0,
    tc_eff=0.70,
    tdp_w=700.0,
    p_static_w=130.0,
    p_hbm_w=95.0,
    f_min_mhz=345.0,
    f_max_mhz=1980.0,
    v_min=0.72,
    v_max=1.10,
    rack_gpu_power_cap_w=4400.0,  # 550 W/GPU average cap (matches 8.8 kW / 16 GPUs in dvfs-energy-pareto)
    gpu_capex_usd=30000.0,
    cxl_dram_gb_per_rack=2048.0,
    cxl_bw_gb_s=256.0,
    nvme_raid0_bw_gb_s=56.0,
    nvme_write_bw_gb_s=42.0,
)

B200_SXM_8X = RackHardwareSpec(
    name="8x_B200_SXM",
    num_gpus=8,
    hbm_gb_per_gpu=192.0,
    hbm_bw_tb_s=8.00,
    bf16_tflops=2250.0,
    fp8_tflops=4500.0,
    tc_eff=0.70,
    tdp_w=1000.0,
    p_static_w=185.0,
    p_hbm_w=155.0,
    f_min_mhz=345.0,
    f_max_mhz=2100.0,
    v_min=0.70,
    v_max=1.08,
    rack_gpu_power_cap_w=6000.0,  # 750 W/GPU average cap (matches B200 power-constrained rack in dvfs-energy-pareto)
    gpu_capex_usd=42000.0,
    cxl_dram_gb_per_rack=4096.0,
    cxl_bw_gb_s=900.0,  # NVLink-C2C Grace-Blackwell
    nvme_raid0_bw_gb_s=56.0,
    nvme_write_bw_gb_s=42.0,
)

# Grounded Model Profiles
LLAMA_70B = ModelSpec(
    name="Llama-3.1-70B",
    total_params_b=70.0,
    active_params_b=70.0,
    num_layers=80,
    d_model=8192,
    num_q_heads=64,
    num_kv_heads=8,
    d_head=128,
    vocab_size=128256,
    is_moe=False,
    has_native_mla=False,
)

DEEPSEEK_671B_MOE = ModelSpec(
    name="DeepSeek-V3-671B-MoE",
    total_params_b=671.0,
    active_params_b=37.0,
    num_layers=61,
    d_model=7168,
    num_q_heads=128,
    num_kv_heads=8,  # baseline GQA-8 comparison point
    d_head=128,
    vocab_size=129280,
    is_moe=True,
    has_native_mla=True,
)

INTERCONNECT_BW_GB_S: Dict[str, float] = {
    "100g_eth": 11.0,   # Grounded in disaggregated-pd-routing (100 Gbps RoCEv2 effective)
    "400g_ib": 45.0,    # 400 Gbps InfiniBand effective
    "nvlink": 900.0,    # Intra-node NVLink
}


# ---------------------------------------------------------------------------
# Component Physics Primitives (grounded directly in constituent labs)
# ---------------------------------------------------------------------------

def eagle3_expected_accepted_tokens(alpha: float, tree_nodes: int) -> float:
    """
    Expected accepted tokens tau(alpha, N) for EAGLE-3 dynamic tree of size N
    (grounded in speculative-tree-medusa-eagle: B=1, N=64 -> ~5.0x; B=16, N=16 -> ~3.63x;
    B=64, N=4 -> ~2.26x at mid-alpha ~0.78).
    """
    if tree_nodes <= 0:
        return 1.0
    a = max(0.0, min(0.98, alpha))
    # Effective tree depth grows logarithmically with branching tree budget N
    eff_depth = min(8.0, 1.0 + 1.65 * math.log2(max(2, tree_nodes)))
    # Geometric chain + tree branching bonus calibrated to EAGLE-3 claim.json
    if abs(1.0 - a) < 1e-6:
        return 1.0 + eff_depth
    chain_tau = (1.0 - (a ** (eff_depth + 1.0))) / (1.0 - a)
    tree_bonus = 1.0 + 0.11 * math.log2(max(1, tree_nodes)) * a
    return min(1.0 + eff_depth, chain_tau * tree_bonus)


def eagle3_crossover_batch_size(tree_nodes: int, hw_name: str) -> float:
    """
    Verified H100/B200 batch crossover B*(N) from speculative-tree-medusa-eagle/claim.json.
    Above B*(N), verification enters compute-bound regime and large trees regress.
    """
    table_h100 = {0: 1e9, 4: 87.58, 8: 36.25, 16: 16.68, 32: 8.02, 64: 3.94}
    table_b200 = {0: 1e9, 4: 81.67, 8: 34.20, 16: 15.81, 32: 7.62, 64: 3.74}
    tbl = table_b200 if "B200" in hw_name else table_h100
    if tree_nodes in tbl:
        return tbl[tree_nodes]
    # Monotone interpolation ~ 320 / N
    return max(2.0, 300.0 / max(1, tree_nodes))


def sampling_latency_us(batch_size: int, fused_xgrammar: bool, spec_verify_nodes: int = 1) -> float:
    """
    Vocab sampling + XGrammar constrained-decoding latency per step (us),
    grounded in fused-topp-xgrammar/claim.json & COMPOSITION.md:
      - Unfused PyTorch Top-p + CPU XGrammar bitmask: ~13.0 us * 14x (CPU sync/bitmask) at B=1 -> ~180 us, scaling to ~950 us at B=64
      - Fused Top-p/XGrammar (SUBTILE=128 + 16-Bin Online Log-Hist + Pathway D): 4.46 us (B=1) to 8.43 us (B=64), 99.53% 1-pass!
    """
    b = max(1, batch_size)
    v_tokens = max(1, spec_verify_nodes)
    if fused_xgrammar:
        # 4.46 us @ B=1, 8.43 us @ B=64 (linear interpolation + tiny spec-verify cost)
        base_us = 4.46 + (8.43 - 4.46) * min(1.0, (b - 1.0) / 63.0)
        if b > 64:
            base_us += 0.08 * (b - 64)
        # Pathway D resolves 99.53% in 1 pass
        return base_us * (1.0 + 0.06 * math.log2(max(1, v_tokens)))
    else:
        # Unfused Top-p (13.0 -> 47.37 us) + unoptimized host-sync XGrammar mask & rejection rounds
        topp_us = 13.00 + (47.37 - 13.00) * min(1.0, (b - 1.0) / 63.0)
        xgrammar_host_us = 160.0 + 11.5 * b
        return (topp_us + xgrammar_host_us) * (1.0 + 0.25 * (v_tokens - 1))


def layerwise_pipelined_ttft_s(
    t_prefill_s: float,
    t_transfer_s: float,
    num_layers: int,
    pipelined: bool,
    t_setup_s: float = 0.0005,
) -> float:
    """
    Exact two-stage flow-shop makespan from disaggregated-pd-routing/kv_breakeven.py:
      - Pipelined: max(T_p, T_x) + (1 / N_L) * min(T_p, T_x) + t_setup
      - Blocking:  T_p + T_x + t_setup
    """
    if pipelined:
        return max(t_prefill_s, t_transfer_s) + (min(t_prefill_s, t_transfer_s) / num_layers) + t_setup_s
    return t_prefill_s + t_transfer_s + t_setup_s


def tiergate_admission_threshold(
    t_write_ms: float,
    t_read_ms: float,
    t_recompute_ms: float,
) -> float:
    """Exact TierGate-KV threshold p*_reuse = (T_write + T_read) / T_recompute."""
    if t_recompute_ms <= 1e-9:
        return 1.0
    return min(1.0, max(0.0, (t_write_ms + t_read_ms) / t_recompute_ms))


def compute_decode_step_breakdown(
    hw: RackHardwareSpec,
    model: ModelSpec,
    tp_gpus: int,
    batch_size: int,
    avg_seq_len: int,
    weight_precision: str,
    kv_mode: str,
    freq_mhz: float,
    spec_tree_nodes: int = 0,
    fused_sampling: bool = False,
    tier_stall_ms: float = 0.0,
) -> Tuple[Dict[str, float], float, float]:
    """
    Decomposes a single decode step (on a `tp_gpus`-GPU replica) into 5 physical stages:
      1. `weight_compute_ms`: Weight HBM read vs. active Tensor Core GEMM compute
      2. `kv_attn_ms`: KV-cache HBM streaming + attention FLOPs
      3. `sampling_ms`: Vocab Top-p + XGrammar constrained decoding
      4. `tier_net_ms`: KV tiering stall / TP AllReduce comm
      5. `launch_sync_ms`: Kernel launch & CUDA-graph / sync overhead

    Returns: (stage_times_ms_dict, step_power_per_gpu_w, arithmetic_intensity)
    """
    b = max(1, batch_size)
    # Effective verification tokens per sequence: 1 (AR) or (1 + verify_width) for SpecDec
    verify_tokens_per_seq = 1 + spec_tree_nodes
    eff_tokens = b * verify_tokens_per_seq

    # Per-GPU weight bytes & GEMM FLOPs
    w_bytes_gpu = model.active_weight_bytes_per_step(weight_precision) / tp_gpus
    gemm_flops_gpu = (2.0 * model.active_params_b * 1e9 * eff_tokens) / tp_gpus

    # Add lightweight EAGLE-3 draft head cost (~1.8% of target active params per draft step)
    if spec_tree_nodes > 0:
        draft_steps = max(1, int(round(math.log2(max(2, spec_tree_nodes)))))
        w_bytes_gpu += (0.018 * model.active_weight_bytes_per_step(weight_precision) * draft_steps) / tp_gpus
        gemm_flops_gpu += (0.018 * 2.0 * model.active_params_b * 1e9 * b * draft_steps) / tp_gpus

    hbm_bw_b_s = hw.hbm_bw_tb_s * 1e12
    eff_flops_s = hw.eff_tflops(weight_precision, freq_mhz) * 1e12

    t_w_mem_ms = (w_bytes_gpu / hbm_bw_b_s) * 1e3
    t_w_comp_ms = (gemm_flops_gpu / eff_flops_s) * 1e3
    weight_compute_ms = max(t_w_mem_ms, t_w_comp_ms)

    # KV-cache attention HBM read & attention FLOPs
    kv_bytes_seq = model.kv_bytes_per_token(kv_mode) * avg_seq_len * model.kv_decode_bw_fraction(kv_mode, avg_seq_len)
    kv_bytes_gpu = (kv_bytes_seq * b) / tp_gpus
    # Attention FLOPs: 4 * L_layers * d_model * seq_len * eff_tokens (scaled by sparse fraction)
    attn_flops_gpu = (
        4.0 * model.num_layers * model.d_model * avg_seq_len * eff_tokens
        * model.kv_decode_bw_fraction(kv_mode, avg_seq_len)
    ) / tp_gpus
    t_kv_mem_ms = (kv_bytes_gpu / hbm_bw_b_s) * 1e3
    t_kv_comp_ms = (attn_flops_gpu / eff_flops_s) * 1e3
    kv_attn_ms = max(t_kv_mem_ms, t_kv_comp_ms)

    # Sampling + XGrammar
    sampling_ms = sampling_latency_us(b, fused_sampling, verify_tokens_per_seq) * 1e-3

    # TP AllReduce (NVLink) + any exposed KV tiering stall
    allreduce_ms = (0.012 * model.num_layers * (1.0 - 1.0 / tp_gpus)) if tp_gpus > 1 else 0.0
    tier_net_ms = allreduce_ms + tier_stall_ms

    # Kernel launch / sync overhead (reduced with fused CUDA graphs / sub-MPK)
    launch_sync_ms = 0.22 if fused_sampling else 0.65

    total_bytes = w_bytes_gpu + kv_bytes_gpu
    total_flops = gemm_flops_gpu + attn_flops_gpu
    ai = total_flops / max(1.0, total_bytes)

    # SM activity scales with compute-to-roofline ratio (memory-bound decode draws ~0.42-0.60 SM activity)
    i_ridge = hw.ridge_intensity(weight_precision)
    sm_activity = min(1.0, 0.42 + 0.58 * min(1.0, ai / max(1.0, i_ridge)))
    p_gpu_w = hw.gpu_power_w(freq_mhz, sm_activity=sm_activity)

    stages = {
        "weight_compute_ms": weight_compute_ms,
        "kv_attn_ms": kv_attn_ms,
        "sampling_ms": sampling_ms,
        "tier_net_ms": tier_net_ms,
        "launch_sync_ms": launch_sync_ms,
    }
    return stages, p_gpu_w, ai


def compute_prefill_time_and_power(
    hw: RackHardwareSpec,
    model: ModelSpec,
    tp_gpus: int,
    prompt_tokens: int,
    weight_precision: str,
    kv_mode: str,
    freq_mhz: float,
) -> Tuple[float, float]:
    """
    Computes prefill compute time (seconds) and per-GPU power (W) for a prompt of length
    `prompt_tokens` on `tp_gpus` GPUs.
    Includes linear projection FLOPs + O(L^2) attention FLOPs (reduced by NSA when enabled).
    """
    l_in = max(1, prompt_tokens)
    gemm_flops_gpu = (2.0 * model.active_params_b * 1e9 * l_in) / tp_gpus
    # Causal attention FLOPs: 2 * L_layers * d_model * L_in^2
    sparse_attn_factor = 0.22 if (kv_mode == "mla_nsa_fp8" and l_in >= 16384) else 1.0
    attn_flops_gpu = (2.0 * model.num_layers * model.d_model * (l_in * l_in) * sparse_attn_factor) / tp_gpus
    total_flops_gpu = gemm_flops_gpu + attn_flops_gpu

    w_bytes_gpu = model.active_weight_bytes_per_step(weight_precision) / tp_gpus
    eff_flops_s = hw.eff_tflops(weight_precision, freq_mhz) * 1e12
    hbm_bw_b_s = hw.hbm_bw_tb_s * 1e12

    t_comp_s = total_flops_gpu / eff_flops_s
    t_mem_s = w_bytes_gpu / hbm_bw_b_s
    allreduce_s = (0.000018 * model.num_layers * (1.0 - 1.0 / tp_gpus)) if tp_gpus > 1 else 0.0
    t_prefill_s = max(t_comp_s, t_mem_s) + allreduce_s

    ai = total_flops_gpu / max(1.0, w_bytes_gpu)
    sm_activity = min(1.0, 0.55 + 0.45 * min(1.0, ai / max(1.0, hw.ridge_intensity(weight_precision))))
    p_gpu_w = hw.gpu_power_w(freq_mhz, sm_activity=sm_activity)
    return t_prefill_s, p_gpu_w
