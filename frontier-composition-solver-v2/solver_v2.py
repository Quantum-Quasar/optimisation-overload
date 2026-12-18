"""Formal Continuous-Discrete MINLP Composition Solver v2 (StackCSP-MINLP-v2).

Extends `composition-conflict-solver/solver.py` (StackCSP-Pareto, Waves 1-14,
Stacks 1-14, C1-C18) to Waves 15-23 (100+ verified labs), adding:
  - 10 new formal Collision Guardrails: C19-C28 (total 28 guardrails: C1-C28).
  - 8 new verified multiplicative stacks: Stacks 15-22.
  - 6 concrete 2027+ hardware tiers:
      1. Tier 1: Edge / Robotics (Orin/Workstation AVX-512, 200 Hz VLA + 4DGS + Duplex)
      2. Tier 2: 1x B200 (1x NVIDIA B200-SXM 180 GB, 512 TMEM cols, 1 kW TDP)
      3. Tier 3: 8x B200 / HBM4-PIM (8x B200/Rubin HBM4-PIM + CXL 3.1 Fabric)
      4. Tier 4: NVL72 Rack 120kW Liquid (72x B200 Direct-to-Chip Liquid, 120 kW cap)
      5. Tier 5: 16K x B200 / OCS Cluster (16,384x B200 + ShadowOCS Photonic Fabric)
      6. Tier 6: Geo-WAN Byzantine (8x 256 H100/B200 over 10G WAN, f=2/8 Byzantine)
  - Continuous-Discrete MINLP Co-Optimization:
      Outer Branch-and-Bound over discrete technique categories with monotone
      C1-C28 hypergraph cuts, suffix resource bounds, and MINLP optimistic
      Pareto dominance pruning, paired with an exact cyclic coordinate-descent
      + golden-section inner solver over continuous parameters:
        u = (dvfs_freq in [0.65, 1.00], staleness_tau in [0.0, 8.0],
             batch_ratio in [0.10, 1.00]).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple
import math


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

STAGES = (
    "compute_gemm",
    "attn_kv",
    "launch_sync",
    "sampling_spec",
    "comm_network",
    "offload_io",
    "opt_conv",
)

# Fixed-parameter discrete-only baseline vector u_fixed in U
FIXED_CONTINUOUS_PARAMS = (1.0, 2.0, 0.5)

# Continuous search box bounds
DVFS_BOUNDS = (0.65, 1.00)
TAU_BOUNDS = (0.0, 8.0)
BATCH_RATIO_BOUNDS = (0.10, 1.00)

# Maximum continuous gain coefficients across all tiers (for exact B&B upper bounds)
MAX_TAU_GAIN = 0.24
MAX_BATCH_GAIN = 0.20
MAX_BATCH_COST_CUT = 0.14


@dataclass(frozen=True)
class ContinuousParams:
    """Continuous control vector u = (dvfs_freq, staleness_tau, batch_ratio)."""
    dvfs_freq: float       # Normalized GPU/SoC clock ratio f in [0.65, 1.00]
    staleness_tau: float   # Async staleness / prefetch / overlap horizon tau in [0.0, 8.0]
    batch_ratio: float     # PD split / PIM dispatch / micro-batch stagger ratio r in [0.10, 1.00]


@dataclass(frozen=True)
class TechniqueV2:
    """Single discrete optimization technique grounded in Waves 1-23 verified labs."""
    id: str
    name: str
    lab: str
    category: str
    supported_tiers: FrozenSet[str]
    stage_speedups: Dict[str, float]
    memory_factor: float = 1.0
    extra_hbm_gb: float = 0.0
    regs_per_thread: int = 0
    smem_kb: float = 0.0
    tmem_cols: int = 0                  # Blackwell SM100 TMEM columns/CTA (cap 512, opt <=256)
    power_factor: float = 1.0
    cost_factor: float = 1.0
    ettr_factor: float = 1.0
    accuracy_score: float = 1.0
    slo_score: float = 1.0
    comm_reduction: float = 1.0
    # Continuous coupling parameters (how this technique interacts with u)
    preferred_tau: Optional[float] = None
    preferred_batch_ratio: Optional[float] = None
    tau_gain_bonus: float = 0.0
    batch_gain_bonus: float = 0.0
    tags: FrozenSet[str] = field(default_factory=frozenset)
    is_baseline: bool = False
    is_hazardous: bool = False


@dataclass(frozen=True)
class HardwareTierV2:
    """Concrete 2027+ hardware & workload deployment tier."""
    id: str
    name: str
    hardware_spec: str
    workload_type: str                  # "inference" | "training" | "embodied"
    num_devices: int
    base_throughput: float
    base_hbm_gb: float
    hbm_cap_gb: float
    reg_cap: int
    smem_cap_kb: float
    tmem_col_cap: int                   # 512 on Blackwell SM100, 0 on non-Blackwell
    base_power_w: float
    power_cap_w: float
    base_cost_per_hr: float
    batch_size: int
    context_len: int
    wan_bw_gbps: float
    has_12sigma_outliers: bool
    diurnal_swing: bool
    grammar_constrained: bool
    ood_shift: bool
    byzantine_workers: int
    liquid_cooled_kw_cap: float
    accuracy_floor: float
    slo_floor: float
    # Continuous physics parameters for this tier
    compute_sensitivity: float          # alpha_comp in (0, 1] for DVFS T(f) = (1-a) + a*f
    base_tau_target: float              # Default optimal staleness/overlap target
    base_batch_ratio_target: float      # Default optimal batch/PD/PIM ratio target
    tau_gain: float                     # Max throughput gain from optimal tau
    batch_gain: float                   # Max throughput gain from optimal batch_ratio
    batch_cost_cut: float               # Max cost multiplier cut from optimal batch_ratio
    stage_weights: Dict[str, float]
    active_categories: Tuple[str, ...]


@dataclass(frozen=True)
class GuardrailViolation:
    """Record of a single C1-C28 guardrail or hardware/quality cap violation."""
    guardrail_id: str
    severity: str
    mechanism: str


@dataclass(frozen=True)
class StackMetricsV2:
    """Evaluated multi-objective metrics for a (discrete stack S, continuous u) pair."""
    stack_ids: Tuple[str, ...]
    tier_id: str
    continuous_params: ContinuousParams
    profile: str
    throughput: float                   # Higher is better
    cost_per_1m_tok: float              # Lower is better
    joules_per_tok: float               # Lower is better
    amdahl_speedup: float
    naive_product_speedup: float
    hbm_gb: float
    regs_per_thread: int
    smem_kb: float
    tmem_cols: int
    power_w: float
    accuracy_score: float
    slo_score: float
    ettr: float
    violations: Tuple[GuardrailViolation, ...]

    @property
    def is_feasible(self) -> bool:
        return len(self.violations) == 0


@dataclass
class SolveReportV2:
    """Summary of a StackCSP-MINLP-v2 solver run on one hardware tier."""
    tier_id: str
    tier_name: str
    pareto_frontier: List[StackMetricsV2]
    discrete_only_frontier: List[StackMetricsV2]
    total_search_space: int
    nodes_visited: int
    pruned_conflict: int
    pruned_resource: int
    pruned_dominance: int
    feasible_discrete_count: int
    greedy_top1: StackMetricsV2
    minlp_strictly_dominates_discrete: bool


# ---------------------------------------------------------------------------
# 6 Concrete Hardware Tiers (2027+ Frontier Matrix)
# ---------------------------------------------------------------------------

HARDWARE_TIERS_V2: Dict[str, HardwareTierV2] = {
    "tier1_edge_robotics": HardwareTierV2(
        id="tier1_edge_robotics",
        name="Tier 1: Edge / Robotics (200 Hz VLA + 4DGS + Duplex)",
        hardware_spec="Edge Orin/Workstation AVX-512 (64 GB RAM, 48 KiB L1d, 200 Hz 5 ms SLA)",
        workload_type="embodied",
        num_devices=1,
        base_throughput=24.0,
        base_hbm_gb=26.0,
        hbm_cap_gb=64.0,
        reg_cap=256,
        smem_cap_kb=48.0,
        tmem_col_cap=0,
        base_power_w=260.0,
        power_cap_w=320.0,
        base_cost_per_hr=0.90,
        batch_size=2,
        context_len=8192,
        wan_bw_gbps=10.0,
        has_12sigma_outliers=True,
        diurnal_swing=False,
        grammar_constrained=True,
        ood_shift=True,
        byzantine_workers=0,
        liquid_cooled_kw_cap=0.35,
        accuracy_floor=0.96,
        slo_floor=0.95,
        compute_sensitivity=0.52,
        base_tau_target=3.4,            # AsyncRTC-FlowVLA predictive horizon / latency hiding
        base_batch_ratio_target=0.32,   # Low-latency robotics micro-chunk ratio
        tau_gain=0.16,
        batch_gain=0.14,
        batch_cost_cut=0.09,
        stage_weights={
            "compute_gemm": 0.42,
            "attn_kv": 0.22,
            "launch_sync": 0.08,
            "sampling_spec": 0.10,
            "comm_network": 0.02,
            "offload_io": 0.16,
            "opt_conv": 0.00,
        },
        active_categories=(
            "gemm_kernel",
            "attention_kv",
            "precision_quant",
            "sampling_spec",
            "embodied_multimodal",
            "energy_power",
        ),
    ),
    "tier2_single_b200": HardwareTierV2(
        id="tier2_single_b200",
        name="Tier 2: 1x B200-SXM (180 GB HBM3e, 512 TMEM Cols)",
        hardware_spec="1x NVIDIA B200-SXM (180 GB HBM3e, 512 TMEM cols/CTA, 228 KB SMEM, 1000 W)",
        workload_type="inference",
        num_devices=1,
        base_throughput=240.0,
        base_hbm_gb=132.0,
        hbm_cap_gb=180.0,
        reg_cap=240,
        smem_cap_kb=228.0,
        tmem_col_cap=512,
        base_power_w=920.0,
        power_cap_w=1000.0,
        base_cost_per_hr=6.00,
        batch_size=16,
        context_len=65536,
        wan_bw_gbps=400.0,
        has_12sigma_outliers=True,
        diurnal_swing=False,
        grammar_constrained=True,
        ood_shift=True,
        byzantine_workers=0,
        liquid_cooled_kw_cap=1.0,
        accuracy_floor=0.97,
        slo_floor=0.95,
        compute_sensitivity=0.46,
        base_tau_target=3.8,            # Speculative / Diffusion-AR block lookahead
        base_batch_ratio_target=0.76,   # Ragged CUDA-graph bucket fill ratio
        tau_gain=0.18,
        batch_gain=0.16,
        batch_cost_cut=0.10,
        stage_weights={
            "compute_gemm": 0.34,
            "attn_kv": 0.30,
            "launch_sync": 0.12,
            "sampling_spec": 0.14,
            "comm_network": 0.02,
            "offload_io": 0.08,
            "opt_conv": 0.00,
        },
        active_categories=(
            "gemm_kernel",
            "attention_kv",
            "precision_quant",
            "sampling_spec",
            "compiler_paging",
            "energy_power",
        ),
    ),
    "tier3_rack_8xb200_pim": HardwareTierV2(
        id="tier3_rack_8xb200_pim",
        name="Tier 3: 8x B200 / HBM4-PIM + CXL 3.1 Fabric",
        hardware_spec="8x B200/Rubin HBM4-PIM (180 GB/GPU + CXL 3.1 128 GB/s pool, 7.6 kW cap)",
        workload_type="inference",
        num_devices=8,
        base_throughput=1650.0,
        base_hbm_gb=158.0,
        hbm_cap_gb=180.0,
        reg_cap=240,
        smem_cap_kb=228.0,
        tmem_col_cap=512,
        base_power_w=7100.0,
        power_cap_w=7600.0,
        base_cost_per_hr=52.0,
        batch_size=32,                  # Large-batch serving: triggers C22 if naive PIM!
        context_len=131072,
        wan_bw_gbps=400.0,
        has_12sigma_outliers=True,
        diurnal_swing=True,
        grammar_constrained=True,
        ood_shift=True,
        byzantine_workers=0,
        liquid_cooled_kw_cap=7.6,
        accuracy_floor=0.97,
        slo_floor=0.95,
        compute_sensitivity=0.42,
        base_tau_target=4.5,            # CXL 3.1 hazard prefetch horizon (rho <= 0.72)
        base_batch_ratio_target=0.72,   # Hybrid PIM-decode vs GPU-prefill dispatch ratio
        tau_gain=0.19,
        batch_gain=0.17,
        batch_cost_cut=0.12,
        stage_weights={
            "compute_gemm": 0.28,
            "attn_kv": 0.30,
            "launch_sync": 0.06,
            "sampling_spec": 0.10,
            "comm_network": 0.10,
            "offload_io": 0.16,
            "opt_conv": 0.00,
        },
        active_categories=(
            "gemm_kernel",
            "attention_kv",
            "pim_cxl_fabric",
            "sampling_spec",
            "agentic_cascade",
            "energy_power",
        ),
    ),
    "tier4_nvl72_liquid_120kw": HardwareTierV2(
        id="tier4_nvl72_liquid_120kw",
        name="Tier 4: NVL72 Rack 120kW Direct-to-Chip Liquid",
        hardware_spec="72x B200 NVL72 (NVLink-5 1.8 TB/s, 120 kW hard breaker, 85C PROCHOT, ZNS)",
        workload_type="inference",
        num_devices=72,
        base_throughput=14200.0,
        base_hbm_gb=152.0,
        hbm_cap_gb=180.0,
        reg_cap=240,
        smem_cap_kb=228.0,
        tmem_col_cap=512,
        base_power_w=116000.0,          # 116 kW baseline (close to 120 kW hard breaker!)
        power_cap_w=120000.0,           # 120 kW hard breaker cap (C25)
        base_cost_per_hr=432.0,
        batch_size=64,
        context_len=1048576,            # 1M-token context (triggers C28 if static zig-zag)
        wan_bw_gbps=800.0,
        has_12sigma_outliers=True,
        diurnal_swing=True,
        grammar_constrained=False,
        ood_shift=True,
        byzantine_workers=0,
        liquid_cooled_kw_cap=120.0,
        accuracy_floor=0.98,
        slo_floor=0.95,
        compute_sensitivity=0.55,
        base_tau_target=4.2,            # IBGDA/TEE double-buffered crypto-comm pipeline depth
        base_batch_ratio_target=0.68,   # Tray-aligned G=6 micro-batch stagger / PD ratio
        tau_gain=0.17,
        batch_gain=0.18,
        batch_cost_cut=0.11,
        stage_weights={
            "compute_gemm": 0.28,
            "attn_kv": 0.24,
            "launch_sync": 0.05,
            "sampling_spec": 0.05,
            "comm_network": 0.24,
            "offload_io": 0.14,
            "opt_conv": 0.00,
        },
        active_categories=(
            "gemm_kernel",
            "scientific_longctx",
            "rdma_tee_fabric",
            "storage_zns_ckpt",
            "thermal_cooling",
        ),
    ),
    "tier5_cluster_16k_ocs": HardwareTierV2(
        id="tier5_cluster_16k_ocs",
        name="Tier 5: 16K x B200 / Photonic OCS Cluster",
        hardware_spec="16,384x B200-SXM (ShadowOCS Photonic Fabric, 16 MW cap, FP4+SOAP-T24)",
        workload_type="training",
        num_devices=16384,
        base_throughput=560000.0,
        base_hbm_gb=158.0,
        hbm_cap_gb=180.0,
        reg_cap=240,
        smem_cap_kb=228.0,
        tmem_col_cap=512,
        base_power_w=15.1e6,
        power_cap_w=16.0e6,
        base_cost_per_hr=98304.0,
        batch_size=2048,
        context_len=131072,
        wan_bw_gbps=800.0,
        has_12sigma_outliers=True,
        diurnal_swing=False,
        grammar_constrained=False,
        ood_shift=True,
        byzantine_workers=0,
        liquid_cooled_kw_cap=16000.0,
        accuracy_floor=0.98,
        slo_floor=0.92,
        compute_sensitivity=0.72,
        base_tau_target=5.6,            # Async RLVR staleness tau in [4, 8]
        base_batch_ratio_target=0.82,   # Micro-batch / Spot-MDP active replica ratio
        tau_gain=0.22,
        batch_gain=0.16,
        batch_cost_cut=0.13,
        stage_weights={
            "compute_gemm": 0.30,
            "attn_kv": 0.12,
            "launch_sync": 0.02,
            "sampling_spec": 0.00,
            "comm_network": 0.24,
            "offload_io": 0.12,
            "opt_conv": 0.20,
        },
        active_categories=(
            "precision_quant",
            "training_opt",
            "posttrain_align",
            "photonic_comms",
            "storage_zns_ckpt",
            "reliability_sdc",
        ),
    ),
    "tier6_geowan_byzantine": HardwareTierV2(
        id="tier6_geowan_byzantine",
        name="Tier 6: Geo-WAN Byzantine (8x 256 GPUs, 10G WAN, f=2/8)",
        hardware_spec="8x 256 H100/B200 (2,048 GPUs) over 10G WAN, 15% disconnects, f=2/8 Byzantine",
        workload_type="training",
        num_devices=2048,
        base_throughput=38000.0,
        base_hbm_gb=142.0,
        hbm_cap_gb=180.0,
        reg_cap=168,
        smem_cap_kb=228.0,
        tmem_col_cap=0,
        base_power_w=1.42e6,
        power_cap_w=1.55e6,
        base_cost_per_hr=8192.0,
        batch_size=1024,
        context_len=65536,
        wan_bw_gbps=10.0,
        has_12sigma_outliers=True,
        diurnal_swing=False,
        grammar_constrained=False,
        ood_shift=True,
        byzantine_workers=2,            # f=2/8 100x sign-flip Byzantine workers (C28)
        liquid_cooled_kw_cap=1550.0,
        accuracy_floor=0.97,
        slo_floor=0.90,
        compute_sensitivity=0.60,
        base_tau_target=3.0,            # Byzantine DiLoCo staggered streaming tau in [1, 4]
        base_batch_ratio_target=0.66,   # Curriculum bandit real-data anchor & local-step ratio
        tau_gain=0.20,
        batch_gain=0.15,
        batch_cost_cut=0.12,
        stage_weights={
            "compute_gemm": 0.14,
            "attn_kv": 0.06,
            "launch_sync": 0.01,
            "sampling_spec": 0.00,
            "comm_network": 0.56,
            "offload_io": 0.08,
            "opt_conv": 0.15,
        },
        active_categories=(
            "precision_quant",
            "training_opt",
            "wan_byzantine_comms",
            "curriculum_scaling",
            "storage_zns_ckpt",
            "reliability_sdc",
        ),
    ),
}

ALL_TIERS_V2 = frozenset(HARDWARE_TIERS_V2.keys())
INFER_TIERS_V2 = frozenset({
    "tier1_edge_robotics",
    "tier2_single_b200",
    "tier3_rack_8xb200_pim",
    "tier4_nvl72_liquid_120kw",
})
TRAIN_TIERS_V2 = frozenset({"tier5_cluster_16k_ocs", "tier6_geowan_byzantine"})
B200_TIERS_V2 = frozenset({
    "tier2_single_b200",
    "tier3_rack_8xb200_pim",
    "tier4_nvl72_liquid_120kw",
    "tier5_cluster_16k_ocs",
})


# ---------------------------------------------------------------------------
# Verified Waves 1-23 Technique Catalog
# ---------------------------------------------------------------------------

def _build_techniques_v2() -> Dict[str, TechniqueV2]:
    items: List[TechniqueV2] = [
        # --- 1. GEMM & Kernel Execution (C1, C5, C6, C17, C19) ---
        TechniqueV2(
            id="gemm_baseline",
            name="Baseline Eager / cuBLAS GEMM",
            lab="mpk-megakernel-sched",
            category="gemm_kernel",
            supported_tiers=INFER_TIERS_V2,
            stage_speedups={"compute_gemm": 1.0, "launch_sync": 1.0},
            regs_per_thread=96,
            smem_kb=64.0,
            tmem_cols=0,
            is_baseline=True,
        ),
        TechniqueV2(
            id="tmac_lut_gemv",
            name="T-MAC SIMD LUT GEMV (1.58-bit, B<=3)",
            lab="tmac-lut-gemv-kernel",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier3_rack_8xb200_pim"}),
            stage_speedups={"compute_gemm": 5.82, "launch_sync": 1.15},
            memory_factor=0.34,
            smem_kb=32.0,
            power_factor=0.82,
            tags=frozenset({"tmac_lut"}),
        ),
        TechniqueV2(
            id="gemmini_ws_subarray",
            name="Adaptive WS Sub-Arrays + XOR-Swizzle + FWHT",
            lab="gemmini-subarray-dequant",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier1_edge_robotics"}),
            stage_speedups={"compute_gemm": 3.62, "launch_sync": 1.10},
            memory_factor=0.40,
            smem_kb=24.0,
            power_factor=0.68,
            tags=frozenset({"ws_subarray", "has_fwht"}),
        ),
        TechniqueV2(
            id="gemmini_ksplit_os",
            name="Gemmini K-Split OS (Collides C5 at B/T>=2)",
            lab="gemmini-subarray-dequant",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier1_edge_robotics"}),
            stage_speedups={"compute_gemm": 6.40, "launch_sync": 1.10},
            memory_factor=0.40,
            smem_kb=24.0,
            tags=frozenset({"ksplit_os"}),
            is_hazardous=True,
        ),
        TechniqueV2(
            id="tmem_megafuse_b200",
            name="TMEM-MegaFuse (256 TMEM cols, <=128 regs, AdaGrid) + SpillFree-DP",
            lab="blackwell-tmem-megakernel",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier2_single_b200", "tier3_rack_8xb200_pim", "tier4_nvl72_liquid_120kw"}),
            stage_speedups={"compute_gemm": 2.71, "launch_sync": 4.20},
            regs_per_thread=128,
            smem_kb=192.0,
            tmem_cols=256,              # Exact 2 CTAs/SM sweet spot (<=512 cap)
            power_factor=0.94,
            preferred_batch_ratio=0.78,
            tags=frozenset({"tmem_megafuse", "adagrid"}),
        ),
        TechniqueV2(
            id="adastage_pingpong_fa3",
            name="AdaStage-PingPong (S<=4) + L2-WaveSwizzle + setmaxnreg(40,232)",
            lab="cuda-persistent-warp-spec",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier2_single_b200", "tier3_rack_8xb200_pim", "tier4_nvl72_liquid_120kw"}),
            stage_speedups={"compute_gemm": 2.45, "launch_sync": 2.40},
            regs_per_thread=152,
            smem_kb=208.0,
            tmem_cols=128,
            power_factor=0.96,
            tags=frozenset({"adastage_safe", "has_setmaxnreg"}),
        ),
        TechniqueV2(
            id="tmem_overflow_768",
            name="Triple-Buffered 768-Col TMEM + Unpartitioned XGrammar Epilogue (C19)",
            lab="blackwell-tmem-megakernel",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier2_single_b200", "tier3_rack_8xb200_pim", "tier4_nvl72_liquid_120kw"}),
            stage_speedups={"compute_gemm": 4.50, "launch_sync": 5.50},  # Greedy bait
            regs_per_thread=272,        # Trips C1 & C19 (10.03x overflow / 3.88x epilogue)
            smem_kb=216.0,
            tmem_cols=768,              # >512 TMEM column overflow (C19)
            tags=frozenset({"tmem_overflow_gt512", "unpart_xgrammar_epilogue"}),
            is_hazardous=True,
        ),

        # --- 2. Attention & KV Cache (C3, C11, C13, C26) ---
        TechniqueV2(
            id="attn_baseline_gqa8",
            name="Baseline GQA-8 FP16 FlashAttention-2",
            lab="mla-nsa-attention-lab",
            category="attention_kv",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"attn_kv": 1.0},
            memory_factor=1.0,
            is_baseline=True,
        ),
        TechniqueV2(
            id="tc_rope_multipole_sub1k",
            name="TC-RoPE-Multipole (64x64 Block-Fused, L*=819, 100% NIAH)",
            lab="sub-1k-exact-sparse-attn",
            category="attention_kv",
            supported_tiers=frozenset({"tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"attn_kv": 6.40},
            memory_factor=0.30,
            power_factor=0.90,
            accuracy_score=0.999,
            tags=frozenset({"tc_rope_multipole", "decoupled_rope"}),
        ),
        TechniqueV2(
            id="spectralgate_ttt_hybrid",
            name="SpectralGate-TTT-MLP (b=64, O(1) State, 1.00 Outlier Recall) + MLA",
            lab="test-time-training-ttt-layers",
            category="attention_kv",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"attn_kv": 5.20},
            memory_factor=0.18,         # 36x state cut at long context
            power_factor=0.86,
            accuracy_score=0.992,
            tags=frozenset({"spectralgate_ttt", "kivi_quest"}),
        ),
        TechniqueV2(
            id="kivi2b_quest",
            name="KIVI-2b + Quest (G=P=32, 5.71x KV, 1.00 NIAH)",
            lab="kv-eviction-quant-lab",
            category="attention_kv",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200"}),
            stage_speedups={"attn_kv": 3.85},
            memory_factor=0.175,
            power_factor=0.91,
            accuracy_score=0.992,
            tags=frozenset({"kivi_quest"}),
        ),
        TechniqueV2(
            id="full_bidir_diff_nokv",
            name="Full-Bidirectional Diffusion Without Prefix KV + Unclipped TTT (C26)",
            lab="diffusion-llm-parallel-decode",
            category="attention_kv",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"attn_kv": 8.50},  # Greedy bait
            memory_factor=0.20,
            accuracy_score=0.175,       # 17.5% carry-chain + 0.000 unclipped TTT collapse
            slo_score=0.05,             # 154x-1653x FLOP blowup (C26)
            tags=frozenset({"full_bidir_nokv", "unclipped_ttt_eta"}),
            is_hazardous=True,
        ),

        # --- 3. Precision & Quantization (C2, C9, C17, C22) ---
        TechniqueV2(
            id="prec_bf16_baseline",
            name="BF16 / FP16 Baseline Precision",
            lab="fp8-fp4-microscaling-formats",
            category="precision_quant",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier5_cluster_16k_ocs", "tier6_geowan_byzantine"}),
            stage_speedups={"compute_gemm": 1.0},
            memory_factor=1.0,
            is_baseline=True,
        ),
        TechniqueV2(
            id="splitplane_fp6_hadint3",
            name="SplitPlane-BitPack FP6-E3M2 / Had-INT3 + RooflineRD-Selector",
            lab="fp6-int3-weight-dequant-lut",
            category="precision_quant",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200"}),
            stage_speedups={"compute_gemm": 2.18},
            memory_factor=0.46,
            power_factor=0.86,
            accuracy_score=0.995,       # 29.06 dB SQNR on +-12sigma
            tags=frozenset({"splitplane_fp6", "has_fwht"}),
        ),
        TechniqueV2(
            id="dynabias_hyscale_fp4",
            name="DynaBias-HyScale-FP4 (UE4M3/UE5M2, 0.0% Bwd UF) + Dual-Had + VO-SR",
            lab="fp4-hybrid-bwd-quant",
            category="precision_quant",
            supported_tiers=frozenset({"tier2_single_b200", "tier5_cluster_16k_ocs", "tier6_geowan_byzantine"}),
            stage_speedups={"compute_gemm": 2.48},
            memory_factor=0.54,
            power_factor=0.87,
            accuracy_score=0.999,       # -0.12%..-0.29% vs BF16, 0.00% underflow
            tags=frozenset({"dynabias_fp4", "has_fwht"}),
        ),
        TechniqueV2(
            id="mxfp4_had32_safe",
            name="MXFP4 2D Block-32x32 + Dual-Axis Hadamard + Bwd-SR",
            lab="mxfp4-hadamard-training",
            category="precision_quant",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier5_cluster_16k_ocs", "tier6_geowan_byzantine"}),
            stage_speedups={"compute_gemm": 2.15},
            memory_factor=0.55,
            power_factor=0.84,
            accuracy_score=0.995,
            tags=frozenset({"mxfp4_had32", "has_fwht"}),
        ),
        TechniqueV2(
            id="curvetq_zero_rot",
            name="Zero-Rotation CurveTQ-LDL / Naive Uniform INT3 (C2)",
            lab="trellis-rate-distortion",
            category="precision_quant",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200"}),
            stage_speedups={"compute_gemm": 3.10},  # Greedy bait
            memory_factor=0.42,
            accuracy_score=0.58,        # 25.1x MSE blowup / 6.70 dB INT3 collapse (C2)
            tags=frozenset({"curvetq_no_rot"}),
            is_hazardous=True,
        ),
        TechniqueV2(
            id="nvfp4_raw_grads",
            name="Uniform E4M3 / Naive Loss-Scaled FP4 Bwd Grads (42.6% UF, C9)",
            lab="fp4-hybrid-bwd-quant",
            category="precision_quant",
            supported_tiers=TRAIN_TIERS_V2,
            stage_speedups={"compute_gemm": 2.90},  # Greedy bait
            memory_factor=0.48,
            accuracy_score=0.60,        # 42.63% block-scale underflow (C9)
            tags=frozenset({"raw_fp4_grads"}),
            is_hazardous=True,
        ),

        # --- 4. Sampling, Speculative Decoding & Diffusion-AR (C12, C18, C26) ---
        TechniqueV2(
            id="samp_baseline_ar",
            name="Baseline Autoregressive Sampling",
            lab="fused-topp-xgrammar",
            category="sampling_spec",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"sampling_spec": 1.0},
            is_baseline=True,
        ),
        TechniqueV2(
            id="entropymorph_specbandit",
            name="EntropyMorph-SpecTree + SpecBandit-Router (5.40x, TVD<=1.8e-16)",
            lab="causal-speculative-verification-tree",
            category="sampling_spec",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"sampling_spec": 5.10, "compute_gemm": 1.24},
            extra_hbm_gb=1.6,
            power_factor=1.01,
            accuracy_score=1.0,
            tags=frozenset({"entropymorph_spectree", "specdec_active"}),
        ),
        TechniqueV2(
            id="hybrid_diffar_kvblock",
            name="Hybrid-DiffAR (KVBlock-ConfDiff + MI-Gated AR/EAGLE Handoff)",
            lab="diffusion-llm-parallel-decode",
            category="sampling_spec",
            supported_tiers=frozenset({"tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"sampling_spec": 4.85, "compute_gemm": 1.28},
            extra_hbm_gb=1.2,
            power_factor=0.97,
            accuracy_score=1.0,
            preferred_tau=4.0,
            tags=frozenset({"hybrid_diffar", "specdec_active"}),
        ),
        TechniqueV2(
            id="exactsync_speckv",
            name="ExactSync-SpecKV + BitPlane-DualView KV (TVD 2.4e-16, -54% KV BW)",
            lab="speculative-kv-compress-coopt",
            category="sampling_spec",
            supported_tiers=frozenset({"tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"sampling_spec": 4.40, "attn_kv": 1.38},
            memory_factor=0.82,
            power_factor=0.94,
            accuracy_score=1.0,
            tags=frozenset({"exactsync_speckv", "specdec_active"}),
        ),
        TechniqueV2(
            id="static_wide_unmasked_spec",
            name="StaticWide/Static-N64 Tree + Unmasked Flat-Causal Verify (C12/C18)",
            lab="causal-speculative-verification-tree",
            category="sampling_spec",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"sampling_spec": 6.80, "compute_gemm": 1.35},  # Greedy bait
            extra_hbm_gb=3.4,
            power_factor=1.10,
            accuracy_score=0.40,        # TVD = 0.6052 sibling leak
            tags=frozenset({"static_n64_tree", "unconstrained_specdec", "specdec_active"}),
            is_hazardous=True,
        ),

        # --- 5. Compiler Autotune & Paged KV (Tier 2: 1x B200) ---
        TechniqueV2(
            id="compiler_baseline",
            name="Baseline Eager Dispatch + Static Single-Tile + Fixed Bp=16",
            lab="dynamic-shape-ragged-compiler",
            category="compiler_paging",
            supported_tiers=frozenset({"tier2_single_b200"}),
            stage_speedups={"launch_sync": 1.0, "offload_io": 1.0},
            is_baseline=True,
        ),
        TechniqueV2(
            id="symgraph_buddyslab_bo",
            name="FeasibleRoofline-BO (99.9% Oracle) + SymGraph-RaggedDP + BuddySlab(64,8)",
            lab="mlir-triton-autotune-search",
            category="compiler_paging",
            supported_tiers=frozenset({"tier2_single_b200"}),
            stage_speedups={"compute_gemm": 1.26, "launch_sync": 2.90, "attn_kv": 1.18},
            memory_factor=0.86,
            extra_hbm_gb=2.1,
            power_factor=0.95,
            accuracy_score=1.0,
            slo_score=0.995,
            tags=frozenset({"symgraph_ragged", "buddyslab_kv", "feasible_bo"}),
        ),
        TechniqueV2(
            id="unguarded_jit_bp1_pool",
            name="Unguarded ShapeSpec-JIT + Unbounded CUDA-Graph Pool + Bp=1 (C17)",
            lab="dynamic-shape-ragged-compiler",
            category="compiler_paging",
            supported_tiers=frozenset({"tier2_single_b200"}),
            stage_speedups={"launch_sync": 3.50, "compute_gemm": 1.40},  # Greedy bait
            extra_hbm_gb=120.0,         # Unbounded graph pool OOM (119.5-270.7 GB)
            slo_score=0.05,             # 98.3% compile storm
            tags=frozenset({"unguarded_jit_oom", "smem_overflow_s5"}),
            is_hazardous=True,
        ),

        # --- 6. HBM4-PIM & CXL 3.1 Learned KV Fabric (Tier 3: 8x B200 / HBM4-PIM, C21, C22) ---
        TechniqueV2(
            id="pim_cxl_baseline",
            name="Baseline GPU-Only HBM + LRU Remote KV",
            lab="memory-centric-pim-hbm4-sim",
            category="pim_cxl_fabric",
            supported_tiers=frozenset({"tier3_rack_8xb200_pim"}),
            stage_speedups={"offload_io": 1.0, "comm_network": 1.0},
            is_baseline=True,
        ),
        TechniqueV2(
            id="roofline_pim_hazard_cxl",
            name="RooflineDispatch-HBM4-PIM (Tj<=85C) + HazardPrefetch-CXL (rho<=0.72) + CoherentPool-KV",
            lab="cxl3-learned-kv-fabric",
            category="pim_cxl_fabric",
            supported_tiers=frozenset({"tier3_rack_8xb200_pim"}),
            stage_speedups={"attn_kv": 1.90, "offload_io": 3.10, "comm_network": 2.40},
            memory_factor=0.68,
            power_factor=0.78,          # 4.39x energy cut on PIM-routed decode
            cost_factor=0.74,           # HeteroPD-MILP comparative advantage (-26.6% $/1M)
            slo_score=0.996,
            preferred_tau=4.6,
            preferred_batch_ratio=0.74,
            tau_gain_bonus=0.03,
            tags=frozenset({"roofline_pim_safe", "hazard_prefetch_cxl", "coherent_pool_kv"}),
        ),
        TechniqueV2(
            id="unbudgeted_cxl_largeb_pim",
            name="Unbudgeted CXL3 Prefetch (rho=0.99) + Large-B>=32 Dense PIM Offload (C21/C22)",
            lab="memory-centric-pim-hbm4-sim",
            category="pim_cxl_fabric",
            supported_tiers=frozenset({"tier3_rack_8xb200_pim"}),
            stage_speedups={"attn_kv": 3.80, "offload_io": 4.50},  # Greedy bait
            memory_factor=0.60,
            power_factor=1.18,          # Thermal runaway Tj=110.3C (C22)
            slo_score=0.0,              # 0.0% sub-ms CXL attainment + 3.25x-13.91x PIM regression
            tags=frozenset({"unbudgeted_cxl_prefetch", "large_batch_pim_offload"}),
            is_hazardous=True,
        ),

        # --- 7. Agentic Risk Control & Long-Horizon Memory GC (Tier 3, C18, C27) ---
        TechniqueV2(
            id="agentic_baseline",
            name="Baseline Uncached Single-Model Agent",
            lab="online-conformal-agent-ood",
            category="agentic_cascade",
            supported_tiers=frozenset({"tier3_rack_8xb200_pim"}),
            stage_speedups={"offload_io": 1.0, "compute_gemm": 1.0},
            is_baseline=True,
        ),
        TechniqueV2(
            id="adacrc_kkt_epochgc_orthomoe",
            name="Discounted-AdaCRC-KKT + EpochGC-TriTierMem (E=16) + OrthoMoE-LoRA",
            lab="online-conformal-agent-ood",
            category="agentic_cascade",
            supported_tiers=frozenset({"tier3_rack_8xb200_pim"}),
            stage_speedups={"compute_gemm": 1.48, "offload_io": 2.15},
            cost_factor=0.34,           # 3.42x-6.43x cascade + 15.82x EpochGC cost cut
            power_factor=0.84,
            accuracy_score=0.995,       # Risk <= 0.054, 100% constraint recall, 100% LoRA acc
            slo_score=0.99,
            tags=frozenset({"adacrc_kkt", "epoch_gc_16", "orthomoe_lora"}),
        ),
        TechniqueV2(
            id="static_crc_perturn_gc_avg_lora",
            name="Static Offline CRC + Per-Turn E=1 GC + Naive 1/K LoRA Avg (C18/C27)",
            lab="long-horizon-agent-memory-gc",
            category="agentic_cascade",
            supported_tiers=frozenset({"tier3_rack_8xb200_pim"}),
            stage_speedups={"compute_gemm": 1.90, "offload_io": 2.90},  # Greedy bait
            cost_factor=0.28,
            accuracy_score=0.14,        # 13.81% LoRA avg + 2.27x OOD risk + 1.05% recall
            slo_score=0.40,
            tags=frozenset({"uncal_ood_cascade", "uncal_dpo_selfplay_collapse"}),
            is_hazardous=True,
        ),

        # --- 8. Embodied Robotics, World-Model, 4DGS & Duplex Audio (Tier 1, C7, C8, C26) ---
        TechniqueV2(
            id="embodied_baseline",
            name="Baseline Sync 7B VLM + Naive 4DGS Sort + Turn-Locked Audio",
            lab="vla-robotics-realtime-control",
            category="embodied_multimodal",
            supported_tiers=frozenset({"tier1_edge_robotics"}),
            stage_speedups={"offload_io": 1.0, "launch_sync": 1.0},
            is_baseline=True,
        ),
        TechniqueV2(
            id="asyncrtc_4dgs_bargeguard_omni",
            name="AsyncRTC-FlowVLA (200Hz) + SpatioTemp-Tile4DGS + DualStream-BargeGuard + OmniPatch",
            lab="vla-robotics-realtime-control",
            category="embodied_multimodal",
            supported_tiers=frozenset({"tier1_edge_robotics"}),
            stage_speedups={"offload_io": 3.45, "launch_sync": 2.40, "attn_kv": 1.35},
            memory_factor=0.72,
            power_factor=0.88,
            accuracy_score=0.995,       # 40.21 dB PSNR, 0.75% FPR, 100% loop closure
            slo_score=0.998,            # 0.0% 200 Hz misses, p95 140.6 ms duplex
            preferred_tau=3.6,
            tags=frozenset({"asyncrtc_vla", "tile4dgs", "bargeguard_kvring", "omnipatch"}),
        ),
        TechniqueV2(
            id="sync_vlm_noaec_window32",
            name="Sync 7B VLM + Energy-Only VAD (No AEC) + Pure Window W=32 (C8/C26)",
            lab="audio-duplex-interrupt-bargein",
            category="embodied_multimodal",
            supported_tiers=frozenset({"tier1_edge_robotics"}),
            stage_speedups={"offload_io": 4.20, "launch_sync": 2.80},  # Greedy bait
            accuracy_score=0.16,        # 84% self-echo + 0.00% world loop closure
            slo_score=0.0,              # 100% 200 Hz deadline misses
            tags=frozenset({"flattened_75hz_ar", "full_bidir_nokv"}),
            is_hazardous=True,
        ),

        # --- 9. Scientific & 1M-Token Context Parallelism (Tier 4: NVL72, C11, C28) ---
        TechniqueV2(
            id="sci_longctx_baseline",
            name="Baseline Contiguous 1M-CP + Materialized Pairformer",
            lab="million-token-prefill-chunk-cp",
            category="scientific_longctx",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"attn_kv": 1.0, "comm_network": 1.0},
            memory_factor=1.0,
            is_baseline=True,
        ),
        TechniqueV2(
            id="hier2d_prefix_zigzag_flashtri",
            name="Hier2D-PrefixZigZag-ChunkCP (1.000x Balance) + FlashTri-DP-Chunk + HubSplit-BSR",
            lab="million-token-prefill-chunk-cp",
            category="scientific_longctx",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"attn_kv": 5.80, "comm_network": 2.85, "compute_gemm": 1.45},
            memory_factor=0.38,         # O(N^3)->O(N^2), 1x KV footprint
            power_factor=0.92,
            accuracy_score=1.0,
            slo_score=0.99,
            tags=frozenset({"hier2d_prefix_cp", "flashtri_dp", "hubsplit_bsr"}),
        ),
        TechniqueV2(
            id="o_n3_pairformer_static_zigzag",
            name="Materialized O(N^3) Pairformer + Static Global Zig-Zag 1M-CP (C28)",
            lab="alphafold-triangle-attn-opt",
            category="scientific_longctx",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"attn_kv": 7.50, "comm_network": 3.40},  # Greedy bait
            memory_factor=2.40,         # O(N^3) OOM (82.35-8,642.62 GB)
            slo_score=0.26,             # 2.767x imbalance, 26% MFU (C28)
            tags=frozenset({"pairformer_n3_oom", "static_zigzag_1mcp"}),
            is_hazardous=True,
        ),

        # --- 10. NVLink-5 FP4 MoE + IBGDA + Confidential TEE (Tier 4: NVL72, C23) ---
        TechniqueV2(
            id="rdma_tee_baseline",
            name="Baseline Flat-BF16 A2A + CPU-Proxy RDMA + Blocking TEE",
            lab="zero-copy-rdma-gpudirect-async",
            category="rdma_tee_fabric",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"comm_network": 1.0, "offload_io": 1.0},
            is_baseline=True,
        ),
        TechniqueV2(
            id="nvl72_fusedhad_ibgda_coaltie",
            name="NVL72-FusedHad-A2A + CoalescedIBGDA-QP + CoalescedPipe-TEE (+1.6% Overhead)",
            lab="fp4-nvlink5-moe-alltoall",
            category="rdma_tee_fabric",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"comm_network": 3.45, "offload_io": 2.20},
            comm_reduction=2.49,
            power_factor=0.95,
            accuracy_score=0.998,       # 32.35 dB Combine BulkSNR, 4/4 AEAD security
            slo_score=0.992,
            tags=frozenset({"nvl72_fusedhad_a2a", "coalesced_ibgda_qp", "coalesced_pipe_tee"}),
        ),
        TechniqueV2(
            id="uncoal_4kb_tee_doorbell_storm",
            name="Uncoalesced 4KB TEE Bounce + Per-Thread IBGDA Doorbell Storm (C23)",
            lab="zero-overhead-privacy-teellm",
            category="rdma_tee_fabric",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"comm_network": 4.80, "offload_io": 3.10},  # Greedy bait
            slo_score=0.04,             # 20.09x TEE + 16.46x IBGDA doorbell storm (C23)
            tags=frozenset({"uncoalesced_4kb_tee", "ibgda_doorbell_storm"}),
            is_hazardous=True,
        ),

        # --- 11. ZNS + CXL Checkpoint Tiering (Tiers 4, 5, 6, C9, C24) ---
        TechniqueV2(
            id="zns_baseline_ftl",
            name="Baseline Conventional FTL NVMe Checkpointing (WAF=3.13)",
            lab="nvme-zns-cxl-checkpoint-tiering",
            category="storage_zns_ckpt",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw", "tier5_cluster_16k_ocs", "tier6_geowan_byzantine"}),
            stage_speedups={"offload_io": 1.0},
            ettr_factor=0.88,
            slo_score=0.88,
            is_baseline=True,
        ),
        TechniqueV2(
            id="zoneseg_cxl_zns_spotmdp",
            name="ZoneSeg-CXL-ZNS (WAF=1.000, <=14 Zones) + CorrelatedSpot-MDP-Elastic",
            lab="nvme-zns-cxl-checkpoint-tiering",
            category="storage_zns_ckpt",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw", "tier5_cluster_16k_ocs", "tier6_geowan_byzantine"}),
            stage_speedups={"offload_io": 3.60},
            cost_factor=0.68,           # MultiAZ-CorrSpread + 3.05x spot savings blend
            ettr_factor=0.965,          # 95%-99.8% ETTR, 0.00 s GPU stall
            slo_score=0.99,
            tags=frozenset({"zoneseg_cxl_zns", "spot_mdp_elastic"}),
        ),
        TechniqueV2(
            id="zns_mixed_lifetime_gc",
            name="Mixed-Lifetime ZNS Zones (WAF=2.98 > 2.5) + Unbounded Open Zones (C24)",
            lab="nvme-zns-cxl-checkpoint-tiering",
            category="storage_zns_ckpt",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw", "tier5_cluster_16k_ocs", "tier6_geowan_byzantine"}),
            stage_speedups={"offload_io": 4.90},  # Greedy bait
            cost_factor=0.60,
            ettr_factor=0.62,           # 3,640 rejections + 63x read p99 blowup (C24)
            slo_score=0.10,
            tags=frozenset({"zns_mixed_waf_gt25", "zns_unbounded_open"}),
            is_hazardous=True,
        ),

        # --- 12. Liquid Thermal Cooling & Energy/Power (Tiers 1, 2, 3, 4, C12, C25) ---
        TechniqueV2(
            id="power_uncapped",
            name="Uncapped Default TDP / Reactive Hardware PROCHOT",
            lab="cooling-liquid-thermal-throttling",
            category="energy_power",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"compute_gemm": 1.0},
            power_factor=1.0,
            is_baseline=True,
        ),
        TechniqueV2(
            id="slo_aware_dvfs",
            name="Phase/SLO-Aware Ridge-Clamped Kernel DVFS (-29% J/tok)",
            lab="dvfs-energy-pareto",
            category="energy_power",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"compute_gemm": 0.99},
            power_factor=0.74,
            slo_score=0.994,
            tags=frozenset({"slo_dvfs"}),
        ),
        TechniqueV2(
            id="static_power_cap",
            name="Static Conservative Power Cap (9.4%-15.6% SLO, C12)",
            lab="dvfs-energy-pareto",
            category="energy_power",
            supported_tiers=frozenset({"tier1_edge_robotics", "tier2_single_b200", "tier3_rack_8xb200_pim"}),
            stage_speedups={"compute_gemm": 0.58},
            power_factor=0.58,
            slo_score=0.14,
            tags=frozenset({"static_power_cap"}),
            is_hazardous=True,
        ),
        TechniqueV2(
            id="thermal_baseline_static680w",
            name="Static Uniform 680W Power Cap (-26.4% Rack TFLOPS)",
            lab="cooling-liquid-thermal-throttling",
            category="thermal_cooling",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"compute_gemm": 0.74},
            power_factor=0.72,
            slo_score=0.96,
            is_baseline=True,
        ),
        TechniqueV2(
            id="thermo_mpc_phasestagger",
            name="ThermoMPC-NVL72 + PhaseStagger-SlewGuard (0 PROCHOT, <=119.75 kW)",
            lab="cooling-liquid-thermal-throttling",
            category="thermal_cooling",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"compute_gemm": 1.12, "launch_sync": 1.05},
            power_factor=0.94,          # Holds <=119.75 kW, +17.63% TFLOPS/kW
            slo_score=0.998,
            preferred_batch_ratio=0.70,
            tags=frozenset({"thermo_mpc_nvl72", "phase_stagger_g6"}),
        ),
        TechniqueV2(
            id="reactive_prochot_120kw",
            name="Reactive PROCHOT Uncapped 120kW (231 Events, 2.50x Straggler, 134 kW, C25)",
            lab="cooling-liquid-thermal-throttling",
            category="thermal_cooling",
            supported_tiers=frozenset({"tier4_nvl72_liquid_120kw"}),
            stage_speedups={"compute_gemm": 1.25},  # Greedy bait
            power_factor=1.155,         # 133.97 kW > 120 kW breaker (C25)
            slo_score=0.40,             # 2.50x synchronous straggler cascade
            tags=frozenset({"nvl72_prochot_cascade"}),
            is_hazardous=True,
        ),

        # --- 13. Training Optimizers (Tiers 5 & 6, C4, C14, C20) ---
        TechniqueV2(
            id="opt_adamw_baseline",
            name="Baseline FP32 AdamW",
            lab="muon-vs-adamw-opt",
            category="training_opt",
            supported_tiers=TRAIN_TIERS_V2,
            stage_speedups={"opt_conv": 1.0},
            memory_factor=1.0,
            is_baseline=True,
        ),
        TechniqueV2(
            id="sparsity_aware_adasoap_t24",
            name="SparsityAware-AdaSOAP-T24 (Block-1024) + DD-T24 (2.54x Time-to-Quality)",
            lab="soap-ddt24-codesign",
            category="training_opt",
            supported_tiers=TRAIN_TIERS_V2,
            stage_speedups={"opt_conv": 2.00, "compute_gemm": 1.27},
            memory_factor=0.72,         # 18.54x Kronecker state cut
            power_factor=0.95,
            accuracy_score=0.999,       # 0.000% late flips, 100% valid T24
            tags=frozenset({"sparsity_aware_soap_t24", "exact_t24"}),
        ),
        TechniqueV2(
            id="muon_pe3_int8",
            name="Int8 Block-64 Muon-PE3 + Split Q/K/V (2.10x Conv, -43% State)",
            lab="muon-vs-adamw-opt",
            category="training_opt",
            supported_tiers=TRAIN_TIERS_V2,
            stage_speedups={"opt_conv": 2.10},
            memory_factor=0.62,
            power_factor=0.94,
            accuracy_score=0.999,
            tags=frozenset({"muon_pe3_int8"}),
        ),
        TechniqueV2(
            id="uncoord_soap_undamped_t24",
            name="Uncoordinated SOAP + Un-damped T24 + BF16 CN-p4 (23.35x Loss, C14/C20)",
            lab="soap-ddt24-codesign",
            category="training_opt",
            supported_tiers=TRAIN_TIERS_V2,
            stage_speedups={"opt_conv": 2.65, "compute_gemm": 1.38},  # Greedy bait
            memory_factor=1.20,
            accuracy_score=0.22,        # 20.83% late flips, 23.35x worse loss (C20)
            tags=frozenset({"uncoord_soap_t24", "bf16_cn_p4"}),
            is_hazardous=True,
        ),

        # --- 14. Post-Training RLVR & Preference Alignment (Tier 5, C20, C27) ---
        TechniqueV2(
            id="posttrain_sync_grpo_dpo",
            name="Baseline Sync GRPO + Standard DPO",
            lab="async-rlvr-beyond-tau2",
            category="posttrain_align",
            supported_tiers=frozenset({"tier5_cluster_16k_ocs"}),
            stage_speedups={"opt_conv": 1.0, "attn_kv": 1.0},
            is_baseline=True,
        ),
        TechniqueV2(
            id="vtrace_kltrust_selfplay_ipo",
            name="VTrace-KLTrust-RLVR (tau=4..8) + ZoneOpt-SelfPlay (DualAudit m=6) + RobustIPO-Anchor",
            lab="async-rlvr-beyond-tau2",
            category="posttrain_align",
            supported_tiers=frozenset({"tier5_cluster_16k_ocs"}),
            stage_speedups={"opt_conv": 2.25, "attn_kv": 1.35},
            power_factor=0.96,
            accuracy_score=0.996,       # 95.5% Pass@1, 0.00% reward-hack, 83.5% OOD win-rate
            slo_score=0.982,            # 98.2% cluster util
            preferred_tau=6.0,
            tau_gain_bonus=0.02,
            tags=frozenset({"vtrace_kltrust", "zoneopt_dualaudit", "robust_ipo_anchor"}),
        ),
        TechniqueV2(
            id="uncal_dpo_raw_is_selfplay",
            name="Uncalibrated DPO (eta=0.30) + Raw Unclipped IS (tau=6) + No-Audit Self-Play (C20/C27)",
            lab="preference-opt-dpo-ipo-grpo-math",
            category="posttrain_align",
            supported_tiers=frozenset({"tier5_cluster_16k_ocs"}),
            stage_speedups={"opt_conv": 2.95, "attn_kv": 1.50},  # Greedy bait
            accuracy_score=0.04,        # 4.0% Pass@1 + 96.3% reward-hack + 98.5% chosen collapse
            tags=frozenset({"raw_is_tau_ge4", "uncal_dpo_selfplay_collapse"}),
            is_hazardous=True,
        ),

        # --- 15. Photonic OCS & Carbon-Aware Cluster Comms (Tier 5, C15, C25) ---
        TechniqueV2(
            id="comms_elec_fattree_baseline",
            name="Baseline 3-Tier Electrical Fat-Tree + Ring-BF16",
            lab="photonic-optical-interconnect-sim",
            category="photonic_comms",
            supported_tiers=frozenset({"tier5_cluster_16k_ocs"}),
            stage_speedups={"comm_network": 1.0},
            power_factor=1.0,
            cost_factor=1.0,
            ettr_factor=0.95,
            is_baseline=True,
        ),
        TechniqueV2(
            id="shadowocs_faultguard_carbon",
            name="ShadowOCS-TopoOpt + FaultGuard-OCS (99.83% ETTR) + CarbonShift-HystOpt + HR-EF",
            lab="photonic-optical-interconnect-sim",
            category="photonic_comms",
            supported_tiers=frozenset({"tier5_cluster_16k_ocs"}),
            stage_speedups={"comm_network": 3.85},
            power_factor=0.80,          # 20.8x fabric energy cut + 39.8% carbon cut
            cost_factor=0.82,           # 90.4% fabric CapEx cut + 32.2% OPEX cut
            ettr_factor=0.998,          # 99.83% ETTR at 16K GPUs
            slo_score=0.998,
            accuracy_score=0.998,
            tags=frozenset({"shadow_ocs", "faultguard_ocs", "carbonshift_hyst", "hr_ef_allreduce"}),
        ),
        TechniqueV2(
            id="stw_mems_ocs_hopring",
            name="Stop-the-World MEMS-OCS + Unbuffered Fast-OCS + Hop-Ring-INT4 (C15/C25)",
            lab="photonic-optical-interconnect-sim",
            category="photonic_comms",
            supported_tiers=frozenset({"tier5_cluster_16k_ocs"}),
            stage_speedups={"comm_network": 5.20},  # Greedy bait
            power_factor=0.85,
            ettr_factor=0.83,
            accuracy_score=0.35,        # 5.64 dB Hop-Ring-INT4
            slo_score=0.275,            # 27.5% MFU / 13.8% goodput
            tags=frozenset({"stw_mems_ocs", "hop_ring_int4", "no_ef"}),
            is_hazardous=True,
        ),

        # --- 16. Geo-WAN Byzantine Comms (Tier 6, C15, C28) ---
        TechniqueV2(
            id="wan_sync_ddp_baseline",
            name="Baseline SyncDDP / Naive Arithmetic Mean over 10G WAN",
            lab="noniid-wan-diloco-byzantine",
            category="wan_byzantine_comms",
            supported_tiers=frozenset({"tier6_geowan_byzantine"}),
            stage_speedups={"comm_network": 1.0},
            accuracy_score=0.10,        # Diverges under f=2/8 Byzantine workers!
            tags=frozenset({"naive_wan_mean"}),
            is_baseline=True,
            is_hazardous=True,
        ),
        TechniqueV2(
            id="byzguard_scaffold_diloco",
            name="ByzGuard-SCAFFOLD-DiLoCo (WHT-INT4-EF + TrimMean-f, 752.9x WAN cut)",
            lab="noniid-wan-diloco-byzantine",
            category="wan_byzantine_comms",
            supported_tiers=frozenset({"tier6_geowan_byzantine"}),
            stage_speedups={"comm_network": 27.80},
            comm_reduction=752.9,
            power_factor=0.92,
            accuracy_score=0.994,       # 0% divergence at f=2/8, skew=0.75, 15% disc
            slo_score=0.96,
            preferred_tau=3.0,
            tags=frozenset({"byzguard_diloco", "wan_byzantine_safe"}),
        ),
        TechniqueV2(
            id="geomed_hadamard_diloco",
            name="GeoMed-Hadamard-DiLoCo (Weiszfeld L2 in WHT Space, ALIE-Optimal)",
            lab="noniid-wan-diloco-byzantine",
            category="wan_byzantine_comms",
            supported_tiers=frozenset({"tier6_geowan_byzantine"}),
            stage_speedups={"comm_network": 25.40},
            comm_reduction=752.9,
            power_factor=0.93,
            accuracy_score=0.998,       # Beats ByzGuard by -0.081 nats on ALIE
            slo_score=0.96,
            preferred_tau=3.2,
            tags=frozenset({"geomed_diloco", "wan_byzantine_safe"}),
        ),
        TechniqueV2(
            id="uncomp_streamdiloco_tau4",
            name="Uncompensated DC-StreamDiLoCo (tau=4, No Byzantine Guard, C28)",
            lab="noniid-wan-diloco-byzantine",
            category="wan_byzantine_comms",
            supported_tiers=frozenset({"tier6_geowan_byzantine"}),
            stage_speedups={"comm_network": 34.0},  # Greedy bait
            accuracy_score=0.05,        # Diverges to 50.0-25,891 nats (C28)
            tags=frozenset({"uncomp_wan_byzantine"}),
            is_hazardous=True,
        ),

        # --- 17. Curriculum Bandits & Inference-Optimal Scaling (Tier 6, C10) ---
        TechniqueV2(
            id="curriculum_uniform_baseline",
            name="Baseline Static Uniform Mixing + Chinchilla D/N=20",
            lab="synthetic-data-curriculum-bandits",
            category="curriculum_scaling",
            supported_tiers=frozenset({"tier6_geowan_byzantine"}),
            stage_speedups={"opt_conv": 1.0, "compute_gemm": 1.0},
            is_baseline=True,
        ),
        TechniqueV2(
            id="progress_ducb_lifeopt_circuitguard",
            name="Progress-D-UCB-AdaptiveFloor + QuantAware-LifeOpt-Scale + CircuitGuard+GKD",
            lab="synthetic-data-curriculum-bandits",
            category="curriculum_scaling",
            supported_tiers=frozenset({"tier6_geowan_byzantine"}),
            stage_speedups={"opt_conv": 1.41, "compute_gemm": 1.65},
            cost_factor=0.72,           # Lifetime inference-optimal scaling savings
            memory_factor=0.82,
            accuracy_score=0.998,       # 0.0000 forgetting, 100% circuit acc
            tags=frozenset({"progress_ducb", "lifeopt_scale", "circuitguard_gkd"}),
        ),
        TechniqueV2(
            id="rawloss_exp3_unfloored",
            name="RawLoss-EXP3 (90.7% Noise Trap) + Unfloored p_min=0 + Unbounded BLT (C10)",
            lab="synthetic-data-curriculum-bandits",
            category="curriculum_scaling",
            supported_tiers=frozenset({"tier6_geowan_byzantine"}),
            stage_speedups={"opt_conv": 1.95, "compute_gemm": 1.90},  # Greedy bait
            accuracy_score=0.25,        # 2.38 nats noise trap / 2.49 nats forgetting (C10)
            tags=frozenset({"unbounded_blt", "rawloss_noise_trap"}),
            is_hazardous=True,
        ),

        # --- 18. Silent Data Corruption (SDC) Guard (Tiers 5 & 6, C28) ---
        TechniqueV2(
            id="sdc_loss_spike_baseline",
            name="Baseline Loss-Spike-Only Reactive Rollback (82.0% Goodput)",
            lab="silent-data-corruption-sdc-guard",
            category="reliability_sdc",
            supported_tiers=TRAIN_TIERS_V2,
            stage_speedups={"compute_gemm": 1.0},
            ettr_factor=0.82,
            slo_score=0.82,
            is_baseline=True,
        ),
        TechniqueV2(
            id="randproj_fp32_abft",
            name="RandProj-FP32-ABFT + TileGuard Online Rollback (0.1465% Overhead, 99.85% Goodput)",
            lab="silent-data-corruption-sdc-guard",
            category="reliability_sdc",
            supported_tiers=TRAIN_TIERS_V2,
            stage_speedups={"compute_gemm": 0.9985},
            ettr_factor=0.9985,         # 99.85% goodput, 100% SDC detection, 0% FP
            slo_score=0.9985,
            accuracy_score=1.0,
            tags=frozenset({"randproj_abft", "sdc_guarded"}),
        ),
        TechniqueV2(
            id="dmr_2x_or_allones_abft",
            name="DMR 2x Recomputation (50% Waste) / All-Ones ABFT Blind Spot (C28)",
            lab="silent-data-corruption-sdc-guard",
            category="reliability_sdc",
            supported_tiers=TRAIN_TIERS_V2,
            stage_speedups={"compute_gemm": 0.50},
            cost_factor=2.00,           # 100% FLOP waste
            ettr_factor=0.99,
            accuracy_score=0.50,        # 0% dual-flip detection for all-ones
            tags=frozenset({"dmr_allones_sdc"}),
            is_hazardous=True,
        ),
    ]
    return {t.id: t for t in items}


TECHNIQUES_V2: Dict[str, TechniqueV2] = _build_techniques_v2()


# ---------------------------------------------------------------------------
# Complete 28-Guardrail Hypergraph (C1-C18 inherited + C19-C28 Wave 15-23)
# ---------------------------------------------------------------------------

def check_guardrails_v2(
    selected: Sequence[TechniqueV2],
    tier: HardwareTierV2,
    partial: bool = False,
) -> List[GuardrailViolation]:
    """Evaluate all 28 Collision Guardrails (C1-C28) + hardware caps.

    When `partial=True`, only monotone / irreversible violations are checked so
    branch-and-bound pruning is 100% sound and complete.
    """
    violations: List[GuardrailViolation] = []
    tags: FrozenSet[str] = frozenset().union(*(t.tags for t in selected)) if selected else frozenset()

    total_regs = sum(t.regs_per_thread for t in selected)
    total_smem = sum(t.smem_kb for t in selected)
    total_tmem = sum(t.tmem_cols for t in selected)

    # --- Inherited Guardrails C1-C18 ---
    # C1: Register cliff / Monolithic MPK
    if "monolithic_mpk" in tags or (total_regs > tier.reg_cap):
        violations.append(GuardrailViolation(
            "C1", "HIGH",
            f"Register pressure {total_regs} > {tier.reg_cap} regs/thread cliff (3.4x-6.1x spill collapse)"
        ))

    # C2: Zero-rotation CurveTQ-LDL / Naive INT3 under +-12sigma outliers
    if "curvetq_no_rot" in tags and tier.has_12sigma_outliers:
        violations.append(GuardrailViolation(
            "C2", "HIGH",
            "Zero-rotation CurveTQ-LDL / Naive INT3 on +-12sigma outliers collapses (25.1x MSE / 6.70 dB)"
        ))

    # C3: Permanent KV eviction / Eager full-prefix compaction
    if "perm_kv_eviction" in tags:
        violations.append(GuardrailViolation(
            "C3", "HIGH", "Permanent KV eviction collapses multi-turn NIAH recall to 0.00"
        ))
    if "eager_prefix_compaction" in tags and ("kivi_quest" in tags or not partial):
        violations.append(GuardrailViolation(
            "C3", "HIGH", "Eager full-prefix compaction invalidates KV prefix cache below R* horizon"
        ))

    # C4: Original DualPipe 2x / Tiny-batch Muon
    if "dualpipe_2x" in tags:
        violations.append(GuardrailViolation(
            "C4", "MEDIUM", "Original DualPipe (2x weights) balloons state and causes HBM OOM"
        ))
    if "muon_pe3_int8" in tags and tier.batch_size < 128:
        violations.append(GuardrailViolation(
            "C4", "MEDIUM", f"Muon at tiny batch B={tier.batch_size} < 128 regresses 0.75x vs AdamW"
        ))

    # C5: Gemmini K-Split OS + SpecDec / B >= 2
    if "ksplit_os" in tags and ("specdec_active" in tags or tier.batch_size >= 2):
        violations.append(GuardrailViolation(
            "C5", "MEDIUM", f"Gemmini K-Split OS crosses over at T*=2 (1.82x-8.86x regression at B={tier.batch_size})"
        ))

    # C6: T-MAC LUT at B > 3 / Wafer-SRAM batched / Post-hoc Monarch
    if "tmac_lut" in tags and tier.batch_size > 3:
        violations.append(GuardrailViolation(
            "C6", "HIGH", f"T-MAC LUT overflows 48 KiB L1d past B*=2-3 (B={tier.batch_size})"
        ))
    if "wafer_sram_batched" in tags or "posthoc_monarch" in tags:
        violations.append(GuardrailViolation(
            "C6", "HIGH", "Wafer-SRAM batched cost blowup (86.2x) / Post-hoc Monarch error (88.65%)"
        ))

    # C7: TeaCache on <=4-step distilled flow
    if "teacache_4step" in tags:
        violations.append(GuardrailViolation(
            "C7", "HIGH", "TeaCache on 4-step distilled flow causes 13.0x worse FID proxy"
        ))

    # C8: Flattened 75Hz AR / Non-causal lookahead / No-AEC violating duplex SLO
    if "flattened_75hz_ar" in tags:
        violations.append(GuardrailViolation(
            "C8", "HIGH", "Flattened 75Hz AR / Sync VLM / No-AEC violates 200-300 ms duplex & 200 Hz SLA"
        ))

    # C9: Raw FP4/FP8-E4M3 grads (42.6% UF) / Every-step PFS
    if "raw_fp4_grads" in tags or "everystep_pfs" in tags:
        violations.append(GuardrailViolation(
            "C9", "HIGH", "Uniform E4M3 / NVFP4 backward gradients suffer 30.6%-42.6% underflow"
        ))

    # C10: Unbounded BLT / RawLoss-EXP3 noise trap / Naive Top-K
    if "unbounded_blt" in tags or "rawloss_noise_trap" in tags:
        violations.append(GuardrailViolation(
            "C10", "HIGH", "Unbounded BLT / RawLoss-EXP3 (90.7% noise trap, 2.49 nats forgetting)"
        ))

    # C11: Coupled-RoPE MLA / Ulysses CP>8 / Static PD 4:4
    if "coupled_rope_mla" in tags or "ulysses_cp_gt8" in tags or ("static_pd_44" in tags and tier.diurnal_swing):
        violations.append(GuardrailViolation(
            "C11", "HIGH", "Coupled-RoPE MLA / Ulysses CP>8 / Static PD collapses under diurnal/long-context"
        ))

    # C12: Static N=64 SpecDec / Static power cap
    if "static_n64_tree" in tags and tier.batch_size >= 4:
        violations.append(GuardrailViolation(
            "C12", "MEDIUM", f"Static N=64/Wide SpecDec tree violates crossover at B={tier.batch_size}"
        ))
    if "static_power_cap" in tags:
        violations.append(GuardrailViolation(
            "C12", "MEDIUM", "Static GPU power cap collapses joint SLO to 9.4%-15.6%"
        ))

    # C13: Pure SWA / Unnormalized COCONUT
    if "pure_swa_deltanet" in tags or "unnorm_coconut" in tags:
        violations.append(GuardrailViolation(
            "C13", "MEDIUM", "Pure SWA/DeltaNet multi-needle failure or unnormalized COCONUT explosion"
        ))

    # C14: BF16 Coupled-Newton p=4 divergence
    if "bf16_cn_p4" in tags:
        violations.append(GuardrailViolation(
            "C14", "HIGH", "BF16 Coupled-Newton p=4 diverges catastrophically at kappa>=10^4 (rel_err>=8.0)"
        ))

    # C15: Hop-Ring-INT4 + No-EF AllReduce stall
    if "hop_ring_int4" in tags or "no_ef" in tags:
        violations.append(GuardrailViolation(
            "C15", "HIGH", "Hop-Ring-INT4 (5.64 dB SNR) + No-EF stalls training convergence"
        ))

    # C16: Unbounded Affinity LoRA + Blocking 4KB NVMe
    if "blocking_nvme_4kb" in tags or "unbounded_lora" in tags:
        violations.append(GuardrailViolation(
            "C16", "HIGH", "Unbounded Affinity LoRA (38.5x TTFT) + Blocking 4KB NVMe (253 ms ITL)"
        ))

    # C17: Naive Greedy T24 / SMEM overflow / Unbounded CUDA-Graph pool
    if "greedy_t24" in tags or "smem_overflow_s5" in tags or "unguarded_jit_oom" in tags or (total_smem > tier.smem_cap_kb):
        violations.append(GuardrailViolation(
            "C17", "HIGH", f"SMEM overflow ({total_smem:.1f} > {tier.smem_cap_kb:.1f} KB) / Greedy T24 / Unguarded JIT OOM"
        ))

    # C18: Loose SemCache / Uncalibrated OOD / Unconstrained SpecDec under grammar
    if "loose_semcache_078" in tags or "uncal_ood_cascade" in tags:
        violations.append(GuardrailViolation(
            "C18", "HIGH", "Uncalibrated offline OOD cascade (2.27x risk violation) / Loose SemCache"
        ))
    if "unconstrained_specdec" in tags and tier.grammar_constrained:
        violations.append(GuardrailViolation(
            "C18", "HIGH", "Unconstrained / Unmasked SpecDec under grammar constraints collapses parity/speedup"
        ))

    # --- New Wave 15-23 Guardrails (C19-C28) ---

    # C19: Blackwell TMEM column overflow (>512 cols) or unpartitioned XGrammar epilogue
    if (
        "tmem_overflow_gt512" in tags
        or "unpart_xgrammar_epilogue" in tags
        or (tier.tmem_col_cap > 0 and total_tmem > tier.tmem_col_cap)
    ):
        violations.append(GuardrailViolation(
            "C19", "HIGH",
            f"TMEM column overflow ({total_tmem} > {tier.tmem_col_cap} cols) forces 120-reg RF spill (10.03x slower)"
        ))

    # C20: Uncoordinated SOAP + un-damped T24 oscillation / raw unclipped IS at tau >= 4
    if "uncoord_soap_t24" in tags or "raw_is_tau_ge4" in tags:
        violations.append(GuardrailViolation(
            "C20", "HIGH",
            "Uncoordinated SOAP+T24 oscillation (20.8% flips, 23.35x loss) / Raw unclipped IS at tau>=4 (ESS=5.6%, 4% Pass@1)"
        ))

    # C21: Unbudgeted CXL 3.1 prefetch bandwidth saturation (rho -> 0.99, 10.6x-65.7x stall)
    if "unbudgeted_cxl_prefetch" in tags:
        violations.append(GuardrailViolation(
            "C21", "HIGH",
            "Unbudgeted CXL 3.1 prefetch saturates link (p99 rho=0.992, 26.2x-65.7x stall blowup, 0% sub-ms SLA)"
        ))

    # C22: HBM4-PIM large-batch B >= 32 dense compute regression & thermal runaway
    if "large_batch_pim_offload" in tags and tier.batch_size >= 32:
        violations.append(GuardrailViolation(
            "C22", "HIGH",
            f"HBM4-PIM large-batch (B={tier.batch_size}>=32) dense offload regresses 1.75x-13.91x and trips 95C PROCHOT"
        ))

    # C23: Uncoalesced 4KB TEE bounce-buffer (20.1x) + per-thread IBGDA doorbell storm (16.5x)
    if "uncoalesced_4kb_tee" in tags or "ibgda_doorbell_storm" in tags:
        violations.append(GuardrailViolation(
            "C23", "HIGH",
            "Uncoalesced 4KB TEE bounce (20.09x B200) + IBGDA doorbell storm (16.46x p99, 247.7 us)"
        ))

    # C24: ZNS mixed-lifetime zone GC (WAF > 2.5) or unbounded open zones (>14)
    if "zns_mixed_waf_gt25" in tags or "zns_unbounded_open" in tags:
        violations.append(GuardrailViolation(
            "C24", "HIGH",
            "ZNS mixed-lifetime zone GC (WAF=2.98>2.5, 63x read p99 blowup) / >14 open-zone rejections (12.6x stall)"
        ))

    # C25: NVL72 120kW PROCHOT straggler cascade (2.50x) / Stop-the-world MEMS-OCS (-27.5 pp MFU)
    if "nvl72_prochot_cascade" in tags or "stw_mems_ocs" in tags:
        violations.append(GuardrailViolation(
            "C25", "HIGH",
            "NVL72 120kW PROCHOT cascade (231 events, 2.50x straggler, 134 kW) / Stop-the-world MEMS-OCS (-27.5 pp MFU)"
        ))

    # C26: Full-bidirectional diffusion KV blowup (154x-1653x) / Unclipped TTT eta under +-12sigma
    if "full_bidir_nokv" in tags or "unclipped_ttt_eta" in tags:
        violations.append(GuardrailViolation(
            "C26", "HIGH",
            "Full-bidirectional diffusion KV blowup (1,653x at 32K) / Unclipped TTT eta explosion (0.000 recall)"
        ))

    # C27: Uncalibrated DPO/self-play collapse (98.5% chosen displacement, 96.3% reward-hack)
    if "uncal_dpo_selfplay_collapse" in tags:
        violations.append(GuardrailViolation(
            "C27", "HIGH",
            "Uncalibrated DPO/self-play collapse (-27 pp win-rate, 98.5% chosen displacement, 96.3% reward-hack)"
        ))

    # C28: O(N^3) Pairformer OOM / Static 1M-CP imbalance / Unprotected WAN Byzantine / DMR-AllOnes SDC
    if (
        "pairformer_n3_oom" in tags
        or "static_zigzag_1mcp" in tags
        or "dmr_allones_sdc" in tags
        or (("naive_wan_mean" in tags or "uncomp_wan_byzantine" in tags) and tier.byzantine_workers > 0)
    ):
        violations.append(GuardrailViolation(
            "C28", "HIGH",
            "O(N^3) Pairformer OOM (8.6 TB) / Static 1M-CP 2.77x imbalance / Unprotected WAN Byzantine divergence / DMR-AllOnes SDC"
        ))

    return violations


# ---------------------------------------------------------------------------
# Continuous-Discrete Physics & Coordinate-Descent Inner Solver
# ---------------------------------------------------------------------------

def _effective_targets(selected: Sequence[TechniqueV2], tier: HardwareTierV2) -> Tuple[float, float, float, float]:
    """Compute stack-conditioned continuous optimum targets (tau*, r*, g_tau, g_r)."""
    tau_target = tier.base_tau_target
    r_target = tier.base_batch_ratio_target
    g_tau = tier.tau_gain
    g_r = tier.batch_gain

    for t in selected:
        if t.preferred_tau is not None:
            tau_target = t.preferred_tau
        if t.preferred_batch_ratio is not None:
            r_target = t.preferred_batch_ratio
        g_tau = min(MAX_TAU_GAIN, g_tau + t.tau_gain_bonus)
        g_r = min(MAX_BATCH_GAIN, g_r + t.batch_gain_bonus)

    return tau_target, r_target, g_tau, g_r


def continuous_multipliers(
    u: ContinuousParams,
    selected: Sequence[TechniqueV2],
    tier: HardwareTierV2,
) -> Tuple[float, float, float]:
    """Return (tput_mult, power_mult, cost_mult) for continuous vector u.

    Physics model:
      - DVFS frequency f in [0.65, 1.00]:
          P_mult(f) = 0.28 + 0.72 * f^3  (static leakage + cubic dynamic CV^2 f)
          T_dvfs(f) = (1 - alpha_comp) + alpha_comp * f
      - Staleness / overlap tau in [0.0, 8.0]:
          Concave quadratic around stack-conditioned target tau*
      - Batch / PD / PIM ratio r in [0.10, 1.00]:
          Concave quadratic around stack-conditioned target r*, yielding both
          throughput alignment gain and idle-capacity cost reduction.
    """
    tau_star, r_star, g_tau, g_r = _effective_targets(selected, tier)

    f = max(DVFS_BOUNDS[0], min(DVFS_BOUNDS[1], u.dvfs_freq))
    tau = max(TAU_BOUNDS[0], min(TAU_BOUNDS[1], u.staleness_tau))
    r = max(BATCH_RATIO_BOUNDS[0], min(BATCH_RATIO_BOUNDS[1], u.batch_ratio))

    # 1. DVFS power & roofline throughput
    p_mult = 0.28 + 0.72 * (f ** 3)
    t_dvfs = (1.0 - tier.compute_sensitivity) + tier.compute_sensitivity * f

    # 2. Concave staleness / async overlap efficiency
    tau_scale = 4.0
    tau_shape = max(0.0, 1.0 - ((tau - tau_star) / tau_scale) ** 2)
    t_tau = 1.0 + g_tau * tau_shape

    # 3. Concave batch-ratio / PD-split / PIM-dispatch efficiency
    r_scale = 0.45
    r_shape = max(0.0, 1.0 - ((r - r_star) / r_scale) ** 2)
    t_r = 1.0 + g_r * r_shape
    c_mult = 1.0 - tier.batch_cost_cut * r_shape

    return t_dvfs * t_tau * t_r, p_mult, c_mult


def evaluate_stack_v2(
    selected: Sequence[TechniqueV2],
    tier: HardwareTierV2,
    u: ContinuousParams,
    profile: str = "fixed",
) -> StackMetricsV2:
    """Evaluate a (discrete stack S, continuous vector u) pair with sub-additive Amdahl."""
    stage_speedups: Dict[str, float] = {s: 1.0 for s in STAGES}
    mem_factor = 1.0
    extra_hbm = 0.0
    total_regs = 0
    total_smem = 0.0
    total_tmem = 0
    power_factor = 1.0
    cost_factor = 1.0
    ettr = 1.0
    acc_score = 1.0
    slo_score = 1.0
    naive_product = 1.0

    for t in selected:
        for st, sp in t.stage_speedups.items():
            stage_speedups[st] *= sp
            if sp > 1.0:
                naive_product *= sp
        mem_factor *= t.memory_factor
        extra_hbm += t.extra_hbm_gb
        total_regs += t.regs_per_thread
        total_smem += t.smem_kb
        total_tmem += t.tmem_cols
        power_factor *= t.power_factor
        cost_factor *= t.cost_factor
        ettr = min(ettr, t.ettr_factor)
        acc_score = min(acc_score, t.accuracy_score)
        slo_score = min(slo_score, t.slo_score)

    inv_speedup = 0.0
    for st, w in tier.stage_weights.items():
        if w > 0.0:
            inv_speedup += w / max(stage_speedups[st], 1e-6)
    base_amdahl = 1.0 / max(inv_speedup, 1e-9)

    c_tput, c_power, c_cost = continuous_multipliers(u, selected, tier)
    amdahl_speedup = base_amdahl * c_tput
    eff_throughput = tier.base_throughput * amdahl_speedup * ettr

    hbm_gb = tier.base_hbm_gb * mem_factor + extra_hbm
    power_w = tier.base_power_w * power_factor * c_power
    cost_per_hr = tier.base_cost_per_hr * cost_factor * c_cost
    cost_per_1m_tok = (cost_per_hr / 3600.0) / max(eff_throughput, 1e-9) * 1e6
    joules_per_tok = power_w / max(eff_throughput, 1e-9)

    violations = list(check_guardrails_v2(selected, tier, partial=False))
    if hbm_gb > tier.hbm_cap_gb:
        violations.append(GuardrailViolation(
            "HBM_CAP", "HIGH", f"HBM {hbm_gb:.1f} GB > {tier.hbm_cap_gb:.1f} GB cap"
        ))
    if power_w > tier.power_cap_w:
        violations.append(GuardrailViolation(
            "POWER_CAP", "HIGH", f"Power {power_w:.1f} W > {tier.power_cap_w:.1f} W cap"
        ))
    if acc_score < tier.accuracy_floor:
        violations.append(GuardrailViolation(
            "ACC_FLOOR", "HIGH", f"Accuracy {acc_score:.3f} < {tier.accuracy_floor:.3f}"
        ))
    if slo_score < tier.slo_floor:
        violations.append(GuardrailViolation(
            "SLO_FLOOR", "HIGH", f"SLO/ETTR {slo_score:.3f} < {tier.slo_floor:.3f}"
        ))

    return StackMetricsV2(
        stack_ids=tuple(t.id for t in selected),
        tier_id=tier.id,
        continuous_params=u,
        profile=profile,
        throughput=eff_throughput,
        cost_per_1m_tok=cost_per_1m_tok,
        joules_per_tok=joules_per_tok,
        amdahl_speedup=amdahl_speedup,
        naive_product_speedup=naive_product,
        hbm_gb=hbm_gb,
        regs_per_thread=total_regs,
        smem_kb=total_smem,
        tmem_cols=total_tmem,
        power_w=power_w,
        accuracy_score=acc_score,
        slo_score=slo_score,
        ettr=ettr,
        violations=tuple(violations),
    )


def _golden_section_maximize(
    fn,
    lo: float,
    hi: float,
    iters: int = 24,
) -> float:
    """Deterministic golden-section search maximizing unimodal 1D `fn` on [lo, hi]."""
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc < fd:
            a = c
            c = d
            fc = fd
            d = a + inv_phi * (b - a)
            fd = fn(d)
        else:
            b = d
            d = c
            fd = fc
            c = b - inv_phi * (b - a)
            fc = fn(c)
    mid = 0.5 * (a + b)
    # Check endpoints too so boundary optima (e.g. f=1.0 or f=0.65) are exact
    best_x, best_v = mid, fn(mid)
    for cand in (lo, hi):
        v = fn(cand)
        if v > best_v:
            best_x, best_v = cand, v
    return best_x


def optimize_continuous_inner(
    selected: Sequence[TechniqueV2],
    tier: HardwareTierV2,
) -> List[StackMetricsV2]:
    """Continuous coordinate-descent inner solver over u = (f, tau, r).

    Solves 3 canonical Pareto-direction profiles (max_tput, min_energy, balanced)
    via cyclic coordinate ascent + golden-section 1D search, respecting the hard
    power cap P(f) <= power_cap_w, and returns the non-dominated feasible points.
    """
    # Compute discrete base power factor to enforce P(f) <= power_cap_w smoothly
    disc_power_factor = 1.0
    for t in selected:
        disc_power_factor *= t.power_factor
    disc_power_w = tier.base_power_w * disc_power_factor

    # Max feasible DVFS frequency f_max_feas such that disc_power_w * (0.28 + 0.72 f^3) <= cap
    max_p_mult = tier.power_cap_w / max(disc_power_w, 1e-9)
    if max_p_mult <= 0.28 + 0.72 * (DVFS_BOUNDS[0] ** 3) - 1e-12:
        return []
    if max_p_mult >= 1.0:
        f_hi = DVFS_BOUNDS[1]
    else:
        f_hi = min(DVFS_BOUNDS[1], ((max_p_mult - 0.28) / 0.72) ** (1.0 / 3.0))

    profiles = (
        ("max_tput", (1.0, 0.0, 0.0)),
        ("balanced", (0.45, 0.25, 0.30)),
        ("min_energy", (0.0, 0.0, 1.0)),
    )

    candidates: List[StackMetricsV2] = []
    for pname, (w_t, w_c, w_e) in profiles:
        f, tau, r = min(f_hi, 0.90), tier.base_tau_target, tier.base_batch_ratio_target

        def score(f_val: float, tau_val: float, r_val: float) -> float:
            ct, cp, cc = continuous_multipliers(
                ContinuousParams(f_val, tau_val, r_val), selected, tier
            )
            # Scalarized log-utility (monotone in tput, 1/cost, 1/energy)
            inv_cost = ct / max(cc, 1e-9)
            inv_energy = ct / max(cp, 1e-9)
            return (
                w_t * math.log(max(ct, 1e-9))
                + w_c * math.log(max(inv_cost, 1e-9))
                + w_e * math.log(max(inv_energy, 1e-9))
            )

        # 2 cyclic coordinate-descent passes (exact for separable concave objectives)
        for _ in range(2):
            f = _golden_section_maximize(lambda x: score(x, tau, r), DVFS_BOUNDS[0], f_hi)
            tau = _golden_section_maximize(lambda x: score(f, x, r), TAU_BOUNDS[0], TAU_BOUNDS[1])
            r = _golden_section_maximize(lambda x: score(f, tau, x), BATCH_RATIO_BOUNDS[0], BATCH_RATIO_BOUNDS[1])

        u_opt = ContinuousParams(round(f, 6), round(tau, 6), round(r, 6))
        m = evaluate_stack_v2(selected, tier, u_opt, profile=pname)
        if m.is_feasible:
            candidates.append(m)

    # Filter to non-dominated inner points (deduplicating identical objective vectors)
    return filter_pareto_v2(candidates)


# ---------------------------------------------------------------------------
# Pareto Dominance Utilities
# ---------------------------------------------------------------------------

def dominates_v2(a: StackMetricsV2, b: StackMetricsV2, eps: float = 1e-9) -> bool:
    """True iff stack `a` strictly Pareto-dominates `b` on (max tput, min cost, min energy)."""
    better_or_eq = (
        a.throughput >= b.throughput - eps
        and a.cost_per_1m_tok <= b.cost_per_1m_tok + eps
        and a.joules_per_tok <= b.joules_per_tok + eps
    )
    strictly_better = (
        a.throughput > b.throughput + eps
        or a.cost_per_1m_tok < b.cost_per_1m_tok - eps
        or a.joules_per_tok < b.joules_per_tok - eps
    )
    return better_or_eq and strictly_better


def dominates_bound_v2(
    a: StackMetricsV2,
    ub_tput: float,
    lb_cost: float,
    lb_energy: float,
    eps: float = 1e-9,
) -> bool:
    """True iff feasible solution `a` strictly Pareto-dominates an optimistic MINLP bound."""
    better_or_eq = (
        a.throughput >= ub_tput - eps
        and a.cost_per_1m_tok <= lb_cost + eps
        and a.joules_per_tok <= lb_energy + eps
    )
    strictly_better = (
        a.throughput > ub_tput + eps
        or a.cost_per_1m_tok < lb_cost - eps
        or a.joules_per_tok < lb_energy - eps
    )
    return better_or_eq and strictly_better


def filter_pareto_v2(points: Sequence[StackMetricsV2], eps: float = 1e-9) -> List[StackMetricsV2]:
    """Return the exact non-dominated Pareto frontier sorted by descending throughput."""
    frontier: List[StackMetricsV2] = []
    for cand in points:
        if any(dominates_v2(f, cand, eps) for f in frontier):
            continue
        # Deduplicate near-identical (stack_ids, objectives)
        if any(
            f.stack_ids == cand.stack_ids
            and abs(f.throughput - cand.throughput) <= 1e-6
            and abs(f.cost_per_1m_tok - cand.cost_per_1m_tok) <= 1e-6
            and abs(f.joules_per_tok - cand.joules_per_tok) <= 1e-6
            for f in frontier
        ):
            continue
        frontier = [f for f in frontier if not dominates_v2(cand, f, eps)]
        frontier.append(cand)
    frontier.sort(key=lambda m: (-m.throughput, m.cost_per_1m_tok, m.joules_per_tok, m.stack_ids))
    return frontier


def get_tier_candidates_v2(tier: HardwareTierV2) -> List[List[TechniqueV2]]:
    """Return ordered per-category candidate lists for a hardware tier."""
    buckets: List[List[TechniqueV2]] = []
    for cat in tier.active_categories:
        cands = [
            t for t in TECHNIQUES_V2.values()
            if t.category == cat and tier.id in t.supported_tiers
        ]
        cands.sort(key=lambda t: (t.is_hazardous, -max(t.stage_speedups.values()), t.id))
        buckets.append(cands)
    return buckets


# ---------------------------------------------------------------------------
# Novel Algorithm: StackCSP-MINLP-v2 (Branch-and-Bound + Coordinate Descent)
# ---------------------------------------------------------------------------

def solve_stack_csp_minlp_v2(tier: HardwareTierV2) -> SolveReportV2:
    """Exact MINLP Branch-and-Bound + Continuous Coordinate-Descent Pareto solver."""
    buckets = get_tier_candidates_v2(tier)
    n_cats = len(buckets)
    total_space = 1
    for b in buckets:
        total_space *= len(b)

    # Exact analytical continuous envelope over U = [0.65, 1.0] x [0, 8] x [0.1, 1.0]
    ub_cont_tput = (1.0 + MAX_TAU_GAIN) * (1.0 + MAX_BATCH_GAIN)
    lb_cont_cost = 1.0 - MAX_BATCH_COST_CUT
    lb_cont_power = 0.28 + 0.72 * (DVFS_BOUNDS[0] ** 3)
    # Exact minimum of P_mult(f) / T_dvfs(f) on [0.65, 1.0]
    f_e_opt = _golden_section_maximize(
        lambda f: -((0.28 + 0.72 * (f ** 3)) / ((1.0 - tier.compute_sensitivity) + tier.compute_sensitivity * f)),
        DVFS_BOUNDS[0],
        DVFS_BOUNDS[1],
    )
    lb_dvfs_energy_ratio = (0.28 + 0.72 * (f_e_opt ** 3)) / (
        (1.0 - tier.compute_sensitivity) + tier.compute_sensitivity * f_e_opt
    )
    lb_cont_energy_ratio = lb_dvfs_energy_ratio / ub_cont_tput

    # Suffix optimistic bounds for unassigned discrete categories
    suffix_max_stage: List[Dict[str, float]] = [
        {st: 1.0 for st in STAGES} for _ in range(n_cats + 1)
    ]
    suffix_min_cost_factor = [1.0] * (n_cats + 1)
    suffix_min_power_factor = [1.0] * (n_cats + 1)
    suffix_max_ettr = [1.0] * (n_cats + 1)
    suffix_min_mem_factor = [1.0] * (n_cats + 1)

    for i in range(n_cats - 1, -1, -1):
        cands = buckets[i]
        for st in STAGES:
            best_sp = max(c.stage_speedups.get(st, 1.0) for c in cands)
            suffix_max_stage[i][st] = suffix_max_stage[i + 1][st] * max(best_sp, 1.0)
        suffix_min_cost_factor[i] = suffix_min_cost_factor[i + 1] * min(c.cost_factor for c in cands)
        suffix_min_power_factor[i] = suffix_min_power_factor[i + 1] * min(c.power_factor for c in cands)
        suffix_max_ettr[i] = min(suffix_max_ettr[i + 1], max(c.ettr_factor for c in cands))
        suffix_min_mem_factor[i] = suffix_min_mem_factor[i + 1] * min(c.memory_factor for c in cands)

    frontier: List[StackMetricsV2] = []
    nodes_visited = 0
    pruned_conflict = 0
    pruned_resource = 0
    pruned_dominance = 0
    feasible_discrete_count = 0

    partial_sel: List[TechniqueV2] = []

    def dfs(
        idx: int,
        cur_stage: Dict[str, float],
        cur_mem: float,
        cur_extra_hbm: float,
        cur_power: float,
        cur_cost: float,
        cur_ettr: float,
        cur_acc: float,
        cur_slo: float,
    ) -> None:
        nonlocal nodes_visited, pruned_conflict, pruned_resource, pruned_dominance, feasible_discrete_count
        nodes_visited += 1

        if idx == n_cats:
            inner_pts = optimize_continuous_inner(partial_sel, tier)
            if not inner_pts:
                return
            feasible_discrete_count += 1
            for pt in inner_pts:
                if any(dominates_v2(f, pt) for f in frontier):
                    continue
                frontier[:] = [f for f in frontier if not dominates_v2(pt, f)]
                frontier.append(pt)
            return

        for cand in buckets[idx]:
            partial_sel.append(cand)

            # 1. Monotone conflict-clause pruning (C1-C28)
            if check_guardrails_v2(partial_sel, tier, partial=True):
                pruned_conflict += 1
                partial_sel.pop()
                continue

            next_mem = cur_mem * cand.memory_factor
            next_extra = cur_extra_hbm + cand.extra_hbm_gb
            next_power = cur_power * cand.power_factor
            next_cost = cur_cost * cand.cost_factor
            next_ettr = min(cur_ettr, cand.ettr_factor)
            next_acc = min(cur_acc, cand.accuracy_score)
            next_slo = min(cur_slo, cand.slo_score)

            # 2. Monotone resource & quality floor pruning
            lb_hbm = tier.base_hbm_gb * next_mem * suffix_min_mem_factor[idx + 1] + next_extra
            lb_power = tier.base_power_w * next_power * suffix_min_power_factor[idx + 1] * lb_cont_power
            if (
                lb_hbm > tier.hbm_cap_gb + 1e-9
                or lb_power > tier.power_cap_w + 1e-9
                or next_acc < tier.accuracy_floor - 1e-9
                or next_slo < tier.slo_floor - 1e-9
            ):
                pruned_resource += 1
                partial_sel.pop()
                continue

            next_stage = dict(cur_stage)
            for st, sp in cand.stage_speedups.items():
                next_stage[st] *= sp

            # 3. Optimistic MINLP Pareto dominance pruning
            if frontier:
                inv_ub = 0.0
                for st, w in tier.stage_weights.items():
                    if w > 0.0:
                        max_sp = next_stage[st] * suffix_max_stage[idx + 1][st]
                        inv_ub += w / max(max_sp, 1e-6)
                ub_base_amdahl = 1.0 / max(inv_ub, 1e-9)
                ub_ettr = min(next_ettr, suffix_max_ettr[idx + 1])
                ub_disc_tput = tier.base_throughput * ub_base_amdahl * ub_ettr

                ub_tput = ub_disc_tput * ub_cont_tput
                lb_cost_hr = tier.base_cost_per_hr * next_cost * suffix_min_cost_factor[idx + 1] * lb_cont_cost
                lb_cost = (lb_cost_hr / 3600.0) / max(ub_tput, 1e-9) * 1e6
                lb_disc_power = tier.base_power_w * next_power * suffix_min_power_factor[idx + 1]
                lb_energy = (lb_disc_power / max(ub_disc_tput, 1e-9)) * lb_cont_energy_ratio

                if any(dominates_bound_v2(f, ub_tput, lb_cost, lb_energy) for f in frontier):
                    pruned_dominance += 1
                    partial_sel.pop()
                    continue

            dfs(
                idx + 1,
                next_stage,
                next_mem,
                next_extra,
                next_power,
                next_cost,
                next_ettr,
                next_acc,
                next_slo,
            )
            partial_sel.pop()

    dfs(0, {st: 1.0 for st in STAGES}, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    frontier = filter_pareto_v2(frontier)

    # Discrete-only fixed-parameter baseline (u_fixed = (1.0, 2.0, 0.5))
    disc_only_frontier = solve_discrete_only_fixed_v2(tier)

    # Check strict dominance: every discrete-only Pareto point is strictly dominated by some MINLP point
    strictly_dom = len(disc_only_frontier) > 0 and all(
        any(dominates_v2(m, d) for m in frontier) for d in disc_only_frontier
    )

    greedy = solve_greedy_top1_v2(tier)

    return SolveReportV2(
        tier_id=tier.id,
        tier_name=tier.name,
        pareto_frontier=frontier,
        discrete_only_frontier=disc_only_frontier,
        total_search_space=total_space,
        nodes_visited=nodes_visited,
        pruned_conflict=pruned_conflict,
        pruned_resource=pruned_resource,
        pruned_dominance=pruned_dominance,
        feasible_discrete_count=feasible_discrete_count,
        greedy_top1=greedy,
        minlp_strictly_dominates_discrete=strictly_dom,
    )


# ---------------------------------------------------------------------------
# Exact Brute-Force MINLP Reference Oracle & Baselines
# ---------------------------------------------------------------------------

def solve_brute_force_minlp_v2(tier: HardwareTierV2) -> List[StackMetricsV2]:
    """Exhaustive brute-force MINLP oracle for 100% completeness verification."""
    from itertools import product

    buckets = get_tier_candidates_v2(tier)
    all_pts: List[StackMetricsV2] = []
    for combo in product(*buckets):
        if check_guardrails_v2(combo, tier, partial=False):
            continue
        if min(t.accuracy_score for t in combo) < tier.accuracy_floor - 1e-9:
            continue
        if min(t.slo_score for t in combo) < tier.slo_floor - 1e-9:
            continue
        all_pts.extend(optimize_continuous_inner(combo, tier))
    return filter_pareto_v2(all_pts)


def solve_discrete_only_fixed_v2(tier: HardwareTierV2) -> List[StackMetricsV2]:
    """Exact discrete-only Pareto frontier at fixed parameters u_fixed = (1.0, 2.0, 0.5)."""
    from itertools import product

    u_fixed = ContinuousParams(*FIXED_CONTINUOUS_PARAMS)
    buckets = get_tier_candidates_v2(tier)
    feasible: List[StackMetricsV2] = []
    for combo in product(*buckets):
        m = evaluate_stack_v2(combo, tier, u_fixed, profile="discrete_fixed")
        if m.is_feasible:
            feasible.append(m)
    return filter_pareto_v2(feasible)


def solve_greedy_top1_v2(tier: HardwareTierV2) -> StackMetricsV2:
    """Adversarial unconstrained Greedy Top-1 composer (picks max stage speedup per category)."""
    buckets = get_tier_candidates_v2(tier)
    chosen: List[TechniqueV2] = []
    for cands in buckets:
        best = max(cands, key=lambda t: (max(t.stage_speedups.values()), t.id))
        chosen.append(best)
    return evaluate_stack_v2(chosen, tier, ContinuousParams(*FIXED_CONTINUOUS_PARAMS), profile="greedy_top1")


# ---------------------------------------------------------------------------
# Individual Verification of All 28 Guardrails (C1-C28)
# ---------------------------------------------------------------------------

def verify_all_28_guardrails() -> Dict[str, bool]:
    """Verify every single guardrail C1-C28 individually triggers on an adversarial stack."""
    t1 = HARDWARE_TIERS_V2["tier1_edge_robotics"]
    t2 = HARDWARE_TIERS_V2["tier2_single_b200"]
    t3 = HARDWARE_TIERS_V2["tier3_rack_8xb200_pim"]
    t4 = HARDWARE_TIERS_V2["tier4_nvl72_liquid_120kw"]
    t5 = HARDWARE_TIERS_V2["tier5_cluster_16k_ocs"]
    t6 = HARDWARE_TIERS_V2["tier6_geowan_byzantine"]

    def _dummy(tid: str, tags: FrozenSet[str], regs: int = 0, smem: float = 0.0, tmem: int = 0) -> TechniqueV2:
        return TechniqueV2(
            id=tid, name=tid, lab="test", category="test",
            supported_tiers=ALL_TIERS_V2, stage_speedups={},
            regs_per_thread=regs, smem_kb=smem, tmem_cols=tmem, tags=tags,
        )

    cases: Dict[str, Tuple[Sequence[TechniqueV2], HardwareTierV2]] = {
        "C1": ([_dummy("c1", frozenset({"monolithic_mpk"}), regs=212)], t6),
        "C2": ([TECHNIQUES_V2["curvetq_zero_rot"]], t2),
        "C3": ([_dummy("c3", frozenset({"perm_kv_eviction"}))], t2),
        "C4": ([_dummy("c4", frozenset({"dualpipe_2x"}))], t5),
        "C5": ([TECHNIQUES_V2["gemmini_ksplit_os"]], t1),
        "C6": ([TECHNIQUES_V2["tmac_lut_gemv"]], t3),
        "C7": ([_dummy("c7", frozenset({"teacache_4step"}))], t1),
        "C8": ([TECHNIQUES_V2["sync_vlm_noaec_window32"]], t1),
        "C9": ([TECHNIQUES_V2["nvfp4_raw_grads"]], t5),
        "C10": ([TECHNIQUES_V2["rawloss_exp3_unfloored"]], t6),
        "C11": ([_dummy("c11", frozenset({"coupled_rope_mla"}))], t3),
        "C12": ([TECHNIQUES_V2["static_power_cap"]], t2),
        "C13": ([_dummy("c13", frozenset({"pure_swa_deltanet"}))], t2),
        "C14": ([TECHNIQUES_V2["uncoord_soap_undamped_t24"]], t5),
        "C15": ([TECHNIQUES_V2["stw_mems_ocs_hopring"]], t5),
        "C16": ([_dummy("c16", frozenset({"blocking_nvme_4kb"}))], t3),
        "C17": ([TECHNIQUES_V2["unguarded_jit_bp1_pool"]], t2),
        "C18": ([TECHNIQUES_V2["static_crc_perturn_gc_avg_lora"]], t3),
        "C19": ([TECHNIQUES_V2["tmem_overflow_768"]], t2),
        "C20": ([TECHNIQUES_V2["uncoord_soap_undamped_t24"]], t5),
        "C21": ([TECHNIQUES_V2["unbudgeted_cxl_largeb_pim"]], t3),
        "C22": ([TECHNIQUES_V2["unbudgeted_cxl_largeb_pim"]], t3),
        "C23": ([TECHNIQUES_V2["uncoal_4kb_tee_doorbell_storm"]], t4),
        "C24": ([TECHNIQUES_V2["zns_mixed_lifetime_gc"]], t4),
        "C25": ([TECHNIQUES_V2["reactive_prochot_120kw"]], t4),
        "C26": ([TECHNIQUES_V2["full_bidir_diff_nokv"]], t2),
        "C27": ([TECHNIQUES_V2["uncal_dpo_raw_is_selfplay"]], t5),
        "C28": ([TECHNIQUES_V2["o_n3_pairformer_static_zigzag"]], t4),
    }

    results: Dict[str, bool] = {}
    for gid, (stack, tier) in cases.items():
        vids = {v.guardrail_id for v in check_guardrails_v2(stack, tier, partial=False)}
        results[gid] = gid in vids
    return results
