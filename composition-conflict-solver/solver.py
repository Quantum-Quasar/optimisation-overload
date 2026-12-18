"""Formal Constraint-Satisfaction & Multi-Objective Pareto Stack Solver (StackCSP-Pareto).

Encodes optimization techniques from the 58 verified labs in `optimisation-overload`,
all 14 Verified Stacks, and all 18 Collision Guardrails (C1-C18) from
`knowledge/COMPOSITION.md` as explicit boolean + numerical resource constraints.

Solves exact conflict-free Pareto-optimal stacks across 5 concrete hardware tiers:
  1. Edge / Workstation CPU (Sapphire Rapids AVX-512 / ARM, 1-8 sockets)
  2. Single-GPU Server (1x H100-SXM5 80GB)
  3. Single-Node Serving/Training Rack (8x H100-SXM5 & 8x B200-SXM)
  4. Large-Scale Cluster (128x B200-SXM / 16K x B200-SXM)
  5. Geo-Distributed Multi-Region WAN (4x 256 H100 over 1G/10G/100G WAN)

Implements:
  - StackCSP-Pareto: Branch-and-Bound with conflict-clause pruning, monotone resource
    pruning, optimistic Pareto dominance pruning, and sub-additive Amdahl bottleneck modeling.
  - Exhaustive brute-force oracle for exact completeness verification.
  - Adversarial GreedyTop1Composer & GreedyFeasibleComposer baselines demonstrating
    C1-C18 violations and Pareto sub-optimality.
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


@dataclass(frozen=True)
class Technique:
    """Single optimization technique grounded in a verified repo lab."""
    id: str
    name: str
    lab: str
    category: str
    supported_tiers: FrozenSet[str]
    stage_speedups: Dict[str, float]
    memory_factor: float = 1.0          # Multiplier on base KV/state HBM
    extra_hbm_gb: float = 0.0           # Additive HBM footprint (GB/GPU)
    regs_per_thread: int = 0            # Additive register pressure
    smem_kb: float = 0.0                # Additive SMEM usage (KB/SM)
    power_factor: float = 1.0           # Multiplier on GPU/node power draw
    cost_factor: float = 1.0            # Multiplier on $/hr (e.g. hot spares / wafer capex)
    ettr_factor: float = 1.0            # Effective Training Time Ratio / uptime multiplier
    accuracy_score: float = 1.0         # Recall / accuracy / loss-parity score (1.0 = exact)
    slo_score: float = 1.0              # SLO attainment factor (1.0 = meets SLO)
    comm_reduction: float = 1.0         # Network traffic reduction factor
    tags: FrozenSet[str] = field(default_factory=frozenset)
    is_baseline: bool = False
    is_hazardous: bool = False


@dataclass(frozen=True)
class HardwareTier:
    """Concrete hardware & workload deployment tier."""
    id: str
    name: str
    hardware_spec: str
    workload_type: str                  # "inference" | "training"
    num_devices: int
    base_throughput: float              # Baseline tok/s (inference) or TFLOPS/goodput (training)
    base_hbm_gb: float                  # Baseline KV/model-state HBM per device (GB)
    hbm_cap_gb: float                   # Hard HBM/RAM capacity per device (GB)
    reg_cap: int                        # Max regs/thread before occupancy/spill cliff
    smem_cap_kb: float                  # Max SMEM per SM (KB)
    base_power_w: float                 # Baseline active power (W total for tier)
    power_cap_w: float                  # Hard rack/node power cap (W)
    base_cost_per_hr: float             # Baseline $/hr for tier
    batch_size: int                     # Operating batch size B
    context_len: int                    # Operating sequence length L
    wan_bw_gbps: float                  # Inter-region / network bandwidth (Gbps)
    has_12sigma_outliers: bool          # Whether workload exhibits +-12sigma outliers
    diurnal_swing: bool                 # Whether serving traffic has diurnal RAG<->Reasoning swing
    grammar_constrained: bool           # Whether structured JSON/CFG decoding is active
    ood_shift: bool                     # Whether OOD distribution shift is present
    accuracy_floor: float               # Minimum acceptable accuracy/recall parity
    slo_floor: float                    # Minimum acceptable SLO / ETTR attainment
    stage_weights: Dict[str, float]     # Amdahl baseline stage time fractions (sum = 1.0)
    active_categories: Tuple[str, ...]  # Ordered decision categories for this tier


@dataclass(frozen=True)
class GuardrailViolation:
    """Record of a single C1-C18 guardrail or hardware cap violation."""
    guardrail_id: str
    severity: str
    mechanism: str


@dataclass(frozen=True)
class StackMetrics:
    """Evaluated multi-objective metrics for a candidate stack."""
    stack_ids: Tuple[str, ...]
    tier_id: str
    throughput: float                   # Higher is better (tok/s or effective goodput)
    cost_per_1m_tok: float              # Lower is better ($/1M tok)
    joules_per_tok: float               # Lower is better (J/tok)
    amdahl_speedup: float               # Sub-additive Amdahl speedup
    naive_product_speedup: float        # Naive multiplicative product (for overprediction audit)
    hbm_gb: float
    regs_per_thread: int
    smem_kb: float
    power_w: float
    accuracy_score: float
    slo_score: float
    ettr: float
    violations: Tuple[GuardrailViolation, ...]

    @property
    def is_feasible(self) -> bool:
        return len(self.violations) == 0


@dataclass
class SolveReport:
    """Summary of a StackCSP-Pareto solver run on one hardware tier."""
    tier_id: str
    tier_name: str
    pareto_frontier: List[StackMetrics]
    total_search_space: int
    nodes_visited: int
    pruned_conflict: int
    pruned_resource: int
    pruned_dominance: int
    feasible_count: int
    greedy_top1: StackMetrics
    greedy_feasible: Optional[StackMetrics]
    solve_time_ms: float


# ---------------------------------------------------------------------------
# Hardware Tiers (5 Concrete Tiers)
# ---------------------------------------------------------------------------

HARDWARE_TIERS: Dict[str, HardwareTier] = {
    "tier1_edge_cpu": HardwareTier(
        id="tier1_edge_cpu",
        name="Tier 1: Edge / Workstation CPU",
        hardware_spec="Sapphire Rapids AVX-512 / ARM (2-socket, 48 KiB L1d, 64 GB RAM)",
        workload_type="inference",
        num_devices=2,
        base_throughput=18.5,           # tok/s FP32/BF16 SIMD baseline on 7B-8B
        base_hbm_gb=24.0,
        hbm_cap_gb=64.0,
        reg_cap=256,
        smem_cap_kb=48.0,               # 48 KiB L1d LUT budget (C6)
        base_power_w=280.0,
        power_cap_w=350.0,
        base_cost_per_hr=0.85,
        batch_size=2,
        context_len=8192,
        wan_bw_gbps=10.0,
        has_12sigma_outliers=True,
        diurnal_swing=False,
        grammar_constrained=True,
        ood_shift=False,
        accuracy_floor=0.96,
        slo_floor=0.95,
        stage_weights={
            "compute_gemm": 0.52,
            "attn_kv": 0.22,
            "launch_sync": 0.04,
            "sampling_spec": 0.10,
            "comm_network": 0.02,
            "offload_io": 0.10,
            "opt_conv": 0.00,
        },
        active_categories=(
            "gemm_kernel",
            "attention_kv",
            "precision_quant",
            "sampling_spec",
            "offload_sidecar",
            "multimodal_codec",
        ),
    ),
    "tier2_single_h100": HardwareTier(
        id="tier2_single_h100",
        name="Tier 2: Single-GPU Server (1x H100-SXM5 80GB)",
        hardware_spec="1x NVIDIA H100-SXM5 80GB (168 reg cliff, 228 KB SMEM, 700 W TDP)",
        workload_type="inference",
        num_devices=1,
        base_throughput=95.0,           # tok/s B=8 eager baseline on 8B-70B-Q4
        base_hbm_gb=68.0,
        hbm_cap_gb=80.0,
        reg_cap=168,                    # Exact Hopper warp-group occupancy cliff (C1)
        smem_cap_kb=228.0,              # Exact Hopper SMEM cap (C17)
        base_power_w=640.0,
        power_cap_w=700.0,
        base_cost_per_hr=3.50,
        batch_size=8,
        context_len=32768,
        wan_bw_gbps=100.0,
        has_12sigma_outliers=True,
        diurnal_swing=False,
        grammar_constrained=True,
        ood_shift=True,
        accuracy_floor=0.97,
        slo_floor=0.95,
        stage_weights={
            "compute_gemm": 0.36,
            "attn_kv": 0.34,
            "launch_sync": 0.10,
            "sampling_spec": 0.10,
            "comm_network": 0.02,
            "offload_io": 0.08,
            "opt_conv": 0.00,
        },
        active_categories=(
            "gemm_kernel",
            "attention_kv",
            "precision_quant",
            "sampling_spec",
            "offload_sidecar",
            "agentic_cascade",
            "energy_power",
        ),
    ),
    "tier3_single_node_rack": HardwareTier(
        id="tier3_single_node_rack",
        name="Tier 3: Single-Node Rack (8x B200-SXM / 8x H100-SXM5)",
        hardware_spec="8x B200-SXM (180 GB HBM3e/GPU, 6.0 kW GPU rack cap, 1.8 TB/s NVLink)",
        workload_type="inference",
        num_devices=8,
        base_throughput=820.0,          # tok/s 671B-MoE / 70B dense serving baseline
        base_hbm_gb=155.0,              # Per-GPU baseline HBM footprint at 64K-128K RAG
        hbm_cap_gb=180.0,
        reg_cap=240,                    # Blackwell TMEM relaxed register ceiling (C1)
        smem_cap_kb=228.0,
        base_power_w=5800.0,
        power_cap_w=6000.0,             # 6.0 kW rack GPU power cap
        base_cost_per_hr=48.0,
        batch_size=32,                  # High-batch serving (triggers C6/C12 if naive)
        context_len=65536,
        wan_bw_gbps=400.0,
        has_12sigma_outliers=True,
        diurnal_swing=True,             # Diurnal RAG<->Reasoning swing (C11)
        grammar_constrained=True,
        ood_shift=True,
        accuracy_floor=0.97,
        slo_floor=0.95,
        stage_weights={
            "compute_gemm": 0.30,
            "attn_kv": 0.32,
            "launch_sync": 0.06,
            "sampling_spec": 0.10,
            "comm_network": 0.12,
            "offload_io": 0.10,
            "opt_conv": 0.00,
        },
        active_categories=(
            "gemm_kernel",
            "attention_kv",
            "sampling_spec",
            "serving_routing",
            "offload_sidecar",
            "agentic_cascade",
            "energy_power",
        ),
    ),
    "tier4_large_cluster": HardwareTier(
        id="tier4_large_cluster",
        name="Tier 4: Large-Scale Cluster (128x-16Kx B200-SXM)",
        hardware_spec="16,384x B200-SXM (180 GB HBM3e/GPU, 400G/800G IB, 16 MW cap)",
        workload_type="training",
        num_devices=16384,
        base_throughput=480000.0,       # Effective cluster tok/s baseline (ZeRO-3 + AdamW + Sync PFS)
        base_hbm_gb=162.0,              # Per-GPU baseline model+opt+act HBM (tight headroom)
        hbm_cap_gb=180.0,
        reg_cap=240,
        smem_cap_kb=228.0,
        base_power_w=14.8e6,            # 14.8 MW active
        power_cap_w=16.0e6,             # 16.0 MW hard cap
        base_cost_per_hr=98304.0,       # $6/GPU-hr * 16,384
        batch_size=2048,
        context_len=131072,
        wan_bw_gbps=400.0,
        has_12sigma_outliers=True,
        diurnal_swing=False,
        grammar_constrained=False,
        ood_shift=False,
        accuracy_floor=0.98,
        slo_floor=0.90,                 # ETTR >= 90% at 16K-100K GPUs
        stage_weights={
            "compute_gemm": 0.34,
            "attn_kv": 0.14,
            "launch_sync": 0.02,
            "sampling_spec": 0.00,
            "comm_network": 0.24,
            "offload_io": 0.08,
            "opt_conv": 0.18,
        },
        active_categories=(
            "precision_quant",
            "training_opt",
            "parallel_fsdp",
            "comms_collectives",
            "fault_tolerance",
            "attention_kv",
        ),
    ),
    "tier5_geo_wan": HardwareTier(
        id="tier5_geo_wan",
        name="Tier 5: Geo-Distributed Multi-Region WAN (4x 256 H100)",
        hardware_spec="4x 256 H100-SXM5 (1,024 GPUs) over 10 Gbps inter-region WAN",
        workload_type="training",
        num_devices=1024,
        base_throughput=22000.0,        # Effective tok/s (WAN-choked AllReduce baseline)
        base_hbm_gb=71.0,
        hbm_cap_gb=80.0,
        reg_cap=168,
        smem_cap_kb=228.0,
        base_power_w=680000.0,
        power_cap_w=716800.0,           # 700 W * 1024
        base_cost_per_hr=3584.0,        # $3.50/GPU-hr * 1024
        batch_size=1024,
        context_len=32768,
        wan_bw_gbps=10.0,               # 10G WAN bottleneck (1G/10G/100G sweep)
        has_12sigma_outliers=True,
        diurnal_swing=False,
        grammar_constrained=False,
        ood_shift=False,
        accuracy_floor=0.98,
        slo_floor=0.90,
        stage_weights={
            "compute_gemm": 0.14,
            "attn_kv": 0.06,
            "launch_sync": 0.01,
            "sampling_spec": 0.00,
            "comm_network": 0.64,       # WAN-dominated!
            "offload_io": 0.05,
            "opt_conv": 0.10,
        },
        active_categories=(
            "precision_quant",
            "training_opt",
            "parallel_fsdp",
            "comms_collectives",
            "fault_tolerance",
            "data_tokenizer",
        ),
    ),
}


# ---------------------------------------------------------------------------
# Verified Optimization Technique Catalog (Grounded in 58 Labs & COMPOSITION.md)
# ---------------------------------------------------------------------------

ALL_TIERS = frozenset(HARDWARE_TIERS.keys())
INFER_TIERS = frozenset({"tier1_edge_cpu", "tier2_single_h100", "tier3_single_node_rack"})
GPU_INFER_TIERS = frozenset({"tier2_single_h100", "tier3_single_node_rack"})
TRAIN_TIERS = frozenset({"tier4_large_cluster", "tier5_geo_wan"})


def _build_techniques() -> Dict[str, Technique]:
    items: List[Technique] = [
        # --- 1. GEMM & Kernel Execution ---
        Technique(
            id="gemm_baseline",
            name="Baseline Eager / cuBLAS GEMM",
            lab="mpk-megakernel-sched",
            category="gemm_kernel",
            supported_tiers=INFER_TIERS,
            stage_speedups={"compute_gemm": 1.0, "launch_sync": 1.0},
            regs_per_thread=96,
            smem_kb=64.0,
            is_baseline=True,
        ),
        Technique(
            id="tmac_lut_gemv",
            name="T-MAC SIMD LUT GEMV (1-bit/1.58-bit, B<=3)",
            lab="tmac-lut-gemv-kernel",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier1_edge_cpu", "tier3_single_node_rack"}),
            stage_speedups={"compute_gemm": 5.82, "launch_sync": 1.15},
            memory_factor=0.32,
            smem_kb=32.0,               # Fits 48 KiB L1d at B<=3
            power_factor=0.82,
            tags=frozenset({"tmac_lut"}),
        ),
        Technique(
            id="gemmini_ws_subarray",
            name="Adaptive WS Sub-Arrays + XOR-Swizzle + Online FWHT",
            lab="gemmini-subarray-dequant",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier1_edge_cpu"}),
            stage_speedups={"compute_gemm": 3.62, "launch_sync": 1.10},
            memory_factor=0.40,
            smem_kb=24.0,
            power_factor=0.68,          # 39% lower MXFP4 dequant energy
            tags=frozenset({"ws_subarray", "has_fwht"}),
        ),
        Technique(
            id="gemmini_ksplit_os",
            name="Gemmini K-Split OS (Collides C5 at T>=2)",
            lab="gemmini-subarray-dequant",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier1_edge_cpu"}),
            stage_speedups={"compute_gemm": 6.20, "launch_sync": 1.10},  # Looks tempting to greedy at T=1
            memory_factor=0.40,
            smem_kb=24.0,
            tags=frozenset({"ksplit_os"}),
            is_hazardous=True,
        ),
        Technique(
            id="mpk_4way_safe",
            name="H100 4-Way Attn-Safe Sub-MPK (<=160 regs) + DP Bucketizer",
            lab="mpk-megakernel-sched",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier2_single_h100"}),
            stage_speedups={"compute_gemm": 1.49, "launch_sync": 2.80},
            regs_per_thread=156,        # <= 160 safe below 168 cliff (C1)
            smem_kb=160.0,
            power_factor=0.96,
            tags=frozenset({"safe_sub_mpk"}),
        ),
        Technique(
            id="adastage_pingpong_fa3",
            name="AdaStage-PingPong (S<=4) + L2-WaveSwizzle + setmaxnreg(40,232)",
            lab="cuda-persistent-warp-spec",
            category="gemm_kernel",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"compute_gemm": 3.02, "launch_sync": 2.40},
            regs_per_thread=152,        # Safe with setmaxnreg(40,232)
            smem_kb=208.0,              # <= 228 KB S_max=4 (C17)
            power_factor=0.98,
            tags=frozenset({"adastage_safe", "has_setmaxnreg"}),
        ),
        Technique(
            id="mpk_monolithic_spill",
            name="Monolithic Megakernel + Inline Sampling (208+ regs, C1)",
            lab="mpk-megakernel-sched",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier2_single_h100"}),
            stage_speedups={"compute_gemm": 3.90, "launch_sync": 5.00},  # Idealized greedy bait
            regs_per_thread=212,        # Trips Hopper 168/184 reg cliff -> 6.05x spill!
            smem_kb=216.0,
            tags=frozenset({"monolithic_mpk", "fused_sampling_inline"}),
            is_hazardous=True,
        ),
        Technique(
            id="overalloc_smem_ring",
            name="Over-Allocated S=5 SMEM Ring without setmaxnreg (C17)",
            lab="cuda-persistent-warp-spec",
            category="gemm_kernel",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"compute_gemm": 3.65, "launch_sync": 2.60},
            regs_per_thread=160,
            smem_kb=256.0,              # Exceeds 228 KB SMEM -> -46.2% crash (C17)
            tags=frozenset({"smem_overflow_s5"}),
            is_hazardous=True,
        ),
        Technique(
            id="monarch_posthoc",
            name="Post-Hoc Monarch Factorization on Dense Weights (C6)",
            lab="structured-linear-monarch",
            category="gemm_kernel",
            supported_tiers=frozenset({"tier3_single_node_rack"}),
            stage_speedups={"compute_gemm": 4.81, "launch_sync": 1.10},
            regs_per_thread=128,
            smem_kb=128.0,
            accuracy_score=0.52,        # 88.65% Frobenius error (C6)
            tags=frozenset({"posthoc_monarch"}),
            is_hazardous=True,
        ),

        # --- 2. Attention & KV Cache ---
        Technique(
            id="attn_baseline_gqa8",
            name="Baseline GQA-8 FP16 FlashAttention-2",
            lab="mla-nsa-attention-lab",
            category="attention_kv",
            supported_tiers=ALL_TIERS,
            stage_speedups={"attn_kv": 1.0},
            memory_factor=1.0,
            is_baseline=True,
        ),
        Technique(
            id="kivi2b_quest",
            name="KIVI-2b + Quest (G=P=32, 5.71x KV, 1.00 NIAH)",
            lab="kv-eviction-quant-lab",
            category="attention_kv",
            supported_tiers=INFER_TIERS,
            stage_speedups={"attn_kv": 3.85},
            memory_factor=0.175,        # 5.71x KV capacity compression
            power_factor=0.92,
            accuracy_score=0.992,
            tags=frozenset({"kivi_quest"}),
        ),
        Technique(
            id="mla_nsa_absorbed",
            name="Absorbed Decoupled-RoPE MLA + AdaGroup-MLA-NSA + RoPE-Bound",
            lab="mla-nsa-attention-lab",
            category="attention_kv",
            supported_tiers=frozenset({"tier2_single_h100", "tier3_single_node_rack", "tier4_large_cluster"}),
            stage_speedups={"attn_kv": 5.40},
            memory_factor=0.281,        # 3.56x KV cut vs GQA-8
            comm_reduction=3.56,        # Multiplies into PD transfer & CP ring!
            power_factor=0.90,
            accuracy_score=1.0,
            tags=frozenset({"absorbed_mla", "decoupled_rope", "mla_kv"}),
        ),
        Technique(
            id="sa_fmm_attn",
            name="SA-FMM-Attn + RoPE-Bound-NSA (Subquadratic 64K-256K)",
            lab="subquadratic-kernel-attn",
            category="attention_kv",
            supported_tiers=frozenset({"tier3_single_node_rack", "tier4_large_cluster"}),
            stage_speedups={"attn_kv": 6.20},
            memory_factor=0.35,
            accuracy_score=0.997,
            tags=frozenset({"sa_fmm"}),
        ),
        Technique(
            id="jamba_hybrid_125",
            name="Jamba 12.5% Global Attn / SSM Hybrid (1.0 NIAH)",
            lab="ssm-hybrid-state-routing",
            category="attention_kv",
            supported_tiers=frozenset({"tier1_edge_cpu", "tier2_single_h100"}),
            stage_speedups={"attn_kv": 4.10},
            memory_factor=0.22,
            power_factor=0.88,
            accuracy_score=0.995,
            tags=frozenset({"jamba_hybrid"}),
        ),
        Technique(
            id="h2o_perm_evict",
            name="H2O / SnapKV Permanent Eviction (0.00 NIAH, C3)",
            lab="kv-eviction-quant-lab",
            category="attention_kv",
            supported_tiers=INFER_TIERS,
            stage_speedups={"attn_kv": 6.50},
            memory_factor=0.15,
            accuracy_score=0.45,        # 0.00 NIAH recall on multi-turn (C3)
            tags=frozenset({"perm_kv_eviction"}),
            is_hazardous=True,
        ),
        Technique(
            id="coupled_rope_mla",
            name="Coupled-RoPE Materialized MLA (49.4x slowdown, C11)",
            lab="mla-nsa-attention-lab",
            category="attention_kv",
            supported_tiers=frozenset({"tier3_single_node_rack", "tier4_large_cluster"}),
            stage_speedups={"attn_kv": 7.10},  # Bait if ignoring unabsorbed materialization
            memory_factor=0.28,
            accuracy_score=0.60,        # 3.9892 logit error (C11)
            tags=frozenset({"coupled_rope_mla"}),
            is_hazardous=True,
        ),
        Technique(
            id="pure_swa_deltanet",
            name="Pure SWA / Pure DeltaNet (0.0-0.56 Multi-Needle, C13)",
            lab="ssm-hybrid-state-routing",
            category="attention_kv",
            supported_tiers=frozenset({"tier1_edge_cpu", "tier2_single_h100"}),
            stage_speedups={"attn_kv": 7.40},
            memory_factor=0.12,
            accuracy_score=0.56,        # Fails N=64 multi-needle retrieval (C13)
            tags=frozenset({"pure_swa_deltanet"}),
            is_hazardous=True,
        ),

        # --- 3. Precision & Quantization / Sparsity ---
        Technique(
            id="prec_bf16_baseline",
            name="BF16 / FP16 Baseline Precision",
            lab="fp8-fp4-microscaling-formats",
            category="precision_quant",
            supported_tiers=ALL_TIERS,
            stage_speedups={"compute_gemm": 1.0},
            memory_factor=1.0,
            is_baseline=True,
        ),
        Technique(
            id="nvfp4_mxfp8_grads",
            name="NVFP4 (E4M3-B16) + MXFP8-E4M3 Grads (0.0% UF)",
            lab="fp8-fp4-microscaling-formats",
            category="precision_quant",
            supported_tiers=frozenset({"tier2_single_h100", "tier4_large_cluster", "tier5_geo_wan"}),
            stage_speedups={"compute_gemm": 2.35},
            memory_factor=0.58,
            power_factor=0.88,
            accuracy_score=0.996,
            tags=frozenset({"nvfp4_safe", "mxfp8_grads", "has_fwht"}),
        ),
        Technique(
            id="mxfp4_had32_safe",
            name="MXFP4 2D Block-32x32 + Dual-Axis Hadamard + Bwd-SR",
            lab="mxfp4-hadamard-training",
            category="precision_quant",
            supported_tiers=frozenset({"tier1_edge_cpu", "tier2_single_h100", "tier4_large_cluster", "tier5_geo_wan"}),
            stage_speedups={"compute_gemm": 2.15},
            memory_factor=0.55,
            power_factor=0.84,
            accuracy_score=0.995,
            tags=frozenset({"mxfp4_had32", "has_fwht"}),
        ),
        Technique(
            id="exact_t24_hystste",
            name="ExactT24-HystSTE (Exact 90-Pattern 2:4 + Support Lock)",
            lab="sparse-training-rigl-24",
            category="precision_quant",
            supported_tiers=frozenset({"tier4_large_cluster", "tier5_geo_wan"}),
            stage_speedups={"compute_gemm": 1.35},
            memory_factor=0.72,
            power_factor=0.91,
            accuracy_score=0.992,
            tags=frozenset({"exact_t24"}),
        ),
        Technique(
            id="curvetq_zero_rot",
            name="Zero-Rotation CurveTQ-LDL (25.1x MSE blowup on +-12s, C2)",
            lab="trellis-rate-distortion",
            category="precision_quant",
            supported_tiers=frozenset({"tier1_edge_cpu", "tier2_single_h100"}),
            stage_speedups={"compute_gemm": 2.85},  # Greedy bait
            memory_factor=0.45,
            accuracy_score=0.62,        # 25.1x MSE collapse on +-12sigma (C2)
            tags=frozenset({"curvetq_no_rot"}),
            is_hazardous=True,
        ),
        Technique(
            id="nvfp4_raw_grads",
            name="Tensor-wise FP8-E4M3 / NVFP4 Grads (35.4% Underflow, C9)",
            lab="fp8-fp4-microscaling-formats",
            category="precision_quant",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"compute_gemm": 2.65},  # Greedy bait
            memory_factor=0.50,
            accuracy_score=0.65,        # 30.6%-35.4% grad underflow (C9)
            tags=frozenset({"raw_fp4_grads"}),
            is_hazardous=True,
        ),
        Technique(
            id="greedy_t24_undamped",
            name="Naive Greedy T24 + Un-damped STE (15.89% Deadlocks, C17)",
            lab="sparse-training-rigl-24",
            category="precision_quant",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"compute_gemm": 2.55},
            memory_factor=0.68,
            accuracy_score=0.55,        # 15.89% dead blocks, 7.26% thrashing (C17)
            tags=frozenset({"greedy_t24"}),
            is_hazardous=True,
        ),

        # --- 4. Sampling & Speculative Decoding ---
        Technique(
            id="samp_baseline_ar",
            name="Baseline Autoregressive Sampling",
            lab="fused-topp-xgrammar",
            category="sampling_spec",
            supported_tiers=INFER_TIERS,
            stage_speedups={"sampling_spec": 1.0},
            is_baseline=True,
        ),
        Technique(
            id="fused_topp_isolated",
            name="Isolated Fused Top-p/XGrammar Async (SUBTILE=128, TVD=0)",
            lab="fused-topp-xgrammar",
            category="sampling_spec",
            supported_tiers=INFER_TIERS,
            stage_speedups={"sampling_spec": 3.40},
            power_factor=0.98,
            accuracy_score=1.0,
            tags=frozenset({"xgrammar_async", "isolated_sampling"}),
        ),
        Technique(
            id="adaptive_eagle3_grammar",
            name="Batch-Adaptive EAGLE-3 Tree (N(B)<B*) + Grammar-Pruned SpecDec",
            lab="speculative-tree-medusa-eagle",
            category="sampling_spec",
            supported_tiers=INFER_TIERS,
            stage_speedups={"sampling_spec": 5.60, "compute_gemm": 1.25},
            extra_hbm_gb=1.8,
            power_factor=1.02,
            accuracy_score=1.0,         # Exact on-policy (TVD = 7.22e-17)
            tags=frozenset({"adaptive_eagle3", "grammar_pruned_specdec", "specdec_active"}),
        ),
        Technique(
            id="static_n64_specdec",
            name="Static N=64 SpecDec Tree (Collides C12 at B>=16)",
            lab="speculative-tree-medusa-eagle",
            category="sampling_spec",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"sampling_spec": 6.40, "compute_gemm": 1.35},  # Bait for greedy
            extra_hbm_gb=3.2,
            power_factor=1.12,
            tags=frozenset({"static_n64_tree", "specdec_active"}),
            is_hazardous=True,
        ),
        Technique(
            id="unconstrained_specdec_grammar",
            name="Unconstrained SpecDec under 99% Grammar Sparsity (0.65x, C18)",
            lab="fsm-cfg-constrained-overhead",
            category="sampling_spec",
            supported_tiers=INFER_TIERS,
            stage_speedups={"sampling_spec": 6.10},  # Bait ignoring rejection rate
            accuracy_score=0.98,
            slo_score=0.65,             # Regresses 0.65x-0.79x (C18)
            tags=frozenset({"unconstrained_specdec"}),
            is_hazardous=True,
        ),

        # --- 5. Serving Routing (PD Disaggregation) ---
        Technique(
            id="routing_static_44",
            name="Static 4:4 PD Disaggregation (0.2%-17.1% Diurnal SLO, C11)",
            lab="disaggregated-pd-routing",
            category="serving_routing",
            supported_tiers=frozenset({"tier3_single_node_rack"}),
            stage_speedups={"comm_network": 1.80},
            slo_score=0.17,             # Collapses under diurnal swing (C11)
            tags=frozenset({"static_pd_44"}),
            is_hazardous=True,
        ),
        Technique(
            id="routing_colocated_baseline",
            name="Colocated Serving Baseline",
            lab="disaggregated-pd-routing",
            category="serving_routing",
            supported_tiers=frozenset({"tier3_single_node_rack"}),
            stage_speedups={"comm_network": 1.0},
            is_baseline=True,
        ),
        Technique(
            id="dynamic_pd_mooncake",
            name="Layer-Wise Pipelined Dynamic PD + Mooncake KV Pool (98.6% SLO)",
            lab="disaggregated-pd-routing",
            category="serving_routing",
            supported_tiers=frozenset({"tier3_single_node_rack"}),
            stage_speedups={"comm_network": 4.20, "offload_io": 1.35},
            slo_score=0.986,
            power_factor=0.97,
            tags=frozenset({"dynamic_pd_mooncake"}),
        ),

        # --- 6. Offload, Tiering & Sidecar ---
        Technique(
            id="offload_baseline",
            name="No Offload / Baseline Local Storage",
            lab="kv-tiering-cxl-nvme",
            category="offload_sidecar",
            supported_tiers=INFER_TIERS,
            stage_speedups={"offload_io": 1.0},
            is_baseline=True,
        ),
        Technique(
            id="tiergate_kv_lora_safe",
            name="Lookahead-CN-Belady + TierGate-KV (2MB) + RankCoalesce-LoRA",
            lab="kv-tiering-cxl-nvme",
            category="offload_sidecar",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"offload_io": 2.45, "compute_gemm": 1.12},
            memory_factor=0.78,
            slo_score=1.0,
            tags=frozenset({"tiergate_2mb", "rankcoalesce_lora"}),
        ),
        Technique(
            id="engram_hybrid_wand_cpu",
            name="Engram AVX-512 IFMA + Hybrid-WAND Co-Clustered Retrieval Sidecar",
            lab="hybrid-wand-bounds",
            category="offload_sidecar",
            supported_tiers=frozenset({"tier1_edge_cpu", "tier2_single_h100"}),
            stage_speedups={"offload_io": 4.20},
            extra_hbm_gb=0.0,           # Runs orthogonally on host CPU!
            power_factor=0.96,
            accuracy_score=1.0,         # 0 false skips
            tags=frozenset({"engram_wand_sidecar"}),
        ),
        Technique(
            id="blocking_nvme_unbounded_lora",
            name="Blocking 4KB NVMe KV + Unbounded Affinity LoRA + LRU (C16)",
            lab="lora-multi-tenant-serving",
            category="offload_sidecar",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"offload_io": 3.10},  # Bait ignoring p99 blowup
            memory_factor=0.65,
            slo_score=0.01,             # 253 ms ITL / 5,772 ms TTFT (0.9% SLO, C16)
            tags=frozenset({"blocking_nvme_4kb", "unbounded_lora"}),
            is_hazardous=True,
        ),
        Technique(
            id="wafer_sram_offwafer",
            name="Wafer-SRAM Off-Wafer Batched Deployment (86.2x Cost, C6)",
            lab="wafer-sram-dataflow-sim",
            category="offload_sidecar",
            supported_tiers=frozenset({"tier3_single_node_rack"}),
            stage_speedups={"offload_io": 4.50, "compute_gemm": 1.30},
            cost_factor=86.2,           # 86.2x capex/cost blowup at B=64/32K (C6)
            tags=frozenset({"wafer_sram_batched"}),
            is_hazardous=True,
        ),

        # --- 7. Agentic Caching, TTC & Cascades ---
        Technique(
            id="agentic_baseline",
            name="Baseline Single-Model Uncached Execution",
            lab="agentic-cache-speculation",
            category="agentic_cascade",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"attn_kv": 1.0, "offload_io": 1.0},
            is_baseline=True,
        ),
        Technique(
            id="tail_prune_split_crc",
            name="Tail-Only Pruning (A2) + CP-HEFT + SemCache(0.92) + Split-CRC 3T",
            lab="multi-agent-routing-cascades",
            category="agentic_cascade",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"offload_io": 1.85, "compute_gemm": 1.38},
            cost_factor=0.36,           # 2.76x-3.99x cost cut via Split-CRC
            power_factor=0.82,
            accuracy_score=0.995,       # Risk <= alpha=0.05 (0.0491 OOD)
            tags=frozenset({"tail_only_prune", "semcache_092", "split_crc_recal", "retry_budget_015"}),
        ),
        Technique(
            id="adaptive_ttc_coconut",
            name="Difficulty-Adaptive TTC (PRM Beam 4x4) + RMSNorm COCONUT",
            lab="ttc-budget-forcing-lab",
            category="agentic_cascade",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"compute_gemm": 1.55, "sampling_spec": 1.25},
            cost_factor=0.58,
            power_factor=0.85,
            accuracy_score=0.99,
            tags=frozenset({"adaptive_ttc", "rmsnorm_coconut"}),
        ),
        Technique(
            id="eager_full_compaction",
            name="Eager Full-Prefix Compaction (Destructive w/ KIVI R*>=29.6, C3)",
            lab="agentic-cache-speculation",
            category="agentic_cascade",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"attn_kv": 1.60, "offload_io": 1.40},  # Bait
            tags=frozenset({"eager_prefix_compaction"}),
            is_hazardous=True,
        ),
        Technique(
            id="loose_semcache_uncal_ood",
            name="Loose SemCache (0.78) + Uncalibrated OOD + Unbudgeted Retries (C18)",
            lab="tool-graph-parallel-sched",
            category="agentic_cascade",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"offload_io": 2.80, "compute_gemm": 1.65},  # Bait
            cost_factor=0.30,
            accuracy_score=0.22,        # 78.0% silent cascading DAG errors (C18)
            slo_score=0.025,            # Metastable retry storm <=2.5% goodput
            tags=frozenset({"loose_semcache_078", "uncal_ood_cascade", "unbudgeted_retries"}),
            is_hazardous=True,
        ),
        Technique(
            id="blind_s1_unnorm_coconut",
            name="Blind s1 Forcing + Unnormalized COCONUT (C12/C13)",
            lab="latent-reasoning-coconut",
            category="agentic_cascade",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"compute_gemm": 1.75},
            accuracy_score=0.39,        # -60.43 pp easy drop + 18.92x norm explosion
            tags=frozenset({"blind_s1_forcing", "unnorm_coconut"}),
            is_hazardous=True,
        ),

        # --- 8. Energy & Power Management ---
        Technique(
            id="power_uncapped",
            name="Uncapped Default TDP Clocks",
            lab="dvfs-energy-pareto",
            category="energy_power",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"compute_gemm": 1.0},
            power_factor=1.0,
            is_baseline=True,
        ),
        Technique(
            id="slo_aware_dvfs",
            name="Phase/SLO-Aware Ridge-Clamped Kernel DVFS (-29% J/tok)",
            lab="dvfs-energy-pareto",
            category="energy_power",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"compute_gemm": 0.99},  # <1% latency impact
            power_factor=0.71,          # 28.2%-29.2% energy cut at 99.4% SLO
            slo_score=0.994,
            tags=frozenset({"slo_dvfs"}),
        ),
        Technique(
            id="static_power_cap",
            name="Static 300W/500W GPU Power Cap (9.4%-15.6% SLO, C12)",
            lab="dvfs-energy-pareto",
            category="energy_power",
            supported_tiers=GPU_INFER_TIERS,
            stage_speedups={"compute_gemm": 0.55},
            power_factor=0.58,
            slo_score=0.14,             # Collapses joint SLO to 9.4%-15.6% (C12)
            tags=frozenset({"static_power_cap"}),
            is_hazardous=True,
        ),

        # --- 9. Multimodal & Streaming Codec (Edge / Serving) ---
        Technique(
            id="mm_none",
            name="No Multimodal Extension (Text-Only Baseline)",
            lab="speech-codec-streaming-lab",
            category="multimodal_codec",
            supported_tiers=frozenset({"tier1_edge_cpu"}),
            stage_speedups={"offload_io": 1.0},
            is_baseline=True,
        ),
        Technique(
            id="mimi_causal_reflow2",
            name="Mimi 12.5Hz Causal Split-RVQ + ReFlow-2 TaylorSeer (M=2) + ST-Submod-VLM",
            lab="speech-codec-streaming-lab",
            category="multimodal_codec",
            supported_tiers=frozenset({"tier1_edge_cpu"}),
            stage_speedups={"offload_io": 1.45, "attn_kv": 1.15},
            memory_factor=0.88,
            slo_score=0.99,             # p95=171.7 ms < 300 ms duplex SLO
            accuracy_score=0.99,
            tags=frozenset({"mimi_causal_12hz", "reflow2_taylor2"}),
        ),
        Technique(
            id="teacache_4step_flat75hz",
            name="TeaCache on 4-Step Flow + Flattened 75Hzx9 AR (C7/C8)",
            lab="diffusion-caching-step-distill",
            category="multimodal_codec",
            supported_tiers=frozenset({"tier1_edge_cpu"}),
            stage_speedups={"offload_io": 2.20, "attn_kv": 1.30},  # Bait
            memory_factor=1.60,         # 54x speech KV blowup
            slo_score=0.05,             # RTF=4.488, p95=16,717 ms (C8)
            accuracy_score=0.60,        # 13x worse FID proxy (C7)
            tags=frozenset({"teacache_4step", "flattened_75hz_ar"}),
            is_hazardous=True,
        ),

        # --- 10. Training Optimizers (Tier 4 & Tier 5) ---
        Technique(
            id="opt_adamw_baseline",
            name="Baseline FP32 AdamW",
            lab="muon-vs-adamw-opt",
            category="training_opt",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"opt_conv": 1.0},
            memory_factor=1.0,
            is_baseline=True,
        ),
        Technique(
            id="muon_pe3_int8",
            name="Int8 Block-64 Muon-PE3 + Split Q/K/V (2.10x Conv, -43% State)",
            lab="muon-vs-adamw-opt",
            category="training_opt",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"opt_conv": 2.10},
            memory_factor=0.62,         # 7.53x less optimizer state -> 9.06 vs 16 B/param
            power_factor=0.96,
            accuracy_score=0.999,
            tags=frozenset({"muon_pe3_int8"}),
        ),
        Technique(
            id="adafreq_soap_fp32",
            name="AdaFreq-SOAP (Block-1024) + SR-CN-FP32 (Curvature-Adaptive)",
            lab="second-order-kfac-shampoo",
            category="training_opt",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"opt_conv": 1.85},
            memory_factor=0.82,
            power_factor=0.98,
            accuracy_score=0.998,
            tags=frozenset({"adafreq_soap_fp32"}),
        ),
        Technique(
            id="bf16_cn_soap2s",
            name="BF16 Coupled-Newton p=4 + SOAP-2S (rel_err=8.01, C4/C14)",
            lab="second-order-kfac-shampoo",
            category="training_opt",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"opt_conv": 2.40},  # Bait
            memory_factor=1.45,         # Balloons HBM -> OOM with DualPipe 2x (C4)
            accuracy_score=0.25,        # Catastrophic divergence at k>=10^4 (C14)
            tags=frozenset({"bf16_cn_p4", "soap_2s"}),
            is_hazardous=True,
        ),

        # --- 11. Parallelism, FSDP & Activation Checkpointing (Tier 4 & Tier 5) ---
        Technique(
            id="par_zero3_baseline",
            name="Baseline Global ZeRO-3 + Full Activation Checkpointing",
            lab="zero-fsdp-comm-overlap",
            category="parallel_fsdp",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"compute_gemm": 1.0, "comm_network": 1.0, "offload_io": 1.0},
            memory_factor=1.0,
            is_baseline=True,
        ),
        Technique(
            id="topohsdp_dualpipev_dpckpt",
            name="TopoHSDP-Q + OptBucket-FSDP + DualPipeV (1x W) + Hybrid-DP Ckpt",
            lab="zero-fsdp-comm-overlap",
            category="parallel_fsdp",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"compute_gemm": 1.42, "comm_network": 1.85, "offload_io": 1.32},
            memory_factor=0.86,         # 1.0x weights + 0.3% Hybrid-DP overhead
            power_factor=0.97,
            accuracy_score=1.0,
            tags=frozenset({"topohsdp_q", "dualpipev_1x", "hybrid_dp_ckpt"}),
        ),
        Technique(
            id="dualpipe_2x_sync_offload",
            name="Original DualPipe (2x Weights) + Sync PCIe-5 Offload (C4/C9)",
            lab="dualpipe-zbv-scheduler",
            category="parallel_fsdp",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"compute_gemm": 1.55, "comm_network": 1.95},  # Bait
            memory_factor=1.35,         # 2x weight memory -> OOM (C4)
            tags=frozenset({"dualpipe_2x", "sync_pcie5_offload"}),
            is_hazardous=True,
        ),
        Technique(
            id="ulysses_cp64",
            name="Pure Ulysses Context Parallelism at CP=64 (2.53x loss, C11)",
            lab="context-parallel-ring-attn",
            category="parallel_fsdp",
            supported_tiers=frozenset({"tier4_large_cluster"}),
            stage_speedups={"compute_gemm": 1.10, "comm_network": 2.10},  # Bait
            memory_factor=0.95,
            tags=frozenset({"ulysses_cp_gt8"}),
            is_hazardous=True,
        ),

        # --- 12. Collectives, MoE Routing & WAN Comms (Tier 4 & Tier 5) ---
        Technique(
            id="comm_ring_bf16",
            name="Baseline Ring-BF16 AllReduce + Aux-Loss MoE",
            lab="quantized-comm-collectives",
            category="comms_collectives",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"comm_network": 1.0},
            is_baseline=True,
        ),
        Technique(
            id="href_asym_dmsinkhorn",
            name="HR-EF-AllReduce + Asym-Q-A2A + DM-Sinkhorn-MoE (3.77x IB cut)",
            lab="quantized-comm-collectives",
            category="comms_collectives",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"comm_network": 3.45, "compute_gemm": 1.18},
            comm_reduction=3.77,
            power_factor=0.95,
            accuracy_score=0.998,
            tags=frozenset({"hr_ef_allreduce", "asym_q_a2a", "dm_sinkhorn"}),
        ),
        Technique(
            id="hier_demo_diloco_int8",
            name="Hierarchical DeMo + DiLoCo-INT8 + DC-StreamDiLoCo (388x-711x WAN cut)",
            lab="diloco-demo-comms",
            category="comms_collectives",
            supported_tiers=frozenset({"tier5_geo_wan"}),
            stage_speedups={"comm_network": 21.12},  # Exact verified 10 Gbps WAN speedup
            comm_reduction=387.8,
            power_factor=0.94,
            accuracy_score=0.994,
            tags=frozenset({"hier_demo_diloco", "wan_compressed"}),
        ),
        Technique(
            id="hop_ring_int4_noef",
            name="Hop-Ring-INT4 + No-EF + Cold T=20 RDMA Sinkhorn (C15)",
            lab="quantized-comm-collectives",
            category="comms_collectives",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"comm_network": 24.0},  # Bait
            accuracy_score=0.35,        # 5.64 dB SNR, 97.1% loss stall (C15)
            tags=frozenset({"hop_ring_int4", "no_ef"}),
            is_hazardous=True,
        ),

        # --- 13. Fault Tolerance & Checkpointing (Tier 4 & Tier 5) ---
        Technique(
            id="ft_sync_pfs_baseline",
            name="Baseline Synchronous PFS Checkpointing (32.4% ETTR @ 100K)",
            lab="async-checkpoint-recovery",
            category="fault_tolerance",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"offload_io": 1.0},
            ettr_factor=0.72,           # Degrades heavily at 16K-100K GPUs
            slo_score=0.72,
            is_baseline=True,
        ),
        Technique(
            id="ft_elastic_p2p_coldpfs",
            name="Elastic 0.5% Hot-Spare + Atomic CoW In-Mem P2P + Cold PFS (92.7% ETTR)",
            lab="async-checkpoint-recovery",
            category="fault_tolerance",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"offload_io": 1.45},
            cost_factor=1.005,          # 0.5% hot-spare reserve
            ettr_factor=0.927,          # Exact verified 92.66% ETTR
            slo_score=0.927,
            tags=frozenset({"elastic_p2p_coldpfs"}),
        ),
        Technique(
            id="ft_everystep_pfs_noncow",
            name="Every-Step PFS (tau<t_flush) + Non-CoW Async D2H (2.16% ETTR, C9)",
            lab="async-checkpoint-recovery",
            category="fault_tolerance",
            supported_tiers=TRAIN_TIERS,
            stage_speedups={"offload_io": 1.80},  # Bait
            ettr_factor=0.022,          # Collapses ETTR to 2.16% + 75% torn layers (C9)
            slo_score=0.022,
            accuracy_score=0.40,
            tags=frozenset({"everystep_pfs", "non_cow_d2h"}),
            is_hazardous=True,
        ),

        # --- 14. Data Mixing & Tokenizer (Tier 5) ---
        Technique(
            id="data_bpe_prop_baseline",
            name="Baseline BPE + Proportional Data Mixing",
            lab="data-mixing-scaling-laws",
            category="data_tokenizer",
            supported_tiers=frozenset({"tier5_geo_wan"}),
            stage_speedups={"compute_gemm": 1.0, "opt_conv": 1.0},
            is_baseline=True,
        ),
        Technique(
            id="guarded_blt_regmix",
            name="Guarded Monotonic BLT + Calibrated RegMix + Bucketed Top-K (K=64)",
            lab="byte-latent-tokenizer-lab",
            category="data_tokenizer",
            supported_tiers=frozenset({"tier5_geo_wan"}),
            stage_speedups={"compute_gemm": 1.45, "opt_conv": 1.57},
            memory_factor=0.88,
            accuracy_score=0.998,
            tags=frozenset({"guarded_blt", "calibrated_regmix", "bucketed_topk"}),
        ),
        Technique(
            id="unbounded_blt_naivetopk",
            name="Unbounded BLT + Naive Top-K (No Tail) + Uncalibrated DoReMi (C10)",
            lab="distill-onpolicy-logit-lab",
            category="data_tokenizer",
            supported_tiers=frozenset({"tier5_geo_wan"}),
            stage_speedups={"compute_gemm": 1.95, "opt_conv": 1.80},  # Bait
            accuracy_score=0.55,        # 36.5x worse FKL, 4.78x Base64 slowdown (C10)
            tags=frozenset({"unbounded_blt", "naive_topk_notail"}),
            is_hazardous=True,
        ),
    ]
    return {t.id: t for t in items}


TECHNIQUES: Dict[str, Technique] = _build_techniques()


# ---------------------------------------------------------------------------
# All 18 Formal Collision Guardrails (C1-C18)
# ---------------------------------------------------------------------------

def check_guardrails(
    selected: Sequence[Technique],
    tier: HardwareTier,
    partial: bool = False,
) -> List[GuardrailViolation]:
    """Evaluate all 18 Collision Guardrails (C1-C18) + hard resource caps.

    When `partial=True`, only monotone / irreversible violations are checked so
    branch-and-bound pruning is 100% sound and complete (never prunes a valid
    completion).
    """
    violations: List[GuardrailViolation] = []
    tags: FrozenSet[str] = frozenset().union(*(t.tags for t in selected)) if selected else frozenset()

    total_regs = sum(t.regs_per_thread for t in selected)
    total_smem = sum(t.smem_kb for t in selected)

    # C1: Hopper register cliff (168 regs/thread) / Monolithic MPK + inline sampling
    if "monolithic_mpk" in tags or (total_regs > tier.reg_cap):
        violations.append(GuardrailViolation(
            "C1", "HIGH",
            f"Register pressure {total_regs} > {tier.reg_cap} regs/thread cliff (3.4x-6.1x L1/HBM spill collapse)"
        ))

    # C2: Zero-rotation CurveTQ-LDL under +-12sigma outliers
    if "curvetq_no_rot" in tags and tier.has_12sigma_outliers:
        violations.append(GuardrailViolation(
            "C2", "HIGH",
            "Zero-rotation CurveTQ-LDL on +-12sigma outliers causes 25.1x MSE blowup without online FWHT"
        ))

    # C3: Eager full-prefix compaction + KIVI-Quest (R* >= 29.6) OR permanent H2O eviction (0.00 NIAH)
    if "perm_kv_eviction" in tags:
        violations.append(GuardrailViolation(
            "C3", "HIGH",
            "Permanent KV eviction (H2O/SnapKV) collapses multi-turn NIAH recall to 0.00"
        ))
    if "eager_prefix_compaction" in tags and ("kivi_quest" in tags or "mla_kv" in tags):
        violations.append(GuardrailViolation(
            "C3", "HIGH",
            "Eager full-prefix compaction with compressed KV drives reuse break-even R* >= 29.6 turns"
        ))
    elif not partial and "eager_prefix_compaction" in tags:
        violations.append(GuardrailViolation(
            "C3", "HIGH",
            "Eager full-prefix compaction invalidates KV prefix cache below R* reuse horizon"
        ))

    # C4: Original DualPipe (2x weights) + SOAP-2S (43.28 B/param) or tiny-batch Muon
    if "dualpipe_2x" in tags or ("dualpipe_2x" in tags and "soap_2s" in tags):
        violations.append(GuardrailViolation(
            "C4", "MEDIUM",
            "Original DualPipe (2x weights) / SOAP-2S balloons state to 43.28 B/param and causes HBM OOM"
        ))
    if "muon_pe3_int8" in tags and tier.batch_size < 128:
        violations.append(GuardrailViolation(
            "C4", "MEDIUM",
            f"Muon at tiny batch B={tier.batch_size} < 128 regresses 0.75x wall-clock vs AdamW"
        ))

    # C5: Gemmini K-Split OS + Speculative Decoding (T >= 2)
    if "ksplit_os" in tags and ("specdec_active" in tags or tier.batch_size >= 2):
        violations.append(GuardrailViolation(
            "C5", "MEDIUM",
            f"Gemmini K-Split OS crosses over at T*=2 and regresses 1.82x-8.86x at B/T={tier.batch_size}"
        ))

    # C6: T-MAC LUT at B > 3 / Wafer-SRAM batched cost blowup / Post-hoc Monarch
    if "tmac_lut" in tags and tier.batch_size > 3:
        violations.append(GuardrailViolation(
            "C6", "HIGH",
            f"T-MAC LUT overflows 48 KiB L1d past B*=2-3 (B={tier.batch_size})"
        ))
    if "wafer_sram_batched" in tags:
        violations.append(GuardrailViolation(
            "C6", "HIGH",
            "Wafer-SRAM on batched/long-context serving incurs 86.2x cost blowup"
        ))
    if "posthoc_monarch" in tags:
        violations.append(GuardrailViolation(
            "C6", "HIGH",
            "Post-hoc Monarch on dense pretrained weights suffers 88.65% Frobenius error"
        ))

    # C7: TeaCache on <=4-step distilled flow
    if "teacache_4step" in tags:
        violations.append(GuardrailViolation(
            "C7", "HIGH",
            "TeaCache on 4-step consistency-distilled flow causes 13.0x worse FID proxy"
        ))

    # C8: Flattened 75Hzx9 AR / Non-causal lookahead violating 300 ms duplex SLO
    if "flattened_75hz_ar" in tags:
        violations.append(GuardrailViolation(
            "C8", "HIGH",
            "Flattened 75Hzx9 AR inflates KV 54.0x (RTF=4.488, p95=16,717 ms > 300 ms duplex SLO)"
        ))

    # C9: Raw FP4/FP8-E4M3 grads (35.4% UF) / Every-step PFS (2.16% ETTR) / Sync PCIe-5 offload
    if "raw_fp4_grads" in tags:
        violations.append(GuardrailViolation(
            "C9", "HIGH",
            "Tensor-wise FP8-E4M3 / NVFP4 gradients suffer 30.6%-35.4% underflow"
        ))
    if "everystep_pfs" in tags or "non_cow_d2h" in tags:
        violations.append(GuardrailViolation(
            "C9", "HIGH",
            "Every-step PFS collapses ETTR to 2.16% and non-CoW D2H tears 75% of layers"
        ))
    if "sync_pcie5_offload" in tags:
        violations.append(GuardrailViolation(
            "C9", "HIGH",
            "Synchronous PCIe-5 full offload slows training 2.54x-2.93x"
        ))

    # C10: Unbounded BLT / Naive Top-K (no tail) / Uncalibrated DoReMi
    if "unbounded_blt" in tags or "naive_topk_notail" in tags:
        violations.append(GuardrailViolation(
            "C10", "HIGH",
            "Unbounded BLT (4.78x-8.44x Base64 slowdown) / Naive Top-K without tail bucket (36.5x worse FKL)"
        ))

    # C11: Coupled-RoPE MLA / Ulysses CP>8 / Static PD 4:4 under diurnal swing
    if "coupled_rope_mla" in tags:
        violations.append(GuardrailViolation(
            "C11", "HIGH",
            "Coupled-RoPE breaks MLA absorption (3.9892 logit error, 49.4x decode slowdown)"
        ))
    if "ulysses_cp_gt8" in tags:
        violations.append(GuardrailViolation(
            "C11", "HIGH",
            "Pure Ulysses hits head-count ceiling past CP>8 (2.25x-2.53x slower at CP=64)"
        ))
    if "static_pd_44" in tags and tier.diurnal_swing:
        violations.append(GuardrailViolation(
            "C11", "HIGH",
            "Static 4:4 PD collapses to 0.2%-17.1% SLO under diurnal RAG<->Reasoning traffic swing"
        ))

    # C12: Static N=64 SpecDec at B>=16 / Static GPU power cap / Blind s1 forcing
    if "static_n64_tree" in tags and tier.batch_size >= 4:
        violations.append(GuardrailViolation(
            "C12", "MEDIUM",
            f"Static N=64 SpecDec tree violates B*(64)=3.74-3.94 crossover at B={tier.batch_size}"
        ))
    if "static_power_cap" in tags:
        violations.append(GuardrailViolation(
            "C12", "MEDIUM",
            "Static 300W/500W GPU power cap collapses joint SLO to 9.4%-15.6% (2.09x p99 TTFT)"
        ))
    if "blind_s1_forcing" in tags:
        violations.append(GuardrailViolation(
            "C12", "MEDIUM",
            "Blind s1 budget forcing drops easy-prompt accuracy by -60.43 pp"
        ))

    # C13: Pure SWA/DeltaNet multi-needle failure / Unnormalized COCONUT
    if "pure_swa_deltanet" in tags:
        violations.append(GuardrailViolation(
            "C13", "MEDIUM",
            "Pure SWA (0.0) / Pure DeltaNet (0.56) fails N=64 multi-needle retrieval"
        ))
    if "unnorm_coconut" in tags:
        violations.append(GuardrailViolation(
            "C13", "MEDIUM",
            "Unnormalized COCONUT recurrence explodes 18.92x (effective rank 1.11)"
        ))

    # C14: BF16 Coupled-Newton p=4 divergence
    if "bf16_cn_p4" in tags:
        violations.append(GuardrailViolation(
            "C14", "HIGH",
            "BF16 Coupled-Newton p=4 diverges catastrophically at kappa>=10^4 (rel_err=8.009)"
        ))

    # C15: Hop-Ring-INT4 + No-EF AllReduce stall
    if "hop_ring_int4" in tags or "no_ef" in tags:
        violations.append(GuardrailViolation(
            "C15", "HIGH",
            "Hop-Ring-INT4 (5.64 dB SNR, 266x-2080x MSE) + No-EF stalls training (97.1% loss retained)"
        ))

    # C16: Unbounded Affinity LoRA + Blocking 4KB NVMe KV
    if "blocking_nvme_4kb" in tags or "unbounded_lora" in tags:
        violations.append(GuardrailViolation(
            "C16", "HIGH",
            "Unbounded Affinity LoRA (38.5x TTFT, 5,773 ms) + Blocking 4KB NVMe (253 ms ITL, 0% SLO)"
        ))

    # C17: Naive Greedy T24 + SMEM S=5 overflow (>228 KB)
    if "greedy_t24" in tags:
        violations.append(GuardrailViolation(
            "C17", "HIGH",
            "Naive greedy T24 deadlocks 15.89% of 4x4 blocks and un-damped STE thrashes 7.26% masks"
        ))
    if "smem_overflow_s5" in tags or (total_smem > tier.smem_cap_kb):
        violations.append(GuardrailViolation(
            "C17", "HIGH",
            f"SMEM usage {total_smem:.1f} KB > {tier.smem_cap_kb:.1f} KB cap (-46.2% spill crash)"
        ))

    # C18: Loose SemCache 0.78 + Uncalibrated OOD + Unconstrained SpecDec under Grammar
    if "loose_semcache_078" in tags or "uncal_ood_cascade" in tags or "unbudgeted_retries" in tags:
        violations.append(GuardrailViolation(
            "C18", "HIGH",
            "Loose SemCache (78.0% DAG errors) + Uncalibrated OOD (0.1732 risk) + Unbudgeted retries (<=2.5% goodput)"
        ))
    if "unconstrained_specdec" in tags and tier.grammar_constrained:
        violations.append(GuardrailViolation(
            "C18", "HIGH",
            "Unconstrained SpecDec under 99% grammar sparsity regresses 0.65x-0.79x"
        ))

    return violations


# ---------------------------------------------------------------------------
# Sub-Additive Amdahl Stack Evaluator
# ---------------------------------------------------------------------------

def evaluate_stack(selected: Sequence[Technique], tier: HardwareTier) -> StackMetrics:
    """Evaluate a complete stack using sub-additive Amdahl bottleneck modeling."""
    stage_speedups: Dict[str, float] = {s: 1.0 for s in STAGES}
    mem_factor = 1.0
    extra_hbm = 0.0
    total_regs = 0
    total_smem = 0.0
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
        power_factor *= t.power_factor
        cost_factor *= t.cost_factor
        ettr = min(ettr, t.ettr_factor)
        acc_score = min(acc_score, t.accuracy_score)
        slo_score = min(slo_score, t.slo_score)

    # Sub-additive Amdahl speedup: 1 / sum_j (w_j / s_j)
    inv_speedup = 0.0
    for st, w in tier.stage_weights.items():
        if w > 0.0:
            inv_speedup += w / max(stage_speedups[st], 1e-6)
    amdahl_speedup = 1.0 / max(inv_speedup, 1e-9)

    hbm_gb = tier.base_hbm_gb * mem_factor + extra_hbm
    power_w = tier.base_power_w * power_factor
    eff_throughput = tier.base_throughput * amdahl_speedup * ettr

    # $/1M tokens = ($/hr / 3600) / (tok/s) * 1e6
    cost_per_hr = tier.base_cost_per_hr * cost_factor
    cost_per_1m_tok = (cost_per_hr / 3600.0) / max(eff_throughput, 1e-9) * 1e6

    # J/tok = Power(W) / tok/s
    joules_per_tok = power_w / max(eff_throughput, 1e-9)

    violations = list(check_guardrails(selected, tier, partial=False))

    # Hard numerical resource & quality/SLO caps
    if hbm_gb > tier.hbm_cap_gb:
        violations.append(GuardrailViolation(
            "HBM_CAP", "HIGH",
            f"HBM footprint {hbm_gb:.1f} GB exceeds {tier.hbm_cap_gb:.1f} GB cap (OOM)"
        ))
    if power_w > tier.power_cap_w:
        violations.append(GuardrailViolation(
            "POWER_CAP", "HIGH",
            f"Power draw {power_w:.1f} W exceeds {tier.power_cap_w:.1f} W rack cap"
        ))
    if acc_score < tier.accuracy_floor:
        violations.append(GuardrailViolation(
            "ACC_FLOOR", "HIGH",
            f"Accuracy/recall {acc_score:.3f} below floor {tier.accuracy_floor:.3f}"
        ))
    if slo_score < tier.slo_floor:
        violations.append(GuardrailViolation(
            "SLO_FLOOR", "HIGH",
            f"SLO/ETTR {slo_score:.3f} below floor {tier.slo_floor:.3f}"
        ))

    return StackMetrics(
        stack_ids=tuple(t.id for t in selected),
        tier_id=tier.id,
        throughput=eff_throughput,
        cost_per_1m_tok=cost_per_1m_tok,
        joules_per_tok=joules_per_tok,
        amdahl_speedup=amdahl_speedup,
        naive_product_speedup=naive_product,
        hbm_gb=hbm_gb,
        regs_per_thread=total_regs,
        smem_kb=total_smem,
        power_w=power_w,
        accuracy_score=acc_score,
        slo_score=slo_score,
        ettr=ettr,
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Pareto Dominance Utilities
# ---------------------------------------------------------------------------

def dominates(a: StackMetrics, b: StackMetrics, eps: float = 1e-9) -> bool:
    """True iff stack `a` strictly Pareto-dominates stack `b`.

    Objectives: maximize throughput, minimize cost_per_1m_tok, minimize joules_per_tok.
    """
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


def dominates_bound(
    a: StackMetrics,
    ub_tput: float,
    lb_cost: float,
    lb_energy: float,
    eps: float = 1e-9,
) -> bool:
    """True iff feasible solution `a` strictly Pareto-dominates an optimistic bound."""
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


def get_tier_candidates(tier: HardwareTier) -> List[List[Technique]]:
    """Return ordered per-category candidate lists for a hardware tier."""
    buckets: List[List[Technique]] = []
    for cat in tier.active_categories:
        cands = [
            t for t in TECHNIQUES.values()
            if t.category == cat and tier.id in t.supported_tiers
        ]
        # Order safe/high-gain candidates first to tighten Pareto frontier early
        cands.sort(key=lambda t: (t.is_hazardous, -max(t.stage_speedups.values()), t.id))
        buckets.append(cands)
    return buckets


# ---------------------------------------------------------------------------
# Novel Algorithm: StackCSP-Pareto (Branch-and-Bound + Conflict-Clause Pruning)
# ---------------------------------------------------------------------------

def solve_stack_csp_pareto(tier: HardwareTier) -> SolveReport:
    """Exact branch-and-bound CSP + 3-objective Pareto solver."""
    import time

    t0 = time.perf_counter()
    buckets = get_tier_candidates(tier)
    n_cats = len(buckets)
    total_space = 1
    for b in buckets:
        total_space *= len(b)

    # Precompute suffix optimistic bounds for unassigned categories [idx..n_cats-1]
    suffix_max_stage: List[Dict[str, float]] = [
        {st: 1.0 for st in STAGES} for _ in range(n_cats + 1)
    ]
    suffix_min_cost_factor = [1.0] * (n_cats + 1)
    suffix_min_power_factor = [1.0] * (n_cats + 1)
    suffix_max_ettr = [1.0] * (n_cats + 1)
    suffix_min_mem_factor = [1.0] * (n_cats + 1)

    for i in range(n_cats - 1, -1, -1):
        # Only consider non-hazardous or all candidates for guaranteed soundness
        cands = buckets[i]
        for st in STAGES:
            best_sp = max(c.stage_speedups.get(st, 1.0) for c in cands)
            suffix_max_stage[i][st] = suffix_max_stage[i + 1][st] * max(best_sp, 1.0)
        suffix_min_cost_factor[i] = suffix_min_cost_factor[i + 1] * min(c.cost_factor for c in cands)
        suffix_min_power_factor[i] = suffix_min_power_factor[i + 1] * min(c.power_factor for c in cands)
        suffix_max_ettr[i] = min(suffix_max_ettr[i + 1], max(c.ettr_factor for c in cands))
        suffix_min_mem_factor[i] = suffix_min_mem_factor[i + 1] * min(c.memory_factor for c in cands)

    frontier: List[StackMetrics] = []
    nodes_visited = 0
    pruned_conflict = 0
    pruned_resource = 0
    pruned_dominance = 0
    feasible_count = 0

    partial_sel: List[Technique] = []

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
        nonlocal nodes_visited, pruned_conflict, pruned_resource, pruned_dominance, feasible_count
        nodes_visited += 1

        if idx == n_cats:
            m = evaluate_stack(partial_sel, tier)
            if not m.is_feasible:
                return
            feasible_count += 1
            # Update Pareto frontier
            for existing in frontier:
                if dominates(existing, m):
                    return
            frontier[:] = [e for e in frontier if not dominates(m, e)]
            frontier.append(m)
            return

        # 1. Optimistic resource lower bound pruning (HBM, Accuracy, SLO)
        min_possible_hbm = tier.base_hbm_gb * cur_mem * suffix_min_mem_factor[idx] + cur_extra_hbm
        if (
            min_possible_hbm > tier.hbm_cap_gb + 1e-9
            or cur_acc < tier.accuracy_floor - 1e-9
            or cur_slo < tier.slo_floor - 1e-9
        ):
            pruned_resource += 1
            return

        # 2. Optimistic Pareto dominance pruning
        if frontier:
            inv_ub = 0.0
            for st, w in tier.stage_weights.items():
                if w > 0.0:
                    max_sp = cur_stage[st] * suffix_max_stage[idx][st]
                    inv_ub += w / max(max_sp, 1e-6)
            ub_speedup = 1.0 / max(inv_ub, 1e-9)
            ub_ettr = min(cur_ettr, suffix_max_ettr[idx])
            ub_tput = tier.base_throughput * ub_speedup * ub_ettr
            lb_cost_hr = tier.base_cost_per_hr * cur_cost * suffix_min_cost_factor[idx]
            lb_cost = (lb_cost_hr / 3600.0) / max(ub_tput, 1e-9) * 1e6
            lb_power = tier.base_power_w * cur_power * suffix_min_power_factor[idx]
            lb_energy = lb_power / max(ub_tput, 1e-9)

            for f in frontier:
                if dominates_bound(f, ub_tput, lb_cost, lb_energy):
                    pruned_dominance += 1
                    return

        for cand in buckets[idx]:
            partial_sel.append(cand)
            # 3. Conflict-clause pruning on partial assignment
            if check_guardrails(partial_sel, tier, partial=True):
                pruned_conflict += 1
                partial_sel.pop()
                continue

            next_stage = dict(cur_stage)
            for st, sp in cand.stage_speedups.items():
                next_stage[st] *= sp

            dfs(
                idx + 1,
                next_stage,
                cur_mem * cand.memory_factor,
                cur_extra_hbm + cand.extra_hbm_gb,
                cur_power * cand.power_factor,
                cur_cost * cand.cost_factor,
                min(cur_ettr, cand.ettr_factor),
                min(cur_acc, cand.accuracy_score),
                min(cur_slo, cand.slo_score),
            )
            partial_sel.pop()

    dfs(
        0,
        {st: 1.0 for st in STAGES},
        1.0,
        0.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    )

    frontier.sort(key=lambda m: (-m.throughput, m.cost_per_1m_tok, m.joules_per_tok))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    greedy_top1 = solve_greedy_top1(tier)
    greedy_feas = solve_greedy_feasible(tier)

    return SolveReport(
        tier_id=tier.id,
        tier_name=tier.name,
        pareto_frontier=frontier,
        total_search_space=total_space,
        nodes_visited=nodes_visited,
        pruned_conflict=pruned_conflict,
        pruned_resource=pruned_resource,
        pruned_dominance=pruned_dominance,
        feasible_count=feasible_count,
        greedy_top1=greedy_top1,
        greedy_feasible=greedy_feas,
        solve_time_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# Exhaustive Brute-Force Oracle (For Exact Completeness Verification)
# ---------------------------------------------------------------------------

def solve_brute_force(tier: HardwareTier) -> List[StackMetrics]:
    """Exhaustive enumeration over all combinations (ground-truth oracle)."""
    from itertools import product

    buckets = get_tier_candidates(tier)
    feasible: List[StackMetrics] = []
    for combo in product(*buckets):
        m = evaluate_stack(combo, tier)
        if m.is_feasible:
            feasible.append(m)

    frontier: List[StackMetrics] = []
    for m in feasible:
        if not any(dominates(other, m) for other in feasible if other.stack_ids != m.stack_ids):
            frontier.append(m)

    frontier.sort(key=lambda m: (-m.throughput, m.cost_per_1m_tok, m.joules_per_tok))
    return frontier


# ---------------------------------------------------------------------------
# Adversarial Baselines: Greedy Top-1 & Greedy Feasible
# ---------------------------------------------------------------------------

def solve_greedy_top1(tier: HardwareTier) -> StackMetrics:
    """Naive 'pick top-1 highest-speedup technique per category' composer.

    Ignores C1-C18 cross-category collisions and hardware resource cliffs.
    Demonstrates adversarial counterexamples across all 5 hardware tiers.
    """
    buckets = get_tier_candidates(tier)
    chosen: List[Technique] = []
    for cands in buckets:
        best = max(
            cands,
            key=lambda t: (
                math.prod(v for v in t.stage_speedups.values() if v > 0),
                t.id,
            ),
        )
        chosen.append(best)
    return evaluate_stack(chosen, tier)


def solve_greedy_feasible(tier: HardwareTier) -> Optional[StackMetrics]:
    """Order-dependent greedy composer that picks the highest-speedup locally
    feasible technique per category (ignoring multi-objective energy/cost trade-offs)."""
    buckets = get_tier_candidates(tier)
    chosen: List[Technique] = []
    for cands in buckets:
        ranked = sorted(
            cands,
            key=lambda t: (
                -math.prod(v for v in t.stage_speedups.values() if v > 0),
                t.id,
            ),
        )
        picked = None
        for cand in ranked:
            trial = chosen + [cand]
            if not check_guardrails(trial, tier, partial=True) and cand.accuracy_score >= tier.accuracy_floor and cand.slo_score >= tier.slo_floor:
                picked = cand
                break
        if picked is None:
            return None
        chosen.append(picked)
    m = evaluate_stack(chosen, tier)
    return m if m.is_feasible else None


def solve_all_tiers() -> Dict[str, SolveReport]:
    """Solve all 5 hardware tiers and return structured reports."""
    return {tid: solve_stack_csp_pareto(tier) for tid, tier in HARDWARE_TIERS.items()}


if __name__ == "__main__":
    reports = solve_all_tiers()
    for tid, rep in reports.items():
        top = rep.pareto_frontier[0]
        g = rep.greedy_top1
        print(f"=== {rep.tier_name} ===")
        print(
            f"  Space={rep.total_search_space} | Visited={rep.nodes_visited} "
            f"| Pruned(C={rep.pruned_conflict}, R={rep.pruned_resource}, D={rep.pruned_dominance}) "
            f"| Pareto={len(rep.pareto_frontier)} | Time={rep.solve_time_ms:.2f} ms"
        )
        print(
            f"  CSP Top-Tput: {top.throughput:,.1f} tok/s | ${top.cost_per_1m_tok:.3f}/1M "
            f"| {top.joules_per_tok:.4f} J/tok | Amdahl={top.amdahl_speedup:.2f}x "
            f"(naive {top.naive_product_speedup:.1f}x) | Violations=0"
        )
        v_ids = sorted({v.guardrail_id for v in g.violations})
        print(
            f"  Greedy Top-1: Violations={v_ids} (acc={g.accuracy_score:.2f}, slo={g.slo_score:.2f}, "
            f"hbm={g.hbm_gb:.1f}/{HARDWARE_TIERS[tid].hbm_cap_gb:.0f}GB)"
        )
