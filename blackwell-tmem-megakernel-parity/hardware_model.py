"""Deterministic microarchitectural roofline, RF/TMEM/SMEM allocator, and
persistent megakernel latency simulator for Hopper (H100-SXM5) vs Blackwell (B200-SXM).

Models Collision Guardrail C1 (Hopper 168-reg uniform / R*=184 spill cliff) and
Blackwell TMEM (256 KB/SM dedicated accumulator memory raising effective budget
to R*=240-312) for fusing ragged KIVI-INT2+Quest attention with fused-topp-xgrammar
constrained decoding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class GpuSpec:
    name: str
    num_sms: int
    clock_ghz: float
    hbm_bw_gbps: float
    l1_bw_gbps_per_sm: float
    rf_regs_per_sm: int
    max_regs_per_thread: int
    smem_kb_per_sm: int
    tmem_kb_per_sm: int
    fp16_tflops: float
    fp8_tflops: float
    launch_overhead_us: float
    r_star_cliff: int  # Effective register crossover where monolithic fusion loses to piecewise CG

    @property
    def tmem_cells_per_sm(self) -> int:
        """Number of 32-bit accumulator cells in dedicated TMEM (0 on Hopper)."""
        return (self.tmem_kb_per_sm * 1024) // 4


H100_SPEC = GpuSpec(
    name="H100-SXM5",
    num_sms=132,
    clock_ghz=1.98,
    hbm_bw_gbps=3350.0,
    l1_bw_gbps_per_sm=250.0,
    rf_regs_per_sm=65536,
    max_regs_per_thread=255,
    smem_kb_per_sm=228,
    tmem_kb_per_sm=0,
    fp16_tflops=989.0,
    fp8_tflops=1979.0,
    launch_overhead_us=6.5,
    r_star_cliff=184,
)

B200_SPEC = GpuSpec(
    name="B200-SXM",
    num_sms=148,
    clock_ghz=1.965,
    hbm_bw_gbps=8000.0,
    l1_bw_gbps_per_sm=320.0,
    rf_regs_per_sm=65536,
    max_regs_per_thread=255,
    smem_kb_per_sm=228,
    tmem_kb_per_sm=256,
    fp16_tflops=2250.0,
    fp8_tflops=4500.0,
    launch_overhead_us=5.5,
    r_star_cliff=312,
)


@dataclass(frozen=True)
class DecodeWorkload:
    """Ragged KIVI-INT2+Quest + Fused Top-p/XGrammar decode step specification."""

    batch_size: int
    seq_len: int
    num_q_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 128256
    kivi_bits: int = 2
    quest_page_size: int = 32
    quest_keep_ratio: float = 0.125  # Quest retains 12.5% of KV pages (+96.1% BW saved w/ KIVI-2b)
    ragged_cv: float = 0.35  # Coefficient of variation of ragged sequence lengths across batch
    high_state_grammar: bool = False  # True models dual-precision KIVI-3b + multi-token grammar state


@dataclass(frozen=True)
class AllocationResult:
    """Exact RF / TMEM / SMEM resource accounting for a persistent CTA."""

    gpu_name: str
    strategy: str
    prod_threads: int
    cons_threads: int
    prod_rf_cap: int
    cons_rf_cap: int
    prod_rf_req: int
    cons_rf_req_after_tmem: int
    cons_total_req_equiv: int
    effective_cons_budget: int
    tmem_stages: int
    tmem_used_kb: int
    tmem_overflow_kb: int
    smem_used_kb: int
    smem_overflow_kb: int
    rf_spill_regs_per_cons_thread: int
    wasted_prod_regs: int
    total_rf_allocated: int
    triggers_c1_spill: bool
    feasible_zero_spill: bool


@dataclass(frozen=True)
class KernelTiming:
    """Deterministic microarchitectural decode-step timing breakdown (microseconds)."""

    strategy: str
    gpu_name: str
    batch_size: int
    seq_len: int
    total_us: float
    compute_us: float
    hbm_io_us: float
    launch_sync_us: float
    spill_penalty_us: float
    smem_stall_us: float
    active_sms: int
    sm_utilization: float
    split_kv: int
    allocation: AllocationResult
    tokens_per_sec: float


StrategyName = Literal[
    "unfused_multi_kernel",
    "hopper_persistent_mega",
    "uniform_no_setmaxnreg",
    "tmem_fuse_mega",
    "tmem_fuse_mega_static_grid",
    "tmem_overfused_3stage",
]


def _align_down_8(regs: int) -> int:
    return (regs // 8) * 8


def compute_adasplit_kv(
    batch_size: int,
    num_kv_heads: int,
    seq_len: int,
    num_sms: int,
    quest_keep_ratio: float = 0.125,
    min_pages_per_split: int = 8,
    page_size: int = 32,
) -> int:
    """AdaSplit-KV: dynamically splits KV sequence across idle SMs when B * H_kv < N_SM."""
    base_ctas = batch_size * num_kv_heads
    if base_ctas >= num_sms:
        return 1
    active_pages = max(1, int(math.ceil((seq_len / page_size) * quest_keep_ratio)))
    max_useful_splits = max(1, active_pages // min_pages_per_split)
    target_splits = max(1, num_sms // base_ctas)
    return min(target_splits, max_useful_splits)


def allocate_megakernel_resources(
    gpu: GpuSpec,
    strategy: StrategyName,
    high_state_grammar: bool = False,
) -> AllocationResult:
    """Compute exact RF, TMEM, and SMEM allocations for 1 Producer WG + 2 Consumer WGs (384 threads)."""
    prod_threads = 128
    cons_threads = 256
    total_threads = prod_threads + cons_threads  # 384 threads (3 warp groups)

    # Producer: TMA descriptors + ragged page table + Quest bbox prefetch + async XGrammar bitmask
    prod_rf_req = 40

    # Consumer non-accumulator RF demand:
    # Base KIVI-INT2 unpack + loop (84) + Quest bbox filter (16) + Top-p/XGrammar 16-bin state (48) = 148
    # High-state grammar (dual-precision KIVI-3b + multi-token grammar lookahead): +36 => 184
    cons_base_rf_req = 184 if high_state_grammar else 148

    # FP32 Tensor Core accumulators (Q*K^T scores + P*V output + online softmax rescaling):
    # 112 32-bit cells per consumer thread => 112 * 4 B * 256 threads = 112 KB per TMEM stage.
    accum_cells_per_cons = 112
    cons_total_req_equiv = cons_base_rf_req + accum_cells_per_cons  # 260 (standard) or 296 (high-state)

    # SMEM breakdown (2-stage ragged KIVI-INT2/Quest + async XGrammar bitmask + 16-bin histogram):
    # Q tile (32 KB) + 2-stage KIVI/Quest tiles (72 KB) + 2-stage XGrammar bitmask (32 KB)
    # + Top-p 16-bin histogram scratchpad (16 KB) + barriers/descriptors (8 KB) = 160 KB <= 228 KB
    smem_used_kb = 160

    if strategy == "unfused_multi_kernel":
        cons_rf_cap = 168
        prod_rf_cap = 168
        tmem_stages = 1 if gpu.tmem_kb_per_sm > 0 else 0
        tmem_used_kb = 112 if gpu.tmem_kb_per_sm > 0 else 0
        cons_rf_after_tmem = 148 if gpu.tmem_kb_per_sm == 0 else 84
        return AllocationResult(
            gpu_name=gpu.name,
            strategy=strategy,
            prod_threads=prod_threads,
            cons_threads=cons_threads,
            prod_rf_cap=prod_rf_cap,
            cons_rf_cap=cons_rf_cap,
            prod_rf_req=prod_rf_req,
            cons_rf_req_after_tmem=cons_rf_after_tmem,
            cons_total_req_equiv=148,
            effective_cons_budget=cons_rf_cap + (accum_cells_per_cons if gpu.tmem_kb_per_sm > 0 else 0),
            tmem_stages=tmem_stages,
            tmem_used_kb=tmem_used_kb,
            tmem_overflow_kb=0,
            smem_used_kb=128,
            smem_overflow_kb=0,
            rf_spill_regs_per_cons_thread=0,
            wasted_prod_regs=0,
            total_rf_allocated=total_threads * 168,
            triggers_c1_spill=False,
            feasible_zero_spill=True,
        )

    uniform_cap = _align_down_8(gpu.rf_regs_per_sm // total_threads)  # 168 regs/thread
    if strategy == "uniform_no_setmaxnreg":
        prod_rf_cap = uniform_cap  # 168
        cons_rf_cap = uniform_cap  # 168
    elif strategy == "hopper_persistent_mega":
        # Hopper best asymmetric setmaxnreg (40, 232): 128*40 + 256*232 = 64,512 <= 65,536
        prod_rf_cap = 40
        cons_rf_cap = 232
    elif strategy in ("tmem_fuse_mega", "tmem_fuse_mega_static_grid", "tmem_overfused_3stage"):
        # Blackwell asymmetric setmaxnreg (40, 200): 128*40 + 256*200 = 56,320 <= 65,536
        prod_rf_cap = 40
        cons_rf_cap = 200
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    total_rf_allocated = prod_threads * prod_rf_cap + cons_threads * cons_rf_cap
    assert total_rf_allocated <= gpu.rf_regs_per_sm, "RF conservation violated"

    wasted_prod_regs = prod_threads * max(0, prod_rf_cap - prod_rf_req)

    if gpu.tmem_kb_per_sm == 0:
        tmem_stages = 0
        tmem_used_kb = 0
        tmem_overflow_kb = 0
        accum_in_rf = accum_cells_per_cons
        effective_cons_budget = cons_rf_cap
    else:
        tmem_stages = 3 if strategy == "tmem_overfused_3stage" else 2
        tmem_used_kb = tmem_stages * accum_cells_per_cons  # 112 KB per stage
        tmem_overflow_kb = max(0, tmem_used_kb - gpu.tmem_kb_per_sm)
        evicted_cells_per_cons = tmem_overflow_kb  # 1 KB == 1 32-bit cell/cons_thread across 256 threads
        accum_in_rf = evicted_cells_per_cons
        effective_cons_budget = cons_rf_cap + accum_cells_per_cons

    cons_rf_req_after_tmem = cons_base_rf_req + accum_in_rf
    effective_rf_limit = min(cons_rf_cap, gpu.max_regs_per_thread)
    rf_spill = max(0, cons_rf_req_after_tmem - effective_rf_limit)

    if strategy == "tmem_overfused_3stage":
        smem_used_kb = 196
    smem_overflow_kb = max(0, smem_used_kb - gpu.smem_kb_per_sm)

    triggers_c1_spill = rf_spill > 0 or tmem_overflow_kb > 0
    feasible_zero_spill = (rf_spill == 0) and (tmem_overflow_kb == 0) and (smem_overflow_kb == 0)

    return AllocationResult(
        gpu_name=gpu.name,
        strategy=strategy,
        prod_threads=prod_threads,
        cons_threads=cons_threads,
        prod_rf_cap=prod_rf_cap,
        cons_rf_cap=cons_rf_cap,
        prod_rf_req=prod_rf_req,
        cons_rf_req_after_tmem=cons_rf_req_after_tmem,
        cons_total_req_equiv=cons_total_req_equiv,
        effective_cons_budget=effective_cons_budget,
        tmem_stages=tmem_stages,
        tmem_used_kb=tmem_used_kb,
        tmem_overflow_kb=tmem_overflow_kb,
        smem_used_kb=smem_used_kb,
        smem_overflow_kb=smem_overflow_kb,
        rf_spill_regs_per_cons_thread=rf_spill,
        wasted_prod_regs=wasted_prod_regs,
        total_rf_allocated=total_rf_allocated,
        triggers_c1_spill=triggers_c1_spill,
        feasible_zero_spill=feasible_zero_spill,
    )


def simulate_decode_step(
    gpu: GpuSpec,
    workload: DecodeWorkload,
    strategy: StrategyName,
) -> KernelTiming:
    """Simulate one ragged decode step (KIVI-INT2+Quest Attention + Fused Top-p/XGrammar)."""
    alloc = allocate_megakernel_resources(gpu, strategy, high_state_grammar=workload.high_state_grammar)

    b = workload.batch_size
    l = workload.seq_len
    h_q = workload.num_q_heads
    h_kv = workload.num_kv_heads
    d = workload.head_dim
    v = workload.vocab_size

    active_kv_tokens = max(workload.quest_page_size, int(math.ceil(l * workload.quest_keep_ratio)))

    # KIVI-INT2: 2b/elem + FP16 scale+zero per group G=32 (4 B / 32 = 0.125 B/elem)
    bytes_per_kv_elem = (workload.kivi_bits / 8.0) + (4.0 / workload.quest_page_size)
    kv_bytes_total = b * h_kv * active_kv_tokens * d * 2.0 * bytes_per_kv_elem

    # Quest page min/max metadata scan across all pages (reuses KIVI group scales/zeros)
    num_pages = max(1, l // workload.quest_page_size)
    quest_meta_bytes = b * h_kv * num_pages * d * 1.0

    # XGrammar bitmask (V/8 bytes/seq) + Logits read (V * 2 B FP16/seq)
    xgrammar_mask_bytes = b * (v / 8.0)
    logits_bytes = b * v * 2.0

    base_ctas = b * h_kv
    if strategy in ("unfused_multi_kernel", "tmem_fuse_mega"):
        split_kv = compute_adasplit_kv(
            b, h_kv, l, gpu.num_sms, quest_keep_ratio=workload.quest_keep_ratio
        )
    else:
        split_kv = 1

    total_ctas = base_ctas * split_kv
    active_sms = min(gpu.num_sms, total_ctas)
    sm_util = active_sms / gpu.num_sms

    waves = math.ceil(total_ctas / gpu.num_sms)
    ragged_imbalance = 1.0 + (workload.ragged_cv / math.sqrt(max(1, waves * split_kv))) * 0.35

    # Per-SM MSHR limit: a handful of active SMs cannot saturate full HBM3e controller channels
    eff_bw_frac = min(1.0, 0.04 + 0.96 * math.pow(sm_util, 0.85))
    eff_hbm_gbps = gpu.hbm_bw_gbps * eff_bw_frac

    attn_flops = 4.0 * b * h_q * active_kv_tokens * d
    sampling_flops = 6.0 * b * v
    total_flops = attn_flops + sampling_flops
    eff_tflops = gpu.fp16_tflops * 0.45 * max(0.05, sm_util)
    compute_us = (total_flops / (eff_tflops * 1e12)) * 1e6

    if strategy == "unfused_multi_kernel":
        # 4 separate kernels: Quest filter + KIVI-INT2 Attn + XGrammar mask + Top-p sample
        launch_sync_us = 4.0 * gpu.launch_overhead_us
        interm_bytes = b * h_q * d * 4.0 + b * v * 4.0 + b * h_kv * num_pages * 4.0
        total_hbm_bytes = kv_bytes_total + quest_meta_bytes + xgrammar_mask_bytes + logits_bytes + interm_bytes
        hbm_io_us = (total_hbm_bytes / (eff_hbm_gbps * 1e9)) * 1e6 * ragged_imbalance
        if split_kv > 1:
            launch_sync_us += gpu.launch_overhead_us * 0.7
    else:
        launch_sync_us = gpu.launch_overhead_us
        # Async XGrammar bitmask prefetch overlaps behind KV attention on zero-spill 2-stage pipeline
        overlapped_mask = 0.0 if alloc.feasible_zero_spill else xgrammar_mask_bytes
        total_hbm_bytes = kv_bytes_total + quest_meta_bytes + logits_bytes + overlapped_mask
        hbm_io_us = (total_hbm_bytes / (eff_hbm_gbps * 1e9)) * 1e6 * ragged_imbalance
        if split_kv > 1:
            launch_sync_us += 1.2

    if strategy == "unfused_multi_kernel":
        body_us = hbm_io_us + compute_us * 0.65
    else:
        body_us = max(hbm_io_us, compute_us) + 0.15 * min(hbm_io_us, compute_us)

    # Collision Guardrail C1: Register Spill & TMEM Overflow Penalty
    # Models L1 local-memory stack traffic + HBM spill thrashing + scoreboard serialization.
    # Calibrated to empirical C1 cliff: 28-reg spill on Hopper causes ~3.4x-4.9x slowdown;
    # 92-reg uniform spill causes ~6.0x-9.5x collapse; 16-reg spill causes ~2.1x-2.6x slowdown.
    spill_penalty_us = 0.0
    if alloc.rf_spill_regs_per_cons_thread > 0 or alloc.tmem_overflow_kb > 0:
        spill_regs = alloc.rf_spill_regs_per_cons_thread
        tiles_per_cta = max(4, int(math.ceil(active_kv_tokens / workload.quest_page_size)))
        # Hot local-memory frame: ~25% of spilled regs miss L1 per tile (rising with spill depth)
        l1_miss_rate = min(0.85, 0.22 + 0.008 * spill_regs)
        spill_bytes_l1 = total_ctas * tiles_per_cta * alloc.cons_threads * spill_regs * 8.0 * 0.20
        spill_bytes_hbm = spill_bytes_l1 * l1_miss_rate
        l1_bw_total_gbps = gpu.l1_bw_gbps_per_sm * active_sms
        l1_time_us = (spill_bytes_l1 / (l1_bw_total_gbps * 1e9)) * 1e6
        hbm_spill_time_us = (spill_bytes_hbm / (eff_hbm_gbps * 1e9)) * 1e6
        # Scoreboard serialization scales with spill depth & body duration
        serial_penalty_us = body_us * (0.075 * spill_regs)
        # Fixed stack prologue/epilogue + TMEM-to-RF eviction stall
        prologue_us = (1.4 * spill_regs + 0.25 * alloc.tmem_overflow_kb) * waves
        spill_penalty_us = l1_time_us + hbm_spill_time_us + serial_penalty_us + prologue_us

    smem_stall_us = alloc.smem_overflow_kb * 1.5 * waves if alloc.smem_overflow_kb > 0 else 0.0
    total_us = launch_sync_us + body_us + spill_penalty_us + smem_stall_us
    tokens_per_sec = (b / total_us) * 1e6 if total_us > 0 else 0.0

    return KernelTiming(
        strategy=strategy,
        gpu_name=gpu.name,
        batch_size=b,
        seq_len=l,
        total_us=total_us,
        compute_us=compute_us,
        hbm_io_us=hbm_io_us,
        launch_sync_us=launch_sync_us,
        spill_penalty_us=spill_penalty_us,
        smem_stall_us=smem_stall_us,
        active_sms=active_sms,
        sm_utilization=sm_util,
        split_kv=split_kv,
        allocation=alloc,
        tokens_per_sec=tokens_per_sec,
    )
