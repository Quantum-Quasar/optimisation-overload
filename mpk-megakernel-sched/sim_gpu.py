"""Pathway A: SM-Level Discrete-Event Simulator for Transformer Layer Execution.

Simulates a full Transformer layer DAG:
    RMSNorm_1 -> QKV -> RoPE -> Attn -> O_Proj -> AllReduce -> RMSNorm_2 -> SwiGLU

Across 4 execution architectures:
  1. Eager (kernel-per-operator with host launch overhead S and global grid barriers)
  2. Monolithic CUDA Graph (low node launch overhead, global grid barriers, static shape)
  3. Piecewise CUDA Graph (captured static segments + eager dynamic Attention, optional padding)
  4. Persistent Megakernel (MPK) (in-kernel SM producer-consumer task queue, fine-grained
     tile dependencies, cross-operator SRAM/L2 pipelining, unified register/SMEM footprint)

Also supports arbitrary contiguous sub-megakernel partitions for Pathway D.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from hardware_models import (
    GPUSpec,
    H100_SXM5,
    LLAMA3_8B_TP1,
    ModelConfig,
    OccupancyAndSpillMetrics,
    compute_occupancy_and_spill,
)

OP_NAMES: Tuple[str, ...] = (
    "RMSNorm_1",
    "QKV",
    "RoPE",
    "Attn",
    "O_Proj",
    "AllReduce",
    "RMSNorm_2",
    "SwiGLU",
)


@dataclass(frozen=True)
class OpProfile:
    """Per-operator baseline register, SMEM, and tiling profile when run standalone."""

    name: str
    regs_per_thread: int
    smem_kb: float
    threads_per_cta: int
    is_dynamic: bool = False  # True for Attention (ragged KV cache)
    is_collective: bool = False  # True for NVLink AllReduce


# Realistic Hopper/Blackwell standalone kernel profiles (CUTLASS 3.x / FlashAttention-3 / Triton)
STANDALONE_OP_PROFILES: Dict[str, OpProfile] = {
    "RMSNorm_1": OpProfile("RMSNorm_1", regs_per_thread=48, smem_kb=16.0, threads_per_cta=256),
    "QKV": OpProfile("QKV", regs_per_thread=128, smem_kb=112.0, threads_per_cta=384),
    "RoPE": OpProfile("RoPE", regs_per_thread=40, smem_kb=12.0, threads_per_cta=256),
    "Attn": OpProfile("Attn", regs_per_thread=160, smem_kb=164.0, threads_per_cta=384, is_dynamic=True),
    "O_Proj": OpProfile("O_Proj", regs_per_thread=128, smem_kb=112.0, threads_per_cta=384),
    "AllReduce": OpProfile("AllReduce", regs_per_thread=48, smem_kb=16.0, threads_per_cta=256, is_collective=True),
    "RMSNorm_2": OpProfile("RMSNorm_2", regs_per_thread=48, smem_kb=16.0, threads_per_cta=256),
    "SwiGLU": OpProfile("SwiGLU", regs_per_thread=136, smem_kb=128.0, threads_per_cta=384),
}


@dataclass
class TileTask:
    """Single SM-schedulable tile (CTA) task inside the layer DAG."""

    task_id: int
    op_idx: int
    op_name: str
    flops: float
    weight_bytes: float  # HBM weight / KV cache bytes
    act_in_bytes: float  # Input activation bytes (can be SRAM/L2-pipelined in MPK)
    act_out_bytes: float  # Output activation bytes (can be SRAM/L2-pipelined in MPK)
    nvlink_bytes: float = 0.0
    deps: List[int] = field(default_factory=list)
    sram_pipelined_in: bool = False
    sram_pipelined_out: bool = False


@dataclass
class SimResult:
    """Detailed execution metrics returned by the discrete-event simulator."""

    mode: str
    gpu_name: str
    model_name: str
    num_tokens: int
    padded_tokens: int
    kv_len: int
    total_time_us: float
    compute_and_mem_us: float
    launch_overhead_us: float
    barrier_and_queue_us: float
    comm_us: float
    hbm_bytes_total: float
    hbm_bytes_saved_sram: float
    sm_utilization: float
    op_latencies_us: Dict[str, float]
    spill_metrics: Optional[OccupancyAndSpillMetrics] = None


def _build_layer_dag(
    model: ModelConfig,
    gpu: GPUSpec,
    num_tokens: int,
    kv_len: int,
    is_prefill: bool = False,
    padded_static_tokens: Optional[int] = None,
) -> List[TileTask]:
    """Construct tile-level DAG for all 8 operators in a Transformer layer.

    Uses Split-K tiling on small-batch GEMVs (QKV, O_Proj, SwiGLU) so all SMs
    saturate HBM bandwidth just like production cuBLAS / CUTLASS / MPK kernels.
    """
    t_static = padded_static_tokens if padded_static_tokens is not None else num_tokens
    t_attn = num_tokens
    b_el = model.dtype_bytes
    d = model.d_model
    d_qkv = model.d_qkv_local
    d_q = model.d_q_local
    d_ff = model.d_ff_local

    tasks: List[TileTask] = []
    op_task_ids: Dict[int, List[int]] = {i: [] for i in range(len(OP_NAMES))}

    def add_task(
        op_idx: int,
        flops: float,
        weight_bytes: float,
        act_in_bytes: float,
        act_out_bytes: float,
        deps: List[int],
        nvlink_bytes: float = 0.0,
        sram_in: bool = False,
        sram_out: bool = False,
    ) -> int:
        tid = len(tasks)
        tasks.append(
            TileTask(
                task_id=tid,
                op_idx=op_idx,
                op_name=OP_NAMES[op_idx],
                flops=flops,
                weight_bytes=weight_bytes,
                act_in_bytes=act_in_bytes,
                act_out_bytes=act_out_bytes,
                nvlink_bytes=nvlink_bytes,
                deps=deps,
                sram_pipelined_in=sram_in,
                sram_pipelined_out=sram_out,
            )
        )
        op_task_ids[op_idx].append(tid)
        return tid

    tile_m = 1 if t_static <= 16 else (16 if t_static <= 64 else 64)
    n_m_tiles = max(1, math.ceil(t_static / tile_m))

    # 0. RMSNorm_1
    n_rms1 = min(gpu.num_sms, max(n_m_tiles, min(t_static, 32)))
    rms1_flops_tot = 5.0 * t_static * d
    rms1_w_tot = d * b_el
    rms1_act_tot = t_static * d * b_el
    for _ in range(n_rms1):
        add_task(
            0,
            flops=rms1_flops_tot / n_rms1,
            weight_bytes=rms1_w_tot / n_rms1,
            act_in_bytes=rms1_act_tot / n_rms1,
            act_out_bytes=rms1_act_tot / n_rms1,
            deps=[],
            sram_in=False,
            sram_out=True,
        )

    # 1. QKV Projection: [T_static, d] x [d, d_qkv] with Split-K for small batches
    tile_n_qkv = 64 if t_static <= 32 else 128
    base_qkv_tiles = max(1, math.ceil(d_qkv / tile_n_qkv) * n_m_tiles)
    split_k_qkv = max(1, math.ceil(gpu.num_sms / base_qkv_tiles)) if t_static <= 32 else 1
    n_qkv_tiles = min(base_qkv_tiles * split_k_qkv, gpu.num_sms * 3)
    qkv_flops_tot = 2.0 * t_static * d * d_qkv
    qkv_w_tot = d * d_qkv * b_el
    qkv_in_tot = t_static * d * b_el
    qkv_out_tot = t_static * d_qkv * b_el
    for i in range(n_qkv_tiles):
        dep_idx = op_task_ids[0][i % len(op_task_ids[0])]
        add_task(
            1,
            flops=qkv_flops_tot / n_qkv_tiles,
            weight_bytes=qkv_w_tot / n_qkv_tiles,
            act_in_bytes=qkv_in_tot / n_qkv_tiles,
            act_out_bytes=qkv_out_tot / n_qkv_tiles,
            deps=[dep_idx],
            sram_in=True,
            sram_out=True,
        )

    # 2. RoPE
    d_qk = (model.n_heads_q_local + model.n_heads_kv_local) * model.head_dim
    n_rope_tiles = min(gpu.num_sms, max(1, (model.n_heads_q_local + model.n_heads_kv_local) * min(n_m_tiles, 4)))
    rope_flops_tot = 6.0 * t_static * d_qk
    rope_act_tot = t_static * d_qk * b_el
    for i in range(n_rope_tiles):
        dep_idx = op_task_ids[1][i % len(op_task_ids[1])]
        add_task(
            2,
            flops=rope_flops_tot / n_rope_tiles,
            weight_bytes=d_qk * b_el / n_rope_tiles,
            act_in_bytes=rope_act_tot / n_rope_tiles,
            act_out_bytes=rope_act_tot / n_rope_tiles,
            deps=[dep_idx],
            sram_in=True,
            sram_out=True,
        )

    # 3. Attention (GQA FlashAttention / FlashDecoding on exact t_attn tokens)
    if is_prefill:
        attn_flops_tot = 2.0 * (t_attn * t_attn) * d_q
        kv_bytes_tot = 2.0 * t_attn * model.n_heads_kv_local * model.head_dim * b_el
        n_attn_tiles = min(gpu.num_sms * 4, max(gpu.num_sms, model.n_heads_q_local * math.ceil(t_attn / 64)))
    else:
        attn_flops_tot = 4.0 * t_attn * kv_len * d_q
        kv_bytes_tot = 2.0 * t_attn * kv_len * model.n_heads_kv_local * model.head_dim * b_el
        kv_splits = max(1, math.ceil(gpu.num_sms / max(1, model.n_heads_q_local * min(t_attn, 4))))
        n_attn_tiles = min(gpu.num_sms * 2, model.n_heads_q_local * kv_splits * min(t_attn, 4))

    attn_in_tot = t_attn * d_qkv * b_el
    attn_out_tot = t_attn * d_q * b_el
    for i in range(n_attn_tiles):
        dep_idx = op_task_ids[2][i % len(op_task_ids[2])]
        add_task(
            3,
            flops=attn_flops_tot / n_attn_tiles,
            weight_bytes=kv_bytes_tot / n_attn_tiles,
            act_in_bytes=attn_in_tot / n_attn_tiles,
            act_out_bytes=attn_out_tot / n_attn_tiles,
            deps=[dep_idx],
            sram_in=True,
            sram_out=True,
        )

    # 4. O_Proj: [T_static, d_q] x [d_q, d] with Split-K for small batches
    tile_n_o = 64 if t_static <= 32 else 128
    base_o_tiles = max(1, math.ceil(d / tile_n_o) * n_m_tiles)
    split_k_o = max(1, math.ceil(gpu.num_sms / base_o_tiles)) if t_static <= 32 else 1
    n_o_tiles = min(base_o_tiles * split_k_o, gpu.num_sms * 3)
    o_flops_tot = 2.0 * t_static * d_q * d
    o_w_tot = d_q * d * b_el
    o_in_tot = t_static * d_q * b_el
    o_out_tot = t_static * d * b_el
    for i in range(n_o_tiles):
        dep_idx = op_task_ids[3][i % len(op_task_ids[3])]
        add_task(
            4,
            flops=o_flops_tot / n_o_tiles,
            weight_bytes=o_w_tot / n_o_tiles,
            act_in_bytes=o_in_tot / n_o_tiles,
            act_out_bytes=o_out_tot / n_o_tiles,
            deps=[dep_idx],
            sram_in=True,
            sram_out=True,
        )

    # 5. AllReduce (NVLink collective if tp_size > 1, else lightweight residual add)
    if model.tp_size > 1:
        n_ar_tiles = min(gpu.num_sms // 2, max(16, n_o_tiles // 2))
        ar_factor = 2.0 * (model.tp_size - 1) / model.tp_size
        ar_bytes_tot = ar_factor * t_static * d * b_el
        ar_flops_tot = 2.0 * t_static * d
    else:
        n_ar_tiles = min(32, max(1, n_m_tiles))
        ar_bytes_tot = 0.0
        ar_flops_tot = float(t_static * d)
    ar_act_tot = t_static * d * b_el
    for i in range(n_ar_tiles):
        dep_idx = op_task_ids[4][i % len(op_task_ids[4])]
        add_task(
            5,
            flops=ar_flops_tot / n_ar_tiles,
            weight_bytes=0.0,
            act_in_bytes=ar_act_tot / n_ar_tiles,
            act_out_bytes=ar_act_tot / n_ar_tiles,
            deps=[dep_idx],
            nvlink_bytes=ar_bytes_tot / n_ar_tiles,
            sram_in=True,
            sram_out=True,
        )

    # 6. RMSNorm_2
    n_rms2 = n_rms1
    rms2_flops_tot = 5.0 * t_static * d
    rms2_w_tot = d * b_el
    rms2_act_tot = t_static * d * b_el
    for i in range(n_rms2):
        dep_idx = op_task_ids[5][i % len(op_task_ids[5])]
        add_task(
            6,
            flops=rms2_flops_tot / n_rms2,
            weight_bytes=rms2_w_tot / n_rms2,
            act_in_bytes=rms2_act_tot / n_rms2,
            act_out_bytes=rms2_act_tot / n_rms2,
            deps=[dep_idx],
            sram_in=True,
            sram_out=True,
        )

    # 7. SwiGLU (Gate + Up + SiLU + Down) with Split-K for small batches
    tile_n_ff = 128
    base_ff_tiles = max(1, math.ceil(d_ff / tile_n_ff) * n_m_tiles)
    split_k_ff = max(1, math.ceil(gpu.num_sms / base_ff_tiles)) if t_static <= 32 else 1
    n_ff_tiles = min(base_ff_tiles * split_k_ff, gpu.num_sms * 4)
    ff_flops_tot = 6.0 * t_static * d * d_ff + 4.0 * t_static * d_ff
    ff_w_tot = 3.0 * d * d_ff * b_el
    ff_in_tot = t_static * d * b_el
    ff_out_tot = t_static * d * b_el
    for i in range(n_ff_tiles):
        dep_idx = op_task_ids[6][i % len(op_task_ids[6])]
        add_task(
            7,
            flops=ff_flops_tot / n_ff_tiles,
            weight_bytes=ff_w_tot / n_ff_tiles,
            act_in_bytes=ff_in_tot / n_ff_tiles,
            act_out_bytes=ff_out_tot / n_ff_tiles,
            deps=[dep_idx],
            sram_in=True,
            sram_out=False,
        )

    return tasks


def _estimate_tile_duration_us(
    task: TileTask,
    gpu: GPUSpec,
    spill: OccupancyAndSpillMetrics,
    sram_pipelined_in: bool,
    sram_pipelined_out: bool,
    l2_hit_prob: float,
) -> Tuple[float, float, float, float]:
    """Compute tile execution duration (us), HBM bytes, saved bytes, and NVLink comm (us)."""
    eff_tflops_sm = gpu.tflops_per_sm * spill.compute_efficiency
    t_compute_us = task.flops / (eff_tflops_sm * 1e6)

    saved_bytes = 0.0
    hbm_act_bytes = 0.0
    if sram_pipelined_in and task.sram_pipelined_in:
        saved_bytes += task.act_in_bytes
    else:
        hbm_act_bytes += task.act_in_bytes * (1.0 - l2_hit_prob)

    if sram_pipelined_out and task.sram_pipelined_out:
        saved_bytes += task.act_out_bytes
    else:
        hbm_act_bytes += task.act_out_bytes * (1.0 - l2_hit_prob)

    hbm_bytes = task.weight_bytes + hbm_act_bytes
    l2_bytes = (task.act_in_bytes + task.act_out_bytes) - hbm_act_bytes - saved_bytes

    eff_hbm_bw_sm = max(
        1.0,
        gpu.hbm_bw_per_sm_gb_s * spill.bw_efficiency - spill.spill_bw_overhead_gb_s_per_sm,
    )
    t_hbm_us = hbm_bytes / (eff_hbm_bw_sm * 1e3)
    t_l2_us = max(0.0, l2_bytes) / (gpu.l2_bw_per_sm_gb_s * 1e3)

    # Apply direct spill LSU/miss stall multiplier (without double-counting occupancy)
    base_eff = 0.5 * (spill.compute_efficiency / 0.95) + 0.5 * (spill.bw_efficiency / 0.94)
    spill_stall_mult = spill.effective_slowdown * max(0.15, base_eff)
    t_sm_us = max(t_compute_us, t_hbm_us + t_l2_us) * max(1.0, spill_stall_mult)

    t_comm_us = 0.0
    if task.nvlink_bytes > 0:
        bw_per_tile = gpu.nvlink_bw_gb_s / 16.0
        t_comm_us = task.nvlink_bytes / (bw_per_tile * 1e3)
        t_sm_us = max(t_sm_us, t_comm_us)

    t_sm_us = max(0.15, t_sm_us)
    return t_sm_us, hbm_bytes, saved_bytes, t_comm_us


def _run_sm_des_segment(
    tasks: List[TileTask],
    gpu: GPUSpec,
    spill_by_op: Dict[int, OccupancyAndSpillMetrics],
    enable_sram_pipeline: bool,
    queue_dispatch_us: float,
    l2_hit_prob: float,
    nvlink_base_latency_us: float,
    start_time_us: float = 0.0,
) -> Tuple[float, float, float, float, float, Dict[int, float]]:
    """Run SM-level discrete-event simulation for a set of tasks inside a single kernel/megakernel."""
    if not tasks:
        return start_time_us, 0.0, 0.0, 0.0, 0.0, {}

    task_map = {t.task_id: t for t in tasks}
    local_ids = set(task_map.keys())

    in_degree: Dict[int, int] = {}
    children: Dict[int, List[int]] = {tid: [] for tid in local_ids}
    for t in tasks:
        local_deps = [d for d in t.deps if d in local_ids]
        in_degree[t.task_id] = len(local_deps)
        for d in local_deps:
            children[d].append(t.task_id)

    ready_heap: List[Tuple[float, int, int]] = []
    for t in tasks:
        if in_degree[t.task_id] == 0:
            heapq.heappush(ready_heap, (start_time_us, t.op_idx, t.task_id))

    sm_heap: List[Tuple[float, int]] = [(start_time_us, sm) for sm in range(gpu.num_sms)]
    heapq.heapify(sm_heap)

    task_end_time: Dict[int, float] = {}
    dep_max_finish: Dict[int, float] = {tid: start_time_us for tid in local_ids}
    op_start: Dict[int, float] = {}
    op_end: Dict[int, float] = {}

    total_busy_sm_us = 0.0
    total_hbm_bytes = 0.0
    total_saved_bytes = 0.0
    total_comm_us = 0.0
    nvlink_base_charged = False

    completed = 0
    total_tasks = len(tasks)

    while completed < total_tasks:
        ready_t, op_idx, tid = heapq.heappop(ready_heap)
        task = task_map[tid]
        sm_free_t, sm_id = heapq.heappop(sm_heap)

        exec_start = max(ready_t, sm_free_t) + queue_dispatch_us

        local_deps = [d for d in task.deps if d in local_ids]
        sram_in = enable_sram_pipeline and (len(local_deps) > 0)
        sram_out = enable_sram_pipeline and (len(children[tid]) > 0)

        dur_us, hbm_b, saved_b, comm_b_us = _estimate_tile_duration_us(
            task=task,
            gpu=gpu,
            spill=spill_by_op[op_idx],
            sram_pipelined_in=sram_in,
            sram_pipelined_out=sram_out,
            l2_hit_prob=l2_hit_prob,
        )

        if task.nvlink_bytes > 0 and not nvlink_base_charged:
            dur_us += nvlink_base_latency_us
            comm_b_us += nvlink_base_latency_us
            nvlink_base_charged = True

        exec_end = exec_start + dur_us
        task_end_time[tid] = exec_end
        heapq.heappush(sm_heap, (exec_end, sm_id))

        total_busy_sm_us += dur_us
        total_hbm_bytes += hbm_b
        total_saved_bytes += saved_b
        total_comm_us += comm_b_us

        if op_idx not in op_start or exec_start < op_start[op_idx]:
            op_start[op_idx] = exec_start
        if op_idx not in op_end or exec_end > op_end[op_idx]:
            op_end[op_idx] = exec_end

        completed += 1

        for child_id in children[tid]:
            if exec_end > dep_max_finish[child_id]:
                dep_max_finish[child_id] = exec_end
            in_degree[child_id] -= 1
            if in_degree[child_id] == 0:
                heapq.heappush(ready_heap, (dep_max_finish[child_id], task_map[child_id].op_idx, child_id))

    end_time_us = max(task_end_time.values()) if task_end_time else start_time_us
    op_span_us = {op_i: op_end[op_i] - op_start[op_i] for op_i in op_start}
    return end_time_us, total_busy_sm_us, total_hbm_bytes, total_saved_bytes, total_comm_us, op_span_us


def simulate_layer(
    mode: str,
    gpu: GPUSpec = H100_SXM5,
    model: ModelConfig = LLAMA3_8B_TP1,
    num_tokens: int = 1,
    kv_len: int = 2048,
    is_prefill: bool = False,
    launch_overhead_us: float = 5.0,
    padded_tokens: Optional[int] = None,
    mpk_regs_demand: int = 168,
    mpk_smem_kb: float = 176.0,
    mpk_queue_dispatch_us: float = 0.20,
    mpk_layers_amortized: int = 32,
    custom_partitions: Optional[List[Tuple[int, ...]]] = None,
    partition_regs_smem: Optional[List[Tuple[int, float]]] = None,
) -> SimResult:
    """Simulate one full Transformer layer under the chosen execution mode."""
    t_pad = padded_tokens if (mode in ("piecewise_cg", "monolithic_cg", "hybrid") and padded_tokens is not None) else num_tokens
    if mode == "monolithic_cg":
        tasks = _build_layer_dag(model, gpu, num_tokens=t_pad, kv_len=kv_len, is_prefill=is_prefill, padded_static_tokens=t_pad)
    else:
        tasks = _build_layer_dag(model, gpu, num_tokens=num_tokens, kv_len=kv_len, is_prefill=is_prefill, padded_static_tokens=t_pad)

    act_working_mb = (t_pad * model.d_model * model.dtype_bytes * 4) / (1024.0 ** 2)
    l2_hit_prob = max(0.05, min(0.85, 0.85 * math.exp(-act_working_mb / max(1.0, 0.5 * gpu.l2_size_mb))))

    tasks_by_op: Dict[int, List[TileTask]] = {i: [] for i in range(len(OP_NAMES))}
    for t in tasks:
        tasks_by_op[t.op_idx].append(t)

    standalone_spill: Dict[int, OccupancyAndSpillMetrics] = {}
    for idx, name in enumerate(OP_NAMES):
        prof = STANDALONE_OP_PROFILES[name]
        standalone_spill[idx] = compute_occupancy_and_spill(
            gpu=gpu,
            regs_demand=prof.regs_per_thread,
            smem_kb=prof.smem_kb,
            threads_per_cta=prof.threads_per_cta,
        )

    cur_time = 0.0
    total_busy_sm_us = 0.0
    total_hbm_bytes = 0.0
    total_saved_bytes = 0.0
    total_comm_us = 0.0
    launch_overhead_total = 0.0
    barrier_and_queue_total = 0.0
    op_latencies: Dict[str, float] = {}
    reported_spill: Optional[OccupancyAndSpillMetrics] = None

    if mode == "eager":
        grid_barrier_us = 1.8
        for op_idx in range(len(OP_NAMES)):
            op_tasks = tasks_by_op[op_idx]
            if op_idx == 5 and model.tp_size == 1:
                launch_overhead_total += launch_overhead_us * 0.5
                cur_time += launch_overhead_us * 0.5
            else:
                launch_overhead_total += launch_overhead_us
                cur_time += launch_overhead_us

            end_t, busy_sm, hbm_b, saved_b, comm_u, _ = _run_sm_des_segment(
                tasks=op_tasks,
                gpu=gpu,
                spill_by_op=standalone_spill,
                enable_sram_pipeline=False,
                queue_dispatch_us=0.0,
                l2_hit_prob=l2_hit_prob,
                nvlink_base_latency_us=gpu.nvlink_latency_us,
                start_time_us=cur_time,
            )
            op_latencies[OP_NAMES[op_idx]] = end_t - cur_time
            total_busy_sm_us += busy_sm
            total_hbm_bytes += hbm_b
            total_saved_bytes += saved_b
            total_comm_us += comm_u
            cur_time = end_t
            if op_idx < len(OP_NAMES) - 1:
                barrier_and_queue_total += grid_barrier_us
                cur_time += grid_barrier_us

    elif mode == "monolithic_cg":
        cg_node_us = 0.65
        grid_barrier_us = 1.0
        launch_overhead_total += 1.5
        cur_time += 1.5
        for op_idx in range(len(OP_NAMES)):
            op_tasks = tasks_by_op[op_idx]
            launch_overhead_total += cg_node_us
            cur_time += cg_node_us
            end_t, busy_sm, hbm_b, saved_b, comm_u, _ = _run_sm_des_segment(
                tasks=op_tasks,
                gpu=gpu,
                spill_by_op=standalone_spill,
                enable_sram_pipeline=False,
                queue_dispatch_us=0.0,
                l2_hit_prob=l2_hit_prob,
                nvlink_base_latency_us=gpu.nvlink_latency_us,
                start_time_us=cur_time,
            )
            op_latencies[OP_NAMES[op_idx]] = end_t - cur_time
            total_busy_sm_us += busy_sm
            total_hbm_bytes += hbm_b
            total_saved_bytes += saved_b
            total_comm_us += comm_u
            cur_time = end_t
            if op_idx < len(OP_NAMES) - 1:
                barrier_and_queue_total += grid_barrier_us
                cur_time += grid_barrier_us

    elif mode == "piecewise_cg":
        cg_node_us = 0.65
        cg_seg_entry_us = 1.8
        grid_barrier_us = 1.0
        for op_idx in range(len(OP_NAMES)):
            op_tasks = tasks_by_op[op_idx]
            if op_idx in (0, 4):
                launch_overhead_total += cg_seg_entry_us + cg_node_us
                cur_time += cg_seg_entry_us + cg_node_us
            elif op_idx == 3:
                launch_overhead_total += launch_overhead_us
                cur_time += launch_overhead_us
            else:
                launch_overhead_total += cg_node_us
                cur_time += cg_node_us

            end_t, busy_sm, hbm_b, saved_b, comm_u, _ = _run_sm_des_segment(
                tasks=op_tasks,
                gpu=gpu,
                spill_by_op=standalone_spill,
                enable_sram_pipeline=False,
                queue_dispatch_us=0.0,
                l2_hit_prob=l2_hit_prob,
                nvlink_base_latency_us=gpu.nvlink_latency_us,
                start_time_us=cur_time,
            )
            op_latencies[OP_NAMES[op_idx]] = end_t - cur_time
            total_busy_sm_us += busy_sm
            total_hbm_bytes += hbm_b
            total_saved_bytes += saved_b
            total_comm_us += comm_u
            cur_time = end_t
            if op_idx < len(OP_NAMES) - 1:
                b_cost = 1.8 if op_idx in (2, 3) else grid_barrier_us
                barrier_and_queue_total += b_cost
                cur_time += b_cost

    elif mode == "mpk":
        launch_amort = launch_overhead_us / max(1, mpk_layers_amortized)
        launch_overhead_total += launch_amort
        cur_time += launch_amort

        mpk_spill = compute_occupancy_and_spill(
            gpu=gpu,
            regs_demand=mpk_regs_demand,
            smem_kb=mpk_smem_kb,
            threads_per_cta=384,
        )
        reported_spill = mpk_spill
        spill_map = {i: mpk_spill for i in range(len(OP_NAMES))}

        end_t, busy_sm, hbm_b, saved_b, comm_u, spans = _run_sm_des_segment(
            tasks=tasks,
            gpu=gpu,
            spill_by_op=spill_map,
            enable_sram_pipeline=True,
            queue_dispatch_us=mpk_queue_dispatch_us,
            l2_hit_prob=l2_hit_prob,
            nvlink_base_latency_us=gpu.nvlink_latency_us * 0.65,
            start_time_us=cur_time,
        )
        for op_i, span_u in spans.items():
            op_latencies[OP_NAMES[op_i]] = span_u
        total_busy_sm_us += busy_sm
        total_hbm_bytes += hbm_b
        total_saved_bytes += saved_b
        total_comm_us += comm_u
        est_waves = max(1.0, len(tasks) / gpu.num_sms)
        barrier_and_queue_total = est_waves * mpk_queue_dispatch_us
        cur_time = end_t

    elif mode == "hybrid":
        if not custom_partitions or not partition_regs_smem or len(custom_partitions) != len(partition_regs_smem):
            raise ValueError("hybrid mode requires custom_partitions and matching partition_regs_smem")

        for p_idx, (op_group, (p_regs, p_smem)) in enumerate(zip(custom_partitions, partition_regs_smem)):
            group_tasks = [t for op_i in op_group for t in tasks_by_op[op_i]]
            is_single_dynamic_attn = (len(op_group) == 1 and op_group[0] == 3)
            if is_single_dynamic_attn:
                l_cost = launch_overhead_us
            else:
                l_cost = 1.2 if p_idx > 0 else 1.5
            launch_overhead_total += l_cost
            cur_time += l_cost

            p_spill = compute_occupancy_and_spill(
                gpu=gpu,
                regs_demand=p_regs,
                smem_kb=p_smem,
                threads_per_cta=384,
            )
            spill_map = {op_i: p_spill for op_i in op_group}
            enable_sram = len(op_group) > 1
            q_disp = mpk_queue_dispatch_us if len(op_group) > 1 else 0.0

            end_t, busy_sm, hbm_b, saved_b, comm_u, spans = _run_sm_des_segment(
                tasks=group_tasks,
                gpu=gpu,
                spill_by_op=spill_map,
                enable_sram_pipeline=enable_sram,
                queue_dispatch_us=q_disp,
                l2_hit_prob=l2_hit_prob,
                nvlink_base_latency_us=gpu.nvlink_latency_us * (0.70 if len(op_group) > 1 else 1.0),
                start_time_us=cur_time,
            )
            for op_i, span_u in spans.items():
                op_latencies[OP_NAMES[op_i]] = span_u
            total_busy_sm_us += busy_sm
            total_hbm_bytes += hbm_b
            total_saved_bytes += saved_b
            total_comm_us += comm_u
            if len(op_group) > 1:
                barrier_and_queue_total += max(1.0, len(group_tasks) / gpu.num_sms) * q_disp
            cur_time = end_t
            if p_idx < len(custom_partitions) - 1:
                b_cost = 1.2
                barrier_and_queue_total += b_cost
                cur_time += b_cost

    else:
        raise ValueError(f"Unknown simulation mode: {mode}")

    compute_and_mem_us = max(0.0, cur_time - launch_overhead_total - barrier_and_queue_total)
    sm_util = min(1.0, total_busy_sm_us / max(1e-6, cur_time * gpu.num_sms))

    return SimResult(
        mode=mode,
        gpu_name=gpu.name,
        model_name=model.name,
        num_tokens=num_tokens,
        padded_tokens=t_pad,
        kv_len=kv_len,
        total_time_us=cur_time,
        compute_and_mem_us=compute_and_mem_us,
        launch_overhead_us=launch_overhead_total,
        barrier_and_queue_us=barrier_and_queue_total,
        comm_us=total_comm_us,
        hbm_bytes_total=total_hbm_bytes,
        hbm_bytes_saved_sram=total_saved_bytes,
        sm_utilization=sm_util,
        op_latencies_us=op_latencies,
        spill_metrics=reported_spill,
    )
