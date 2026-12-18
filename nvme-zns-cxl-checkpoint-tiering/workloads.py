"""Deterministic workload generators for concurrent AI checkpointing + KV/dataset streaming.

All workloads use fixed PRNG seeds for 100% reproducibility across machines.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List


@dataclass(frozen=True)
class WriteOp:
    """A logical write operation entering the storage engine."""

    op_id: int
    tick: int
    stream_class: str          # "ckpt", "kv_hot", "kv_warm", "dataset_cold"
    generation_id: int         # Checkpoint generation ID (or -1 for non-checkpoint)
    size_mb: float             # Logical payload size in MB
    io_granularity_kb: int     # Native application write granularity (e.g., 16 KB, 32 KB, 64 KB)
    expire_tick: int           # Tick at which this data becomes logically dead/invalid
    stream_rank: int = 0       # Originating GPU rank / KV shard ID (for open-zone stress)


@dataclass(frozen=True)
class TickWorkload:
    """All storage traffic arriving in a single 1-second simulation tick."""

    tick: int
    writes: List[WriteOp]
    expired_generations: List[int]
    dataset_read_gb: float
    read_probes: int
    is_checkpoint_burst: bool
    checkpoint_burst_rate_gbps: float


@dataclass(frozen=True)
class WorkloadTrace:
    """Complete deterministic workload trace."""

    name: str
    seed: int
    num_ticks: int
    checkpoint_keep_generations: int
    num_concurrent_ranks: int
    ticks: List[TickWorkload]


def generate_train_ckpt_kv_stream(
    seed: int = 42,
    num_ticks: int = 160,
    ckpt_interval: int = 20,
    ckpt_size_gb: float = 12.0,
    ckpt_keep: int = 2,
    kv_hot_gb_per_tick: float = 1.8,
    kv_warm_gb_per_tick: float = 0.8,
    dataset_read_gb_per_tick: float = 6.0,
    read_probes_per_tick: int = 60,
    num_ranks: int = 8,
) -> WorkloadTrace:
    """Workload A: Concurrent LLM training async checkpoints + KV spills + dataset reads.

    - Periodic async checkpoints (long-lived, deleted atomically per generation after `ckpt_keep`).
    - Short-lived KV-cache spills (`kv_hot`, TTL 4-7 ticks, 16 KB pages).
    - Medium-lived KV-cache pages (`kv_warm`, TTL 18-28 ticks, 32 KB pages).
    - Continuous dataset-streaming reads (`dataset_read_gb_per_tick`, 256 KB sequential chunks).
    """
    rng = random.Random(seed)
    ticks: List[TickWorkload] = []
    op_counter = 0
    gen_counter = 0
    active_gens: List[int] = []

    for t in range(num_ticks):
        writes: List[WriteOp] = []
        expired_gens: List[int] = []
        is_ckpt = (t % ckpt_interval == 0)
        burst_rate = 0.0

        ckpt_ops: List[WriteOp] = []
        if is_ckpt:
            gen_id = gen_counter
            gen_counter += 1
            active_gens.append(gen_id)
            while len(active_gens) > ckpt_keep:
                expired_gens.append(active_gens.pop(0))

            burst_rate = ckpt_size_gb
            n_chunks = 24
            chunk_mb = (ckpt_size_gb * 1024.0) / n_chunks
            expire_at = t + ckpt_interval * ckpt_keep
            for c in range(n_chunks):
                ckpt_ops.append(
                    WriteOp(
                        op_id=op_counter,
                        tick=t,
                        stream_class="ckpt",
                        generation_id=gen_id,
                        size_mb=chunk_mb,
                        io_granularity_kb=64,
                        expire_tick=expire_at,
                        stream_rank=c % num_ranks,
                    )
                )
                op_counter += 1

        # Short-lived KV spills (high churn, 16 KB native granularity)
        hot_ops: List[WriteOp] = []
        n_hot = 12
        hot_chunk_mb = (kv_hot_gb_per_tick * 1024.0) / n_hot
        for i in range(n_hot):
            ttl = rng.randint(4, 7)
            hot_ops.append(
                WriteOp(
                    op_id=op_counter,
                    tick=t,
                    stream_class="kv_hot",
                    generation_id=-1,
                    size_mb=hot_chunk_mb,
                    io_granularity_kb=16,
                    expire_tick=t + ttl,
                    stream_rank=(t + i) % num_ranks,
                )
            )
            op_counter += 1

        # Medium-lived KV spills (32 KB native granularity)
        warm_ops: List[WriteOp] = []
        n_warm = 8
        warm_chunk_mb = (kv_warm_gb_per_tick * 1024.0) / n_warm
        for i in range(n_warm):
            ttl = rng.randint(18, 28)
            warm_ops.append(
                WriteOp(
                    op_id=op_counter,
                    tick=t,
                    stream_class="kv_warm",
                    generation_id=-1,
                    size_mb=warm_chunk_mb,
                    io_granularity_kb=32,
                    expire_tick=t + ttl,
                    stream_rank=(t + i) % num_ranks,
                )
            )
            op_counter += 1

        # Interleave concurrent checkpoint, hot-KV, and warm-KV writes in submission order
        max_len = max(len(ckpt_ops), len(hot_ops), len(warm_ops))
        for idx in range(max_len):
            if idx < len(ckpt_ops):
                writes.append(ckpt_ops[idx])
            if idx < len(hot_ops):
                writes.append(hot_ops[idx])
            if idx < len(warm_ops):
                writes.append(warm_ops[idx])

        # Mild deterministic variation in dataset read volume
        read_jitter = 1.0 + 0.08 * (rng.random() - 0.5)
        ticks.append(
            TickWorkload(
                tick=t,
                writes=writes,
                expired_generations=expired_gens,
                dataset_read_gb=dataset_read_gb_per_tick * read_jitter,
                read_probes=read_probes_per_tick,
                is_checkpoint_burst=is_ckpt,
                checkpoint_burst_rate_gbps=burst_rate,
            )
        )

    return WorkloadTrace(
        name="train_ckpt_kv_stream",
        seed=seed,
        num_ticks=num_ticks,
        checkpoint_keep_generations=ckpt_keep,
        num_concurrent_ranks=num_ranks,
        ticks=ticks,
    )


def generate_heavy_burst_ckpt(
    seed: int = 101,
    num_ticks: int = 144,
    ckpt_interval: int = 12,
    ckpt_size_gb: float = 18.0,
    ckpt_keep: int = 2,
) -> WorkloadTrace:
    """Workload B: High-frequency heavy checkpoint bursts (18 GB/s > 10 GB/s ZNS) + 7.5 GB/s reads."""
    trace = generate_train_ckpt_kv_stream(
        seed=seed,
        num_ticks=num_ticks,
        ckpt_interval=ckpt_interval,
        ckpt_size_gb=ckpt_size_gb,
        ckpt_keep=ckpt_keep,
        kv_hot_gb_per_tick=2.4,
        kv_warm_gb_per_tick=1.0,
        dataset_read_gb_per_tick=7.5,
        read_probes_per_tick=60,
        num_ranks=8,
    )
    return WorkloadTrace(
        name="heavy_burst_ckpt",
        seed=trace.seed,
        num_ticks=trace.num_ticks,
        checkpoint_keep_generations=trace.checkpoint_keep_generations,
        num_concurrent_ranks=trace.num_concurrent_ranks,
        ticks=trace.ticks,
    )


def generate_multi_rank_open_zone_stress(
    seed: int = 202,
    num_ticks: int = 100,
    num_ranks: int = 48,
) -> WorkloadTrace:
    """Workload C: 48 concurrent GPU ranks / KV buckets exceeding ZNS max_open_zones = 14."""
    rng = random.Random(seed)
    ticks: List[TickWorkload] = []
    op_counter = 0
    gen_counter = 0
    active_gens: List[int] = []
    ckpt_interval = 20
    ckpt_keep = 2

    for t in range(num_ticks):
        writes: List[WriteOp] = []
        expired_gens: List[int] = []
        is_ckpt = (t % ckpt_interval == 0)
        burst_rate = 0.0

        if is_ckpt:
            gen_id = gen_counter
            gen_counter += 1
            active_gens.append(gen_id)
            while len(active_gens) > ckpt_keep:
                expired_gens.append(active_gens.pop(0))
            burst_rate = 12.0
            chunk_mb = (12.0 * 1024.0) / num_ranks
            for r in range(num_ranks):
                writes.append(
                    WriteOp(
                        op_id=op_counter,
                        tick=t,
                        stream_class="ckpt",
                        generation_id=gen_id,
                        size_mb=chunk_mb,
                        io_granularity_kb=64,
                        expire_tick=t + ckpt_interval * ckpt_keep,
                        stream_rank=r,
                    )
                )
                op_counter += 1

        # All 48 ranks emit concurrent short-lived KV spills every tick
        kv_mb_per_rank = (2.4 * 1024.0) / num_ranks
        for r in range(num_ranks):
            ttl = rng.randint(4, 8)
            writes.append(
                WriteOp(
                    op_id=op_counter,
                    tick=t,
                    stream_class="kv_hot",
                    generation_id=-1,
                    size_mb=kv_mb_per_rank,
                    io_granularity_kb=16,
                    expire_tick=t + ttl,
                    stream_rank=r,
                )
            )
            op_counter += 1

        ticks.append(
            TickWorkload(
                tick=t,
                writes=writes,
                expired_generations=expired_gens,
                dataset_read_gb=5.5,
                read_probes=50,
                is_checkpoint_burst=is_ckpt,
                checkpoint_burst_rate_gbps=burst_rate,
            )
        )

    return WorkloadTrace(
        name="multi_rank_open_zone_stress",
        seed=seed,
        num_ticks=num_ticks,
        checkpoint_keep_generations=ckpt_keep,
        num_concurrent_ranks=num_ranks,
        ticks=ticks,
    )
