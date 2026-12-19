"""Unit and parity tests for `fsdp2-dtensor-per-param-shard`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    DEFAULT_WORKLOADS,
    eval_ddp_replicated,
    eval_fsdp1_flatparam,
    eval_per_param_dtensor,
    eval_sync_per_param_noprefetch,
    eval_zerocopy_mp_allgather,
    verify_exact_dtensor_shard_parity,
)


def test_exact_fp64_dtensor_parity_multi_seed() -> None:
    for seed in (7, 42, 99):
        p = verify_exact_dtensor_shard_parity(seed=seed, num_gpus=4, d_out=16, d_in=12, batch=6)
        assert p["max_fwd_err"] < 1e-13
        assert p["max_grad_err"] < 1e-13
        assert p["element_mismatches"] == 0.0


def test_zero_flatparam_fragmentation() -> None:
    for w in DEFAULT_WORKLOADS:
        a1 = eval_per_param_dtensor(w)
        a2 = eval_zerocopy_mp_allgather(w)
        d1 = eval_fsdp1_flatparam(w)
        assert a1.frag_waste_gb == 0.0
        assert a2.frag_waste_gb == 0.0
        assert d1.frag_waste_gb > 0.0


def test_zerocopy_beats_alg1_and_fsdp1() -> None:
    for w in DEFAULT_WORKLOADS:
        a1 = eval_per_param_dtensor(w)
        a2 = eval_zerocopy_mp_allgather(w)
        d1 = eval_fsdp1_flatparam(w)
        assert a2.peak_mem_gb < a1.peak_mem_gb < d1.peak_mem_gb
        assert a2.cast_copy_ms == 0.0
        assert a2.step_time_ms < a1.step_time_ms < d1.step_time_ms


def test_sharding_beats_ddp_replication_memory() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_zerocopy_mp_allgather(w)
        d2 = eval_ddp_replicated(w)
        assert d2.peak_mem_gb / a2.peak_mem_gb >= 6.0


def test_prefetch_beats_sync_blocking_comm() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_zerocopy_mp_allgather(w)
        d3 = eval_sync_per_param_noprefetch(w)
        assert a2.exposed_comm_ms < d3.exposed_comm_ms
        assert d3.step_time_ms / a2.step_time_ms >= 1.25


def test_frozen_lora_savings_scale_with_frozen_frac() -> None:
    # Llama3-70B-8GPU-LoRA has 85% frozen params; FSDP1 wastes optimizer states on frozen slice
    w_lora = DEFAULT_WORKLOADS[1]
    a2 = eval_zerocopy_mp_allgather(w_lora)
    d1 = eval_fsdp1_flatparam(w_lora)
    assert d1.peak_mem_gb / a2.peak_mem_gb >= 2.0
