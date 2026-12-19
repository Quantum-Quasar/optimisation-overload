"""Unit & parity tests for `ppo-gae-critic-offload-colocate`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    default_workloads,
    eval_alg1_hybrid_colocate_async_swap,
    eval_alg2_elastic_split_colocate_prefetch,
    eval_d1_naive_all_resident,
    eval_d2_static_disaggregated_4pool,
    eval_d3_sync_stop_the_world_offload,
    verify_exact_gae_ppo_parity,
)


def test_exact_gae_ppo_parity():
    p = verify_exact_gae_ppo_parity(seed=123, seq_len=256)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13


def test_d1_all_resident_ooms_all_workloads():
    for w in default_workloads():
        d1 = eval_d1_naive_all_resident(w)
        assert d1.oom is True
        assert d1.peak_hbm_gb > w.hbm_gb


def test_novel_algs_zero_oom():
    for w in default_workloads():
        a1 = eval_alg1_hybrid_colocate_async_swap(w)
        a2 = eval_alg2_elastic_split_colocate_prefetch(w)
        assert not a1.oom
        assert not a2.oom
        assert a2.peak_hbm_gb <= w.hbm_gb


def test_alg2_cuts_swap_traffic_over_60pct():
    for w in default_workloads():
        a2 = eval_alg2_elastic_split_colocate_prefetch(w)
        d3 = eval_d3_sync_stop_the_world_offload(w)
        assert a2.swap_bytes_gb <= 0.40 * d3.swap_bytes_gb


def test_alg2_dominates_d2_and_d3_throughput():
    for w in default_workloads():
        a2 = eval_alg2_elastic_split_colocate_prefetch(w)
        d2 = eval_d2_static_disaggregated_4pool(w)
        d3 = eval_d3_sync_stop_the_world_offload(w)
        assert a2.throughput_steps_per_hr > d3.throughput_steps_per_hr * 1.35
        assert a2.throughput_steps_per_hr > d2.throughput_steps_per_hr


def test_alg1_beats_sync_stop_the_world():
    for w in default_workloads():
        a1 = eval_alg1_hybrid_colocate_async_swap(w)
        d3 = eval_d3_sync_stop_the_world_offload(w)
        assert a1.step_time_ms < d3.step_time_ms
        assert a1.exposed_swap_ms < d3.exposed_swap_ms
