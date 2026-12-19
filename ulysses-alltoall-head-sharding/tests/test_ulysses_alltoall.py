"""Unit and numerical-parity tests for `ulysses-alltoall-head-sharding`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    UlyssesConfig,
    eval_dead_end_d1_prereplicated_gqa,
    eval_dead_end_d2_sync_no_overlap,
    eval_dead_end_d3_p_exceeds_hq,
    eval_gqa_unreplicated_multicast,
    eval_microchunk_pipelined_overlap,
    run_all_benchmarks,
    verify_exact_ulysses_gqa_parity,
)


def test_exact_fp64_ulysses_gqa_parity() -> None:
    p = verify_exact_ulysses_gqa_parity(seed=77)
    assert p["ulysses_unreplicated_gqa_max_err"] < 1e-13


def test_unreplicated_multicast_cuts_kv_bytes_8x_vs_d1() -> None:
    cfg = UlyssesConfig("test", seq_len=65_536, h_q=64, h_kv=8, head_dim=128, sp_degree=32)
    a1 = eval_gqa_unreplicated_multicast(cfg)
    d1 = eval_dead_end_d1_prereplicated_gqa(cfg)
    assert abs((d1.kv_comm_mb / a1.kv_comm_mb) - 8.0) < 1e-9
    assert abs(a1.kv_comm_reduction - 4.0) < 1e-9


def test_microchunk_overlap_hides_over_60pct_comm() -> None:
    cfg = UlyssesConfig("test", seq_len=131_072, h_q=64, h_kv=8, head_dim=128, sp_degree=16, micro_chunks=4)
    a1 = eval_gqa_unreplicated_multicast(cfg)
    a2 = eval_microchunk_pipelined_overlap(cfg)
    assert a2.overlap_efficiency_pct >= 60.0
    assert a2.exposed_comm_ms < a1.exposed_comm_ms * 0.40
    assert a2.total_latency_ms < a1.total_latency_ms


def test_sync_bulk_d2_has_zero_overlap() -> None:
    cfg = UlyssesConfig("test", seq_len=65_536, h_q=64, h_kv=8, head_dim=128, sp_degree=32)
    d2 = eval_dead_end_d2_sync_no_overlap(cfg)
    assert d2.overlap_efficiency_pct == 0.0
    assert abs(d2.exposed_comm_ms - d2.comm_time_ms) < 1e-9


def test_d3_p_exceeds_hq_forces_dummy_padding() -> None:
    cfg = UlyssesConfig("test", seq_len=65_536, h_q=64, h_kv=8, head_dim=128, sp_degree=16)
    d3 = eval_dead_end_d3_p_exceeds_hq(cfg)
    assert d3.kv_comm_reduction == 0.5


def test_all_benchmarks_deterministic() -> None:
    assert run_all_benchmarks() == run_all_benchmarks()
