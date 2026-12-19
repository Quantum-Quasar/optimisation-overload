"""Unit and parity tests for `pipeline-1f1b-interleaved-mem`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    DEFAULT_WORKLOADS,
    dp_optimal_partition,
    eval_gpipe_baseline,
    eval_hetero_dp_interleaved,
    eval_interleaved_1f1b_balanced,
    eval_naive_uniform_interleaved,
    eval_overchunked_comm_wall,
    uniform_partition,
    verify_exact_microbatch_grad_parity,
)


def test_exact_fp64_grad_accumulation_parity() -> None:
    for seed in (3, 42, 77):
        p = verify_exact_microbatch_grad_parity(seed=seed, num_microbatches=16, dim=32)
        assert p["max_abs_err"] < 1e-13
        assert p["dag_violations"] == 0.0


def test_dp_partition_strictly_reduces_bottleneck_chunk() -> None:
    for w in DEFAULT_WORKLOADS:
        dp_c = dp_optimal_partition(w.layer_fwd_ms, w.num_stages * w.v_chunks)
        un_c = uniform_partition(w.layer_fwd_ms, w.num_stages * w.v_chunks)
        assert abs(sum(dp_c) - sum(w.layer_fwd_ms)) < 1e-9
        assert max(dp_c) < max(un_c)


def test_interleaved_beats_v1_1f1b_bubble() -> None:
    for w in DEFAULT_WORKLOADS:
        a1 = eval_interleaved_1f1b_balanced(w)
        a2 = eval_hetero_dp_interleaved(w)
        assert a2.makespan_ms < a1.makespan_ms
        assert a2.bubble_fraction < a1.bubble_fraction


def test_1f1b_and_interleaved_beat_gpipe_memory() -> None:
    for w in DEFAULT_WORKLOADS:
        a1 = eval_interleaved_1f1b_balanced(w)
        a2 = eval_hetero_dp_interleaved(w)
        d1 = eval_gpipe_baseline(w)
        assert d1.peak_act_mb / a1.peak_act_mb >= 2.0
        assert d1.peak_act_mb / a2.peak_act_mb >= 2.0


def test_hetero_dp_beats_uniform_interleaved() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_hetero_dp_interleaved(w)
        d2 = eval_naive_uniform_interleaved(w)
        assert d2.makespan_ms / a2.makespan_ms >= 1.18


def test_overchunked_hits_p2p_comm_wall() -> None:
    for w in DEFAULT_WORKLOADS:
        a2 = eval_hetero_dp_interleaved(w)
        d3 = eval_overchunked_comm_wall(w)
        assert d3.p2p_handoffs > a2.p2p_handoffs
        assert d3.makespan_ms > a2.makespan_ms
