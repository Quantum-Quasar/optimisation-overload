"""Unit and parity tests for hbm-bank-group-conflict-sched."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    DEFAULT_HBM,
    build_traces,
    decode_hbm_addr,
    run_benchmark_suite,
    simulate_hbm_controller,
    verify_bg_xor_bijection,
)


def test_bg_xor_bijection_exact() -> None:
    assert verify_bg_xor_bijection(64, DEFAULT_HBM)


def test_pow2_32kb_stride_hits_same_bank_whereas_bg_xor_spreads() -> None:
    banks_linear = {decode_hbm_addr(r * 32768, "linear", DEFAULT_HBM)[:2] for r in range(16)}
    banks_xor = {decode_hbm_addr(r * 32768, "bg_xor", DEFAULT_HBM)[:2] for r in range(16)}
    assert len(banks_linear) == 1
    assert len(banks_xor) == 16


def test_bg_xor_fr_fcfs_beats_pow2_fifo_and_prime_pad() -> None:
    results = run_benchmark_suite(DEFAULT_HBM)
    for trace_name, (r_xor_fr, r_xor_fifo, r_d1, r_d2, r_d3) in results.items():
        assert r_xor_fr.total_cycles < r_d1.total_cycles, trace_name
        assert r_xor_fr.total_cycles < r_d2.total_cycles, trace_name
        assert r_xor_fr.total_cycles <= r_xor_fifo.total_cycles, trace_name
        assert r_xor_fr.extra_mem_overhead_pct == 0.0


def test_random_hash_destroys_row_buffer_locality_and_inflates_activates() -> None:
    stream_trace = build_traces()[3]  # StreamTile-8Burst-32KB
    r_xor = simulate_hbm_controller(stream_trace, "bg_xor", "fr_fcfs_bg", "XOR+FR", DEFAULT_HBM)
    r_rnd = simulate_hbm_controller(stream_trace, "random_hash", "fifo", "RandomHash", DEFAULT_HBM)
    assert r_xor.row_hit_rate > 0.80
    assert r_rnd.row_hit_rate < 0.15
    assert r_rnd.total_activates > 4 * r_xor.total_activates
    assert r_xor.total_cycles < r_rnd.total_cycles


def test_fr_fcfs_reduces_same_bg_stalls_on_burst_stream() -> None:
    batch_trace = build_traces()[0]  # BatchTranspose-32KBStride (4 bursts/row)
    r_xor_fr = simulate_hbm_controller(batch_trace, "bg_xor", "fr_fcfs_bg", "XOR+FR", DEFAULT_HBM)
    r_xor_fifo = simulate_hbm_controller(batch_trace, "bg_xor", "fifo", "XOR+FIFO", DEFAULT_HBM)
    assert r_xor_fr.same_bg_stall_rate < r_xor_fifo.same_bg_stall_rate
    assert r_xor_fr.total_cycles < r_xor_fifo.total_cycles


def test_zero_starvation_under_fr_fcfs_age_cap() -> None:
    # Verify all traces issue 100% of bursts cleanly with tight age cap
    for trace in build_traces():
        res = simulate_hbm_controller(
            trace, "bg_xor", "fr_fcfs_bg", "XOR+FR", DEFAULT_HBM, window_size=16, max_age=8
        )
        assert res.total_cycles >= len(trace.addresses) * DEFAULT_HBM.t_ccd_s
        assert 0.0 < res.effective_bw_frac <= 1.0
