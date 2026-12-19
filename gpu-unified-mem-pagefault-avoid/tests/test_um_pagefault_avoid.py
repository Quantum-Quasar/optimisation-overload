"""Unit and numerical parity tests for `gpu-unified-mem-pagefault-avoid`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    TrainingWorkload,
    eval_belady_opt_hybrid_recompute_2m,
    eval_compiler_dag_prefetch_2m,
    eval_d1_demand_paged_um_lru,
    eval_d2_prefetch_4kb_tlb_thrash,
    eval_d3_naive_pin_all_oom,
    run_all_benchmarks,
    verify_exact_training_grad_parity,
)


def test_exact_fp64_gradient_parity():
    p = verify_exact_training_grad_parity(seed=77)
    assert p["alg1_grad_err"] < 1e-13
    assert p["alg2_grad_err"] < 1e-13


def test_compiler_dag_prefetch_eliminates_all_page_faults():
    wl = TrainingWorkload("H100-Test", 80.0, 128.0, 40, 1800.0, 14.0, 64.0, 0.35)
    a1 = eval_compiler_dag_prefetch_2m(wl)
    d1 = eval_d1_demand_paged_um_lru(wl)
    assert a1.page_faults_per_step == 0
    assert d1.page_faults_per_step > 1_000_000
    assert d1.step_time_ms >= 5.0 * a1.step_time_ms


def test_2mb_hugepages_cut_tlb_entries_512x():
    wl = TrainingWorkload("H100-TLB", 80.0, 128.0, 40, 1800.0, 14.0, 64.0, 0.35)
    a1 = eval_compiler_dag_prefetch_2m(wl)
    d2 = eval_d2_prefetch_4kb_tlb_thrash(wl)
    assert d2.tlb_entries_per_layer >= 500 * a1.tlb_entries_per_layer
    assert d2.step_time_ms >= 1.40 * a1.step_time_ms


def test_hybrid_recompute_beats_pure_swap_under_heavy_oversub():
    wl = TrainingWorkload("H100-Heavy", 80.0, 176.0, 40, 2800.0, 14.0, 64.0, 0.35)
    a1 = eval_compiler_dag_prefetch_2m(wl)
    a2 = eval_belady_opt_hybrid_recompute_2m(wl)
    assert a2.recompute_ms_per_step > 0.0
    assert a2.step_time_ms < a1.step_time_ms


def test_d3_pin_all_ooms_on_oversubscribed_training():
    wl = TrainingWorkload("GB200-OOM", 192.0, 345.0, 80, 2600.0, 9.0, 450.0, 0.35)
    d3 = eval_d3_naive_pin_all_oom(wl)
    assert d3.oom is True


def test_all_benchmarks_complete():
    rows = run_all_benchmarks()
    assert len(rows) == 4
    for r in rows:
        assert r["alg2"].step_time_ms <= r["alg1"].step_time_ms + 1e-9
        assert r["alg1"].step_time_ms < r["d2"].step_time_ms < r["d1"].step_time_ms
