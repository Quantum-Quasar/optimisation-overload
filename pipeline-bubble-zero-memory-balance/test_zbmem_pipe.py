"""Thorough pytest suite for `pipeline-bubble-zero-memory-balance` (`ZBMem-PipePart`)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    METHODS,
    run_schedule,
    simulate_naive_single_stream_v_cap,
)


@pytest.mark.parametrize("P,M", [(8, 16), (8, 32), (16, 32), (16, 64), (32, 64)])
def test_all_schedules_valid_and_work_conserving(P: int, M: int) -> None:
    for m in METHODS:
        r = run_schedule(m, P, M)
        assert r.schedule_valid, f"{m} invalid at P={P}, M={M}"
        assert math.isclose(r.useful_work, 3.0 * M, abs_tol=1e-9)
        assert r.makespan >= r.useful_work


@pytest.mark.parametrize("P,M", [(8, 16), (16, 32), (32, 64), (32, 128)])
def test_gpipe_and_1f1b_exact_bubble_ratio_and_imbalance(P: int, M: int) -> None:
    gp = run_schedule("gpipe", P, M)
    f1 = run_schedule("1f1b", P, M)
    expected_makespan = 3.0 * (M + P - 1)
    expected_bubble = (P - 1) / (M + P - 1)

    assert math.isclose(gp.makespan, expected_makespan, abs_tol=1e-6)
    assert math.isclose(f1.makespan, expected_makespan, abs_tol=1e-6)
    assert math.isclose(gp.bubble_ratio, expected_bubble, abs_tol=1e-6)
    assert math.isclose(f1.bubble_ratio, expected_bubble, abs_tol=1e-6)

    # GPipe stores all M activations; 1F1B has exact P-to-1 imbalance
    assert math.isclose(gp.max_peak_mem, float(M), abs_tol=1e-6)
    assert math.isclose(f1.max_peak_mem, float(P), abs_tol=1e-6)
    assert math.isclose(f1.min_peak_mem, 1.0, abs_tol=1e-6)
    assert math.isclose(f1.mem_imbalance_ratio, float(P), abs_tol=1e-6)
    assert f1.stage_peak_mem == [float(P - s) for s in range(P)]


@pytest.mark.parametrize("P,M", [(8, 16), (8, 64), (16, 32), (16, 128), (32, 64), (32, 128)])
def test_zbmem_exact_uniform_memory_balance(P: int, M: int) -> None:
    zbm = run_schedule("zbmem_pipepart", P, M)
    expected_mem = 0.5 * (P + 1)
    assert zbm.schedule_valid
    assert math.isclose(zbm.max_peak_mem, expected_mem, abs_tol=1e-6)
    assert math.isclose(zbm.min_peak_mem, expected_mem, abs_tol=1e-6)
    assert math.isclose(zbm.mem_imbalance_ratio, 1.0, abs_tol=1e-6)
    assert all(math.isclose(m, expected_mem, abs_tol=1e-6) for m in zbm.stage_peak_mem)


@pytest.mark.parametrize("P,M", [(8, 16), (8, 64), (16, 32), (16, 128), (32, 64), (32, 128)])
def test_zbmem_dominates_all_baselines_on_bubble_and_peak_memory(P: int, M: int) -> None:
    gp = run_schedule("gpipe", P, M)
    f1 = run_schedule("1f1b", P, M)
    il = run_schedule("interleaved_1f1b", P, M)
    zb1 = run_schedule("unbalanced_zbh1", P, M)
    zbm = run_schedule("zbmem_pipepart", P, M)

    # Exact ZBMem makespan = 3*M + 0.5*(P - 1): 6x smaller absolute bubble than GPipe/1F1B
    assert math.isclose(zbm.makespan, 3.0 * M + 0.5 * (P - 1), abs_tol=1e-6)
    assert zbm.makespan < il.makespan < zb1.makespan < f1.makespan
    assert zbm.bubble_ratio < il.bubble_ratio < zb1.bubble_ratio < gp.bubble_ratio

    # Peak memory strictly beats 1F1B, Interleaved 1F1B, ZB-H1, and GPipe
    assert zbm.max_peak_mem < f1.max_peak_mem
    assert zbm.max_peak_mem < zb1.max_peak_mem
    assert zbm.max_peak_mem < il.max_peak_mem
    assert zbm.max_peak_mem < gp.max_peak_mem


def test_interleaved_1f1b_increases_peak_memory_over_1f1b() -> None:
    for P, M in ((8, 32), (16, 64), (32, 128)):
        f1 = run_schedule("1f1b", P, M)
        il = run_schedule("interleaved_1f1b", P, M)
        assert il.bubble_ratio < f1.bubble_ratio
        assert il.max_peak_mem > f1.max_peak_mem
        assert il.mem_imbalance_ratio > 1.5


def test_unbalanced_zbh1_retains_p_to_1_imbalance() -> None:
    for P, M in ((8, 32), (16, 64), (32, 128)):
        f1 = run_schedule("1f1b", P, M)
        zb1 = run_schedule("unbalanced_zbh1", P, M)
        assert zb1.bubble_ratio < f1.bubble_ratio
        assert math.isclose(zb1.max_peak_mem, float(P), abs_tol=1e-6)
        assert math.isclose(zb1.min_peak_mem, 1.0, abs_tol=1e-6)
        assert math.isclose(zb1.mem_imbalance_ratio, float(P), abs_tol=1e-6)


def test_graveyard_naive_single_stream_v_cap_serializes() -> None:
    bad = simulate_naive_single_stream_v_cap(8, 16)
    good = run_schedule("zbmem_pipepart", 8, 16)
    assert bad.schedule_valid
    assert bad.bubble_ratio > 0.65
    assert bad.makespan > 3.0 * good.makespan


def test_sub_threshold_microbatches_degrade_bubble() -> None:
    # M = 8 < 2*P = 32 violates zero-bubble microbatch threshold
    sub = run_schedule("zbmem_pipepart", 16, 8)
    above = run_schedule("zbmem_pipepart", 16, 32)
    assert sub.schedule_valid
    assert sub.bubble_ratio > 0.20
    assert above.bubble_ratio < 0.08


def test_deterministic_reproducibility() -> None:
    r1 = run_schedule("zbmem_pipepart", 16, 64)
    r2 = run_schedule("zbmem_pipepart", 16, 64)
    assert r1 == r2
