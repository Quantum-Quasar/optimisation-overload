"""Thorough pytest suite for `fused-rmsnorm-rope-swiglu-bandwidth` (`FuseBound-ElemOps`)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    HIDDEN_DIMS,
    HardwareSpec,
    run_benchmark_grid,
    run_numerical_parity_check,
    simulate_kernel,
)


@pytest.mark.parametrize("d", HIDDEN_DIMS)
def test_exact_fp64_numerical_parity(d: int) -> None:
    res = run_numerical_parity_check(d, tokens=8, seed=20261218)
    assert res["rope_fp64_max_err"] < 1e-13
    assert res["swiglu_fp64_max_err"] < 1e-13
    assert res["max_fp64_err"] < 1e-13


@pytest.mark.parametrize("d", HIDDEN_DIMS)
def test_exact_hbm_traffic_reduction_ratios(d: int) -> None:
    u = simulate_kernel("unfused_eager", d, tokens=2048)
    p = simulate_kernel("partial_fusion", d, tokens=2048, unfused_time_us=u.total_time_us)
    f = simulate_kernel("fusebound_elemops", d, tokens=2048, unfused_time_us=u.total_time_us)

    assert u.base_tensor_passes == 13
    assert p.base_tensor_passes == 9
    assert f.base_tensor_passes == 7
    assert math.isclose(u.total_hbm_bytes / f.total_hbm_bytes, 13.0 / 7.0, rel_tol=1e-12)
    assert math.isclose(p.total_hbm_bytes / f.total_hbm_bytes, 9.0 / 7.0, rel_tol=1e-12)
    assert f.arithmetic_intensity > p.arithmetic_intensity > u.arithmetic_intensity


@pytest.mark.parametrize("d", HIDDEN_DIMS)
def test_fusebound_stays_within_register_budget_zero_spills(d: int) -> None:
    hw = HardwareSpec()
    f = simulate_kernel("fusebound_elemops", d, tokens=2048, hw=hw)
    assert f.regs_per_thread <= hw.reg_cap_per_thread
    assert f.spilled_regs == 0
    assert f.spill_hbm_bytes == 0
    assert math.isclose(f.warp_occupancy, 1.0, abs_tol=1e-12)


def test_overfused_spill_penalty_crossover() -> None:
    grid = dict(run_benchmark_grid(HIDDEN_DIMS, tokens=2048))
    # At D=4096, overfused still beats unfused slightly but already loses to partial & fusebound
    o4 = grid[4096]["overfused_spill"]
    p4 = grid[4096]["partial_fusion"]
    f4 = grid[4096]["fusebound_elemops"]
    assert o4.spilled_regs > 0
    assert o4.total_time_us > p4.total_time_us > f4.total_time_us

    # At D >= 8192, spill traffic exceeds saved HBM passes -> slower than unfused eager!
    for d in (8192, 12288, 16384):
        u = grid[d]["unfused_eager"]
        o = grid[d]["overfused_spill"]
        assert o.spill_hbm_bytes > (u.base_hbm_bytes - o.base_hbm_bytes)
        assert o.total_hbm_bytes > u.total_hbm_bytes
        assert o.total_time_us > u.total_time_us
        assert o.speedup_vs_unfused < 1.0


def test_fusebound_beats_all_baselines_across_grid() -> None:
    for d, rmap in run_benchmark_grid(HIDDEN_DIMS, tokens=2048):
        f = rmap["fusebound_elemops"]
        assert f.total_time_us < rmap["partial_fusion"].total_time_us
        assert f.total_time_us < rmap["unfused_eager"].total_time_us
        assert f.total_time_us < rmap["overfused_spill"].total_time_us
        assert f.speedup_vs_unfused >= 1.94


def test_memory_bound_roofline_regime() -> None:
    for d, rmap in run_benchmark_grid(HIDDEN_DIMS, tokens=2048):
        for m, r in rmap.items():
            assert r.mem_time_us > r.comp_time_us, f"{m} at D={d} expected memory-bound"


def test_graveyard_fp16_rmsnorm_overflow() -> None:
    res = run_numerical_parity_check(8192, tokens=4)
    assert res["fp16_accum_overflow"] == 1.0


def test_small_batch_launch_overhead_amplifies_fusion_gain() -> None:
    u = simulate_kernel("unfused_eager", 4096, tokens=64)
    f = simulate_kernel("fusebound_elemops", 4096, tokens=64, unfused_time_us=u.total_time_us)
    assert u.launch_time_us > u.mem_time_us
    assert f.speedup_vs_unfused > 2.5


def test_deterministic_reproducibility() -> None:
    r1 = simulate_kernel("fusebound_elemops", 8192, tokens=2048)
    r2 = simulate_kernel("fusebound_elemops", 8192, tokens=2048)
    assert r1 == r2
