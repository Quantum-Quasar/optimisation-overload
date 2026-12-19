"""Unit and integration tests for `pim-hbm-gemv-offload`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmarks import find_empirical_crossover, run_all_benchmarks  # noqa: E402
from gemv_parity import run_gemv_parity_check  # noqa: E402
from hardware_model import (  # noqa: E402
    B200_PIM,
    H100_PIM,
    GEMVWorkload,
    gpu_latency_us,
    hybpim_batch_router,
    pim_striped_latency_us,
    pim_unstriped_latency_us,
)
from verify import verify_lean_proofs  # noqa: E402


def test_gemv_fp64_parity_and_external_traffic_inflation() -> None:
    p = run_gemv_parity_check(seed=42)
    assert p["fp16_striped_rel_l2"] < 1e-13
    assert p["fp16_unstriped_rel_l2"] < 1e-13
    assert p["int4_striped_rel_l2"] < 1e-13
    assert p["unstriped_ext_bytes"] > 10.0 * p["striped_ext_bytes"]


def test_exact_batch_crossover_formula_matches_empirical() -> None:
    wl_fp16 = GEMVWorkload(m_out=8192, k_in=8192, weight_bytes=2.0)
    wl_int4 = GEMVWorkload(m_out=8192, k_in=8192, weight_bytes=0.5)

    assert math.isclose(H100_PIM.analytical_batch_crossover(2.0), 16.0, abs_tol=1e-9)
    assert math.isclose(H100_PIM.analytical_batch_crossover(0.5), 4.0, abs_tol=1e-9)
    assert math.isclose(B200_PIM.analytical_batch_crossover(2.0), 12.0, abs_tol=1e-9)
    assert math.isclose(B200_PIM.analytical_batch_crossover(0.5), 3.0, abs_tol=1e-9)

    assert find_empirical_crossover(H100_PIM, wl_fp16) == 16
    assert find_empirical_crossover(H100_PIM, wl_int4) == 4
    assert find_empirical_crossover(B200_PIM, wl_fp16) == 12
    assert find_empirical_crossover(B200_PIM, wl_int4) == 3


def test_hybpim_router_dominance_and_graveyard_cliffs() -> None:
    bm = run_all_benchmarks()
    h100 = {int(r["batch"]): r for r in bm["h100_fp16_sweep"]}
    b200 = {int(r["batch"]): r for r in bm["b200_fp16_sweep"]}

    assert h100[1]["router_speedup"] > 5.0
    assert b200[1]["router_speedup"] > 4.5
    assert h100[32]["pim_striped_speedup"] < 0.60
    assert h100[128]["pim_striped_speedup"] < 0.15
    assert b200[128]["pim_striped_speedup"] < 0.12
    assert h100[12]["pim_unstriped_speedup"] < 0.80

    for sweep_name in ("h100_fp16_sweep", "b200_fp16_sweep", "h100_int4_sweep", "b200_int4_sweep"):
        for r in bm[sweep_name]:
            assert r["t_router_us"] <= min(r["t_gpu_us"], r["t_pim_striped_us"]) + 1e-9
            assert r["router_speedup"] >= 1.0 - 1e-9


def test_thermal_power_budget_gating_and_unstriped_penalty() -> None:
    wl = GEMVWorkload(m_out=8192, k_in=8192, weight_bytes=2.0)
    # Full thermal headroom: B=1 and B=4 route to PIM
    assert hybpim_batch_router(H100_PIM, wl, 1, thermal_headroom_ratio=1.0)["route"] == 1.0
    assert hybpim_batch_router(H100_PIM, wl, 4, thermal_headroom_ratio=1.0)["route"] == 1.0

    # 50% thermal headroom (71 W cap): B=1 (56.6 W) stays on PIM, B=4 (80.9 W) falls back to GPU
    r1 = hybpim_batch_router(H100_PIM, wl, 1, thermal_headroom_ratio=0.50)
    r4 = hybpim_batch_router(H100_PIM, wl, 4, thermal_headroom_ratio=0.50)
    assert r1["route"] == 1.0 and r1["speedup_vs_gpu"] > 5.0
    assert r4["route"] == 0.0 and math.isclose(r4["latency_us"], gpu_latency_us(H100_PIM, wl, 4))

    # Un-striped strictly slower than striped at every batch size
    for b in (1, 4, 16, 64):
        ts = pim_striped_latency_us(H100_PIM, wl, b)["latency_us"]
        tu = pim_unstriped_latency_us(H100_PIM, wl, b)["latency_us"]
        assert tu > 1.5 * ts


def test_lean4_proofs_compile_cleanly() -> None:
    ok, n_thms, msg = verify_lean_proofs(LAB_DIR / "proofs.lean")
    assert ok, f"Lean 4 proofs failed: {msg}"
    assert n_thms >= 6
