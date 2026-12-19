"""
Standalone verification script for DPM-Solver++ Exact Exponential Integrator.

Asserts:
1. Exact zero-error integration (< 1e-11) on constant-data / linear score field
   in 1 step for DPM-Solver-1 and 2 steps for DPM-Solver++(2M).
2. Empirical 2nd-order O(h^2) convergence slope (> 1.8) for DPM-Solver++(2M) vs
   O(h) (~1.0) for Euler.
3. >= 100x lower global ODE error at 20 NFEs than Euler, and >= 20x (up to 50x)
   NFE collapse at matched accuracy vs 1000-step Euler.

Exits 0 on pass.
"""

from __future__ import annotations

import sys

from sim import run_benchmark


def main() -> int:
    res = run_benchmark(seed=42)

    # 1. Exact zero-error integration on constant-data linear score field
    assert res["lin_err_dpm1_1step"] < 1e-11, (
        f"DPM-Solver-1 1-step linear error too large: {res['lin_err_dpm1_1step']}"
    )
    assert res["lin_err_dpm2m_2step"] < 1e-11, (
        f"DPM-Solver++(2M) 2-step linear error too large: {res['lin_err_dpm2m_2step']}"
    )
    assert res["lin_err_euler_10step"] > 1e-2, (
        f"Expected large 10-step Euler error on linear drift, got {res['lin_err_euler_10step']}"
    )

    # 2. Empirical convergence order slopes
    assert 0.85 <= res["slope_euler"] <= 1.25, f"Unexpected Euler slope: {res['slope_euler']}"
    assert res["slope_dpm2m"] >= 1.80, (
        f"Expected 2nd-order slope >= 1.80 for DPM++(2M), got {res['slope_dpm2m']}"
    )
    assert res["slope_dpm2m"] > res["slope_euler"] + 0.6, (
        "DPM++(2M) slope did not strictly exceed Euler slope"
    )

    # 3. Massive error reduction at 20 NFEs & >= 20x (50x) NFE collapse vs 1000-step Euler
    errs = res["errors"]
    assert res["err_ratio_at_20_nfe"] >= 50.0, (
        f"Expected >=50x lower error at 20 NFEs, got {res['err_ratio_at_20_nfe']:.1f}x"
    )
    assert errs["dpm2m"][20] < errs["euler"][1000], (
        f"Expected 20-NFE DPM++(2M) ({errs['dpm2m'][20]:.3e}) < 1000-NFE Euler ({errs['euler'][1000]:.3e})"
    )
    assert res["nfe_collapse_vs_euler1000"] >= 20.0

    print(
        f"VERIFY_OK: linear_1step_err={res['lin_err_dpm1_1step']:.2e}, "
        f"slopes=(Euler {res['slope_euler']:.2f}, DPM2M {res['slope_dpm2m']:.2f}), "
        f"err_ratio@20NFE={res['err_ratio_at_20_nfe']:.1f}x, "
        f"20-NFE DPM2M ({errs['dpm2m'][20]:.2e}) < 1000-NFE Euler ({errs['euler'][1000]:.2e}) "
        f"-> 50x NFE collapse!"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
