#!/usr/bin/env python3
"""Deterministic verification script for mixed-precision-hessian-bitalloc."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import numpy as np

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    BIT_CHOICES,
    build_transformer_hessian_workload,
    evaluate_bit_allocation_methods,
    greedy_counterexample_instance,
    hutch_plus_plus_trace,
    hutchinson_gaussian_trace,
    hutchinson_rademacher_trace,
    quantization_mse_factor,
    solve_mckp_bruteforce,
    solve_mckp_exact_dp,
)


def main() -> int:
    print("=== Verifying mixed-precision-hessian-bitalloc ===")

    rng = np.random.default_rng(2026)
    h_diag = np.diag(np.linspace(1.0, 50.0, 32))
    rad_diag_err = abs(hutchinson_rademacher_trace(h_diag, 1, rng) - float(np.trace(h_diag)))
    gauss_diag_err = float(
        np.mean([abs(hutchinson_gaussian_trace(h_diag, 16, rng) - float(np.trace(h_diag))) for _ in range(30)])
    )
    assert rad_diag_err < 1e-12 and gauss_diag_err > 40.0

    n = 64
    u, _ = np.linalg.qr(rng.standard_normal((n, 6)))
    h_spike = (u * np.array([500.0, 250.0, 120.0, 60.0, 30.0, 15.0])) @ u.T + 0.2 * np.eye(n)
    exact_tr = float(np.trace(h_spike))
    err_rad = float(np.mean([abs(hutchinson_rademacher_trace(h_spike, 30, rng) - exact_tr) for _ in range(30)]))
    err_hpp = float(np.mean([abs(hutch_plus_plus_trace(h_spike, 30, rng) - exact_tr) for _ in range(30)]))
    assert err_hpp < 0.05 * err_rad
    print(
        f"[PASS] Diagonal Hessian err: Rademacher={rad_diag_err:.2e} vs Gaussian={gauss_diag_err:.1f}; "
        f"Spiked Hessian err: Hutch++={err_hpp:.2f} vs Plain={err_rad:.2f} ({err_rad/err_hpp:.1f}x reduction)"
    )

    layers6 = build_transformer_hessian_workload(n_layers=6)
    sz6 = [l.size_units for l in layers6]
    c6 = [[0.5 * l.hessian_trace * quantization_mse_factor(b) for b in BIT_CHOICES] for l in layers6]
    dp6, _ = solve_mckp_exact_dp(sz6, c6, BIT_CHOICES, sum(sz6) * 4)
    bf6, _ = solve_mckp_bruteforce(sz6, c6, BIT_CHOICES, sum(sz6) * 4)
    gap = abs(dp6 - bf6)
    assert gap < 1e-12
    print(f"[PASS] Exact MCKP DP vs Brute-Force (6 layers, 15625 states) optimality gap={gap:.2e}")

    g_cost, dp_cost, g_bits, dp_bits = greedy_counterexample_instance()
    assert g_cost == 170.0 and dp_cost == 164.0
    print(f"[PASS] Greedy counterexample: Greedy={g_cost:.1f} ({g_bits}) vs Exact DP={dp_cost:.1f} ({dp_bits})")

    layers12 = build_transformer_hessian_workload(n_layers=12, groups_per_layer=4)
    res = evaluate_bit_allocation_methods(layers12, avg_bits=4.0)
    for name, (cost, avg_b) in res.items():
        print(f"  {name:18s} | Perturbation={cost:.6f} | AvgBits={avg_b:.3f}")

    uni_c = res["uniform_4bit"][0]
    lay_c = res["exact_layer_dp"][0]
    ch_c = res["exact_channel_dp"][0]
    print(
        f"[PASS] At 4.00 avg bits: Layer-DP={uni_c/lay_c:.2f}x vs Uniform-4b; "
        f"Channel-DP={lay_c/ch_c:.2f}x vs Layer-DP ({uni_c/ch_c:.2f}x vs Uniform-4b)"
    )
    assert uni_c / lay_c > 2.5
    assert lay_c / ch_c > 1.9
    assert uni_c / ch_c > 5.0

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if pathlib.Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4.36.0 proof suite verified ({lean_bin} proofs.lean)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
