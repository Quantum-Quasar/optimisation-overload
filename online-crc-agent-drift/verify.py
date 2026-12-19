"""Deterministic verification contract for `online-crc-agent-drift`.

Checks:
1. All 4 policies across 4 non-stationary drift scenarios (seed=20261218).
2. KKT multi-stage DAG error-budget feasibility and machine-precision stationarity.
3. Graveyard `breaks_at` falsification thresholds (G1-G4).
4. Pure Lean 4 Init proof check (`$HOME/.elan/bin/lean proofs.lean`, 0 sorry, 0 axioms).

Exits 0 on PASS, non-zero on any check failure.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import numpy as np

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from experiments import format_summary_table, run_graveyard_sweeps, run_main_matrix
from algorithms import solve_kkt_dag_budget


def _check_lean_proofs() -> None:
    lean_bin = os.path.join(os.path.expanduser("~"), ".elan", "bin", "lean")
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        raise AssertionError(f"Missing proofs.lean at {proofs_path}")
    with open(proofs_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    for forbidden in ("import Mathlib", "sorry", "axiom "):
        # Ignore comments mentioning them in the header docblock
        code_lines = [
            ln for ln in text.splitlines()
            if not ln.strip().startswith("--") and not ln.strip().startswith("*")
        ]
        # Strip block comment /- ... -/
        body = "\n".join(code_lines)
        if "/-" in body and "-/" in body:
            start = body.index("/-")
            end = body.index("-/") + 2
            body = body[:start] + body[end:]
        if forbidden in body:
            raise AssertionError(f"Forbidden token {forbidden!r} found in Lean proof body")

    if not os.path.isfile(lean_bin):
        raise AssertionError(f"Lean binary not found at {lean_bin}")
    proc = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Lean 4 verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )


def main() -> int:
    t0 = time.perf_counter()

    # 1. Main benchmark matrix
    res = run_main_matrix(alpha=0.05, n_queries=5000, n_cal=500, seed=20261218)
    print(format_summary_table(res))

    # Gate 1: Stationary risk & cost savings
    stat_on = res["stationary"]["online_acd_crc"]
    assert stat_on.empirical_risk <= 0.05, f"Stationary risk {stat_on.empirical_risk}"
    assert stat_on.savings_vs_frontier_pct >= 70.0, f"Stationary savings {stat_on.savings_vs_frontier_pct}"

    # Gate 2: Abrupt shift dominates Static, Naive, and Periodic Recal
    ab_st = res["abrupt_shift"]["static_split_crc"]
    ab_nv = res["abrupt_shift"]["naive_uncalibrated"]
    ab_pr = res["abrupt_shift"]["periodic_recal_500"]
    ab_on = res["abrupt_shift"]["online_acd_crc"]
    assert ab_on.empirical_risk < 0.06, f"Abrupt E[R]={ab_on.empirical_risk}"
    assert ab_on.peak_window_risk < 0.10, f"Abrupt PeakR={ab_on.peak_window_risk}"
    assert ab_on.recovery_time < ab_pr.recovery_time, f"RecT {ab_on.recovery_time} >= {ab_pr.recovery_time}"
    assert ab_on.post_shift_risk < ab_st.post_shift_risk / 5.0
    assert ab_on.post_shift_risk < ab_nv.post_shift_risk / 5.0

    # Gate 3: Gradual drift risk control & peak reduction
    gr_pr = res["gradual_drift"]["periodic_recal_500"]
    gr_on = res["gradual_drift"]["online_acd_crc"]
    assert gr_on.empirical_risk < 0.055
    assert gr_on.peak_window_risk < gr_pr.peak_window_risk / 2.0

    # Gate 4: Bursty adversarial OOD spikes
    bu_pr = res["bursty_spikes"]["periodic_recal_500"]
    bu_on = res["bursty_spikes"]["online_acd_crc"]
    assert bu_on.empirical_risk <= 0.05
    assert bu_on.peak_window_risk < bu_pr.peak_window_risk / 5.0
    assert bu_on.savings_vs_frontier_pct >= 55.0

    # Gate 5: KKT DAG stationarity & union bound
    eps, kkt_res = solve_kkt_dag_budget(0.05, ood_pressure=0.5)
    assert abs(float(np.sum(eps)) - 0.05) < 1e-12
    assert kkt_res < 1e-12
    assert float(np.max(stat_on.kkt_residuals)) < 1e-12

    # Gate 6: Graveyard thresholds reproducible
    grav = run_graveyard_sweeps(alpha=0.05, n_queries=5000, n_cal=500, seed=20261218)
    g1_sev15 = next(r for r in grav["static_split_crc_severity"] if r["drift_severity"] == 0.15)
    assert g1_sev15["post_shift_risk"] > 0.10
    g2_tiny = next(r for r in grav["fixed_tiny_eta_abrupt"] if r["eta"] == 0.005)
    assert g2_tiny["recovery_time"] >= 500
    g3_high = next(r for r in grav["fixed_high_eta_stationary"] if r["eta"] == 0.8)
    assert g3_high["empirical_risk"] > 0.055
    g4_del = next(r for r in grav["delayed_feedback_bursty"] if r["delay"] == 100.0)
    assert g4_del["peak_window_risk"] > 0.30

    # Gate 7: Lean 4 core Init proofs
    _check_lean_proofs()

    elapsed = time.perf_counter() - t0
    print(f"\n[PASS] online-crc-agent-drift verified in {elapsed:.2f}s (KKT res={kkt_res:.2e}, Lean 4 Init PASS)")
    assert elapsed < 20.0, f"Verification exceeded 20s budget: {elapsed:.2f}s"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
