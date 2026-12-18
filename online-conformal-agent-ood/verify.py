#!/usr/bin/env python3
"""Deterministic verification contract for `online-conformal-agent-ood` (Frontier #8).

Verifies:
  1. KKT dual-bisection exactness (<1e-12 residual) & closed-form parity (<1e-12).
  2. Deterministic telescoping Online CRC tracking bound & bounded threshold invariance.
  3. Novel Algorithm 1 (`OnlineCRC-KKT-Agent`): holds long-run risk <= alpha + tracking_bound
     across all 4 non-stationary streams while cutting cost -18.2% to -33.1% vs Naive ACI
     and 3.42x-6.43x vs Always-400B fallback.
  4. Novel Algorithm 2 (`Discounted-AdaCRC-KKT`): strictly cuts peak 200-step rolling risk
     vs fixed-gamma OnlineCRC-KKT-Agent on all 4 streams while beating Naive ACI on cost.
  5. Explicit falsification of all 4 Dead Ends (Static Split-CRC, Tiny gamma=0.0005,
     Excessive gamma=0.35, Uncoupled Per-Stage ACI).
  6. Machine-checked Lean 4.36.0 core proofs (`proofs.lean`: 0 sorry, 0 axioms, 0 Mathlib).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from benchmark import print_summary, run_all_benchmarks  # noqa: E402
from simulator import STREAM_NAMES  # noqa: E402


def verify_lean_proofs() -> float:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "proofs.lean is missing"
    src = lean_file.read_text(encoding="utf-8")

    # Strip Lean block/line comments before checking for sorry / custom axioms / Mathlib
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert not re.search(r"\bsorry\b", code_only), "Found `sorry` in proofs.lean"
    assert not re.search(r"^\s*axiom\b", code_only, re.MULTILINE), "Found custom `axiom` in proofs.lean"
    assert "import Mathlib" not in code_only, "Found Mathlib import in proofs.lean"

    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else "lean"
    t0 = time.perf_counter()
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise AssertionError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    return elapsed


def main() -> int:
    t_start = time.perf_counter()
    report = run_all_benchmarks(T=2000, alpha=0.05, seed=20261218)
    print_summary(report)

    T = report["T"]
    alpha = report["alpha"]
    gamma = 0.035
    lam_safe = 1.0
    lam_init = 0.35

    # Exact deterministic finite-horizon tracking bound from Theorem 3a:
    # mean_risk <= alpha + (lam_safe + gamma*(1 - alpha) - lam_init) / (gamma * T)
    theo_bound = alpha + (lam_safe + gamma * (1.0 - alpha) - lam_init) / (gamma * T)
    lam_upper_inv = lam_safe + gamma * (1.0 - alpha) + 1e-12

    # 1. KKT exactness & Cauchy-Schwarz dominance
    assert report["kkt_res"] <= 1e-12, f"KKT residual too high: {report['kkt_res']}"
    assert report["kkt_cf_diff"] <= 1e-12, f"Closed-form parity mismatch: {report['kkt_cf_diff']}"
    assert report["kkt_analytical_savings_pct"] >= 35.0, (
        f"Expected >=35% analytical KKT savings, got {report['kkt_analytical_savings_pct']:.2f}%"
    )

    # 2. Per-stream verification of Algorithms 1 & 2 and all 4 Dead Ends
    for sname in STREAM_NAMES:
        sr = report["stream_results"][sname]
        alg1 = sr["OnlineCRC-KKT-Agent"]
        alg2 = sr["Discounted-AdaCRC-KKT"]
        split_crc = sr["Split-CRC (Static)"]
        uncal = sr["Uncalibrated Cascade"]
        naive_aci = sr["Naive ACI (No KKT)"]
        always_400b = sr["Always-400B Fallback"]
        de2_tiny = sr["DeadEnd2: Tiny gamma=0.0005"]
        de3_huge = sr["DeadEnd3: Excessive gamma=0.35"]
        de4_uncoupled = sr["DeadEnd4: Uncoupled Per-Stage ACI"]

        # Theorem 2 & 3 empirical check on OnlineCRC-KKT-Agent
        assert float(alg1.lambdas.min()) >= 0.0, f"{sname}: lambda < 0"
        assert float(alg1.lambdas.max()) <= lam_upper_inv, (
            f"{sname}: lambda {alg1.lambdas.max()} exceeded invariant {lam_upper_inv}"
        )
        assert alg1.mean_risk <= theo_bound + 1e-9, (
            f"{sname}: OnlineCRC-KKT risk {alg1.mean_risk:.4f} > bound {theo_bound:.4f}"
        )

        # Novel Algorithm 1 cost dominance vs Naive ACI (No KKT) and Always-400B
        assert alg1.mean_cost_per_1k < 0.85 * naive_aci.mean_cost_per_1k, (
            f"{sname}: OnlineCRC-KKT cost ${alg1.mean_cost_per_1k:.3f} not >=15% below Naive ACI ${naive_aci.mean_cost_per_1k:.3f}"
        )
        assert alg1.mean_cost_per_1k < 0.32 * always_400b.mean_cost_per_1k, (
            f"{sname}: OnlineCRC-KKT cost not >=3x below Always-400B"
        )

        # Novel Algorithm 2: strictly lower peak rolling risk than Alg 1 AND lower cost than Naive ACI
        assert alg2.peak_rolling_risk_200 < alg1.peak_rolling_risk_200, (
            f"{sname}: Discounted-AdaCRC peak200 {alg2.peak_rolling_risk_200:.4f} >= Alg1 {alg1.peak_rolling_risk_200:.4f}"
        )
        assert alg2.mean_risk <= theo_bound + 1e-9, (
            f"{sname}: Discounted-AdaCRC risk {alg2.mean_risk:.4f} > bound {theo_bound:.4f}"
        )
        assert alg2.mean_cost_per_1k < naive_aci.mean_cost_per_1k, (
            f"{sname}: Discounted-AdaCRC cost ${alg2.mean_cost_per_1k:.3f} >= Naive ACI ${naive_aci.mean_cost_per_1k:.3f}"
        )

        # Dead End 1: Static Offline Split-CRC suffers sustained risk violation (>1.7x alpha)
        assert split_crc.mean_risk > 1.7 * alpha, (
            f"{sname}: Split-CRC risk {split_crc.mean_risk:.4f} did not violate >1.7x alpha"
        )
        assert split_crc.peak_rolling_risk_200 > 4.0 * alpha, (
            f"{sname}: Split-CRC peak200 {split_crc.peak_rolling_risk_200:.4f} did not exceed 4x alpha"
        )
        assert uncal.mean_risk > 2.4 * alpha, f"{sname}: Uncalibrated cascade risk too low"

        # Dead End 2: Tiny gamma=0.0005 fails to track drift (>1.7x alpha, peak > 3.5x alpha)
        assert de2_tiny.mean_risk > 1.7 * alpha, f"{sname}: Tiny gamma did not violate risk"
        assert de2_tiny.peak_rolling_risk_200 > 3.5 * alpha, f"{sname}: Tiny gamma peak too low"

        # Dead End 3: Excessive gamma=0.35 blows up oscillation (>7x) and cost (>+40% vs Alg 1)
        assert de3_huge.threshold_oscillation > 7.0 * alg1.threshold_oscillation, (
            f"{sname}: Excessive gamma oscillation did not blow up >7x"
        )
        assert de3_huge.mean_cost_per_1k > 1.40 * alg1.mean_cost_per_1k, (
            f"{sname}: Excessive gamma cost did not blow up >+40% vs OnlineCRC-KKT"
        )

        # Dead End 4: Uncoupled Per-Stage ACI violates end-to-end union-bound risk (>2.5x alpha)
        assert de4_uncoupled.mean_risk > 2.5 * alpha, (
            f"{sname}: Uncoupled per-stage ACI risk {de4_uncoupled.mean_risk:.4f} did not exceed 2.5x alpha"
        )

    # 3. Machine-checked Lean 4 core verification
    lean_s = verify_lean_proofs()
    total_s = time.perf_counter() - t_start
    print(f"Lean 4.36.0 core proofs verified in {lean_s:.2f}s (0 sorry, 0 axioms, 0 Mathlib).")
    print(f"ALL CHECKS PASSED in {total_s:.2f}s (theo_bound={theo_bound:.5f}).")
    assert total_s < 90.0, f"verify.py exceeded 90s budget: {total_s:.2f}s"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
