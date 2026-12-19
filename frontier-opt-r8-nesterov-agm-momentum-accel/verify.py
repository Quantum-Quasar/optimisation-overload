"""
Standalone verification script for frontier-opt-r8-nesterov-agm-momentum-accel.
Verifies:
  1. Pure Lean 4 proofs (`proofs.lean`) via `/home/spark/.elan/bin/lean`
     (zero Mathlib, zero sorry, zero custom axioms, >= 12 theorems).
  2. Deterministic simulator (`sim.py`):
     - O(1/k^2) vs O(1/k) smooth-convex rate dominance (Nesterov slope strictly steeper
       by >1.0 and gap at k=400 >100x smaller than GD).
     - O(sqrt(kappa) log(1/eps)) scaling speedup across kappa = 10^2, 10^3, 10^4
       (>= 60x vs GD at kappa = 10^4).
     - O'Donoghue-Candes adaptive restart eliminates 100% of non-monotone ripples (0 ripples)
       on quadratics and L2-logistic regression.
     - Step-size instability (eta > 1/L for NAG, eta > 2/L for GD) diverges as predicted.
Exits 0 on PASS.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import sim

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
LEAN_BIN = "/home/spark/.elan/bin/lean"


def check_lean_proofs() -> int:
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert "import Mathlib" not in code_only, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >=12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, proofs_path],
        cwd=LAB_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def check_simulation() -> dict:
    res = sim.run_full_benchmark()
    qs = {r["kappa"]: r for r in res["quad_sweep"]}

    # 1. Quadratic sqrt(kappa) speedup & 0-ripple restart dominance
    assert qs[100]["speedup_vs_gd"] >= 5.0
    assert qs[1000]["speedup_vs_gd"] >= 15.0
    assert qs[10_000]["speedup_vs_gd"] >= 60.0
    for k in [100, 1000, 10_000]:
        assert qs[k]["nag_restart_ripples"] == 0
        assert qs[k]["nag_ripples"] >= 50
        assert qs[k]["nag_restart_iters"] < qs[k]["nag_iters"]
        assert qs[k]["nag_restart_iters"] < qs[k]["hb_iters"]

    # 2. Smooth convex O(1/k^2) vs O(1/k) slope dominance
    sl = res["smooth_slopes"]
    assert sl["nesterov_slope"] < -2.0
    assert sl["nesterov_slope"] < sl["gd_slope"] - 1.5
    assert sl["gap_ratio_at_400"] > 100.0

    # 3. L2-Logistic Regression dominance + 0 ripples
    lg = res["logistic"]
    assert lg["speedup_vs_gd"] >= 4.0
    assert lg["nag_restart_ripples"] == 0
    assert lg["nag_ripples"] > 20
    assert lg["nag_restart_iters"] < lg["hb_iters"] < lg["gd_iters"]

    # 4. Step-size instability graveyard verified
    gi = res["graveyard_instability"]
    assert gi["gd_eta_205_diverged"] is True
    assert gi["nag_eta_150_diverged"] is True

    return res


def main() -> int:
    t0 = time.perf_counter()
    n_thms = check_lean_proofs()
    res = check_simulation()
    elapsed = time.perf_counter() - t0

    qs = {r["kappa"]: r for r in res["quad_sweep"]}
    sl = res["smooth_slopes"]
    lg = res["logistic"]

    print(f"[PASS] Lean 4 verification: {n_thms} pure Init theorems (0 sorry, 0 axioms, 0 Mathlib)")
    print(
        f"[PASS] Quadratic kappa=10^4: NAG+Restart={qs[10_000]['nag_restart_iters']} iters (0 ripples) "
        f"vs GD={qs[10_000]['gd_iters']} ({qs[10_000]['speedup_vs_gd']}x speedup), "
        f"HeavyBall={qs[10_000]['hb_iters']}, NAG={qs[10_000]['nag_iters']} ({qs[10_000]['nag_ripples']} ripples)"
    )
    print(
        f"[PASS] Smooth O(1/k^2) vs O(1/k): NAG slope={sl['nesterov_slope']} vs GD={sl['gd_slope']} "
        f"({sl['gap_ratio_at_400']}x smaller gap @ k=400)"
    )
    print(
        f"[PASS] L2-Logistic: NAG+Restart={lg['nag_restart_iters']} iters (0 ripples, {lg['speedup_vs_gd']}x vs GD={lg['gd_iters']}) | "
        f"Runtime: {elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
