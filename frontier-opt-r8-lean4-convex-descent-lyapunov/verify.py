"""
Standalone verification suite for frontier-opt-r8-lean4-convex-descent-lyapunov.
Asserts:
  1. Lean 4 compilation of proofs.lean (>=16 pure Init theorems, 0 sorry, 0 Mathlib, 0 axioms).
  2. Zero Lyapunov potential violations & zero descent lemma violations across
     GD, Nesterov-AGM, Preconditioned-GD, and Non-Convex PL-GD.
  3. Nesterov-AGM exhibits non-monotone objective steps (>0) yet 0 Lyapunov violations,
     and strictly dominates GD by >100x at k=200.
  4. Preconditioned-GD strictly dominates both GD and Nesterov-AGM.
  5. Negative-curvature saddle escape achieves strict function decrease while GD stalls.
Exits 0 on PASS.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_all_audits

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    cleaned = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    assert not re.search(r"\bsorry\b", cleaned), "Found forbidden 'sorry' in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", cleaned), "Found forbidden 'import Mathlib'"
    assert not re.search(r"^\s*axiom\s+", cleaned, flags=re.MULTILINE), "Found forbidden 'axiom'"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", cleaned, flags=re.MULTILINE)
    assert len(theorems) >= 16, f"Expected >=16 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()
    n_thms = verify_lean_proofs()
    results, saddle = run_all_audits()

    by_alg = {r.algorithm: r for r in results}
    gd = by_alg["GD (eta=1/L)"]
    agm = by_alg["Nesterov-AGM"]
    pgd = by_alg["Precond-GD (k'=10)"]
    pl = by_alg["PL-GD (non-convex)"]

    for r in results:
        assert r.lyapunov_violations == 0, f"Lyapunov violation in {r.algorithm}: {r.lyapunov_violations}"
        assert r.descent_violations == 0, f"Descent violation in {r.algorithm}: {r.descent_violations}"
        assert r.max_lyapunov_delta <= 1e-9, f"Positive Lyapunov delta in {r.algorithm}: {r.max_lyapunov_delta}"
        assert r.final_gap < r.init_gap

    # Rate dominance checks
    assert agm.non_monotone_obj_steps > 10, "Expected non-monotone objective ripples in Nesterov-AGM"
    assert gd.final_gap / agm.final_gap > 100.0, "Expected >100x Nesterov rate dominance over GD"
    assert pgd.final_gap < agm.final_gap * 1e-10, "Expected Precond-GD linear rate dominance"
    assert pl.final_gap < 1e-50, "Expected global linear convergence on NonConvex-PL"

    # Saddle escape check
    assert saddle["f_gd"] == saddle["f_saddle"]
    assert saddle["f_escaped"] < saddle["f_saddle"] - 0.1
    assert saddle["min_eig"] < 0.0

    dt = time.perf_counter() - t0
    print(f"[PASS] Lean 4 proofs verified: {n_thms} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")
    print(
        f"[PASS] ConvexQuad(k=100, 200 steps): GD={gd.final_gap:.2e} | "
        f"Nesterov-AGM={agm.final_gap:.2e} ({gd.final_gap/agm.final_gap:.0f}x better, "
        f"{agm.non_monotone_obj_steps} non-mono steps, 0 Lyap viols) | "
        f"Precond-GD={pgd.final_gap:.2e}"
    )
    print(
        f"[PASS] NonConvex-PL(d=32): final_gap={pl.final_gap:.2e} (0 PL contraction viols) | "
        f"Saddle escape decrease={saddle['decrease']:.6f}"
    )
    print(f"[PASS] All frontier-opt-r8-lean4-convex-descent-lyapunov checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
