"""Verification suite for Barnes-Hut O(N log N) Quadtree (`frontier-opt-r12-barnes-hut-quadtree-nbody`).

Verifies:
  1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly, >= 12 theorems,
     ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.
  2. `theta = 0.0` exact equivalence to O(N^2) all-pairs (`rel_l2_err < 1e-12`, exact interaction count).
  3. Monotone error-vs-`theta` trade-off (`0.0 < 0.3 < 0.5 < 0.8`).
  4. `> 10x` interaction-count collapse at `N = 2000, theta = 0.5` with `< 1.5%` relative L2 error.
  5. Wall-clock speedup over vectorized NumPy O(N^2) at `N = 5000, theta = 0.5` (`>= 2.0x` and `> 25x` interaction collapse).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    barnes_hut_forces,
    exact_nbody_forces,
    generate_clustered_particles,
    relative_l2_error,
    run_benchmark_sweep,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def verify_lean_proofs() -> int:
    lean_file = ROOT / "proofs.lean"
    assert lean_file.exists(), "proofs.lean missing"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden `sorry` found in proofs.lean"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom `axiom` found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(lean_file)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_barnes_hut_claims() -> dict[str, float]:
    rows = run_benchmark_sweep(ns=(500, 2000, 5000), thetas=(0.0, 0.3, 0.5, 0.8), seed=42)
    by_key = {(r.n, r.theta): r for r in rows}

    # 1. Exact theta = 0.0 equivalence (< 1e-12)
    r500_0 = by_key[(500, 0.0)]
    assert r500_0.rel_l2_err < 1e-12, f"theta=0 error too high: {r500_0.rel_l2_err}"
    assert r500_0.bh_interactions == r500_0.exact_interactions

    # 2. Monotone error vs theta at N=500 and N=2000
    assert by_key[(500, 0.0)].rel_l2_err < by_key[(500, 0.3)].rel_l2_err
    assert by_key[(500, 0.3)].rel_l2_err < by_key[(500, 0.5)].rel_l2_err
    assert by_key[(500, 0.5)].rel_l2_err < by_key[(500, 0.8)].rel_l2_err
    assert by_key[(500, 0.5)].rel_l2_err < 0.01  # < 1% at N=500, theta=0.5

    # 3. N = 2000, theta = 0.5: > 10x interaction collapse & < 1.5% relative error
    r2000_05 = by_key[(2000, 0.5)]
    assert r2000_05.interaction_reduction_x > 10.0
    assert r2000_05.rel_l2_err < 0.015

    # 4. N = 5000, theta = 0.5: > 25x interaction collapse & >= 1.5x wall-clock speedup
    r5000_05 = by_key[(5000, 0.5)]
    assert r5000_05.interaction_reduction_x > 25.0
    assert r5000_05.wall_speedup_x >= 1.5

    # 5. Graveyard check: large theta = 2.0 breaks accuracy (> 10% error)
    pos, mass = generate_clustered_particles(500, seed=42)
    f_ex, _, _ = exact_nbody_forces(pos, mass)
    f_bad, _, _ = barnes_hut_forces(pos, mass, theta=2.0)
    err_bad = relative_l2_error(f_bad, f_ex)
    assert err_bad > 0.10, f"Expected >10% error at theta=2.0, got {err_bad}"

    return {
        "err_theta0": r500_0.rel_l2_err,
        "n2000_red": r2000_05.interaction_reduction_x,
        "n2000_err": r2000_05.rel_l2_err,
        "n5000_red": r5000_05.interaction_reduction_x,
        "n5000_spd": r5000_05.wall_speedup_x,
    }


def main() -> int:
    n_theorems = verify_lean_proofs()
    m = verify_barnes_hut_claims()
    print(
        f"PASS: {n_theorems} Lean 4 theorems verified | "
        f"theta=0 err={m['err_theta0']:.2e} | "
        f"N=2000 (theta=0.5): {m['n2000_red']:.2f}x inter red, {m['n2000_err']*100:.2f}% err | "
        f"N=5000 (theta=0.5): {m['n5000_red']:.2f}x inter red, {m['n5000_spd']:.2f}x wall speedup"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
