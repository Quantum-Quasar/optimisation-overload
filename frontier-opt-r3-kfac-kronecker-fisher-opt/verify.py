"""
Full deterministic verification suite for frontier-opt-r3-kfac-kronecker-fisher-opt.
Checks:
  1. Lean 4 pure-Init proofs compile cleanly (0 sorry, 0 Mathlib, 0 custom axioms, >=10 theorems).
  2. Exact < 1e-12 equivalence for K-FAC (A ⊗ B)^{-1} vec(G) == vec(B^{-1} G A^{-1}).
  3. Exact < 1e-12 equivalence for Shampoo Coupled Newton-Schulz vs materialized eigh(A ⊗ B)^{-1/2}.
  4. FLOP collapse (>1,000,000x at d=256) and memory collapse (32,768x at d=256).
  5. Quantitative graveyard failure boundaries (unscaled NS spectral basin + iteration truncation).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import (
    print_report,
    probe_ns_iteration_truncation,
    probe_unscaled_ns_divergence,
    run_benchmark_suite,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def verify_lean() -> int:
    proof_path = ROOT / "proofs.lean"
    src = proof_path.read_text(encoding="utf-8")

    # Enforce pure Init discipline
    assert "import Mathlib" not in src, "Forbidden Mathlib import found!"
    # Strip comments before checking sorry / axiom
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.S)
    stripped = re.sub(r"--.*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped), "Forbidden `sorry` found in proofs.lean!"
    assert not re.search(r"\baxiom\b", stripped), "Forbidden custom `axiom` found in proofs.lean!"

    public_theorems = re.findall(r"^theorem\s+\w+", stripped, flags=re.M)
    assert len(public_theorems) >= 10, f"Expected >=10 public theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, str(proof_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("Lean verification FAILED:\n", proc.stdout, proc.stderr, file=sys.stderr)
        sys.exit(1)
    return len(public_theorems)


def main() -> None:
    t0 = time.perf_counter()
    n_theorems = verify_lean()

    results = run_benchmark_suite()
    print_report(results)

    by_d = {r.d: r for r in results}
    max_kfac_err = max(r.kfac_max_err for r in results if r.kfac_max_err is not None)
    max_shamp_err = max(r.shampoo_max_err for r in results if r.shampoo_max_err is not None)

    assert max_kfac_err < 1e-12, f"K-FAC error {max_kfac_err:.2e} >= 1e-12"
    assert max_shamp_err < 1e-12, f"Shampoo NS error {max_shamp_err:.2e} >= 1e-12"
    assert by_d[256].kfac_flop_ratio > 1_000_000.0
    assert by_d[256].shampoo_flop_ratio > 900_000.0
    assert by_d[256].mem_ratio == 32768.0
    assert by_d[32].wall_speedup is not None and by_d[32].wall_speedup > 20.0

    basin = probe_unscaled_ns_divergence()
    assert basin[3.0] == "collapsed_zero"
    assert basin[4.0] == "sign_flip_ascent"
    assert basin[5.5] == "diverged_nan"

    trunc = probe_ns_iteration_truncation(32)
    assert trunc[4] > 1.0 and trunc[12] < 1e-12

    elapsed = time.perf_counter() - t0
    print(
        f"\n[PASS] frontier-opt-r3-kfac-kronecker-fisher-opt verified in {elapsed:.2f}s | "
        f"max KFAC err={max_kfac_err:.2e}, max Shampoo NS err={max_shamp_err:.2e} | "
        f"d=256: KFAC={by_d[256].kfac_flop_ratio:,.1f}x FLOPs, Shampoo={by_d[256].shampoo_flop_ratio:,.1f}x FLOPs, "
        f"Mem={by_d[256].mem_ratio:,.0f}x | Lean 4 Init PASS ({n_theorems} public theorems, 0 sorry)"
    )


if __name__ == "__main__":
    main()
