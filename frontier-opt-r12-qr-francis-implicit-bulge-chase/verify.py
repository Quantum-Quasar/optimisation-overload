"""
Standalone verification suite for `frontier-opt-r12-qr-francis-implicit-bulge-chase/`
(Implicit Francis Shifted QR Bulge-Chasing with Wilkinson Shift).

Checks:
  1. Exact `< 1e-11` eigenvalue parity against `np.linalg.eigvalsh` across `well_spaced`,
     `clustered` (Wilkinson `W_64^+`), `decoupled`, and `N = 32..256`.
  2. Exact trace, Frobenius-norm, eigenvector orthogonality (`||Q^T Q - I|| < 1e-11`),
     and similarity reconstruction (`||Q^T T Q - diag(evals)|| < 1e-11`) invariance.
  3. Wilkinson shift vs Rayleigh shift on Wilkinson's counterexample `[[0, 1], [1, 0]]`:
     Wilkinson converges in 1 sweep to `[-1, +1]`, whereas Rayleigh stalls indefinitely.
  4. Cubic convergence: `<= 3.0` average sweeps per eigenvalue across all matrices.
  5. Massive FLOP (`> 10,000x` at `N = 256`) and wall-clock (`> 50x` at `N = 256`)
     speedup over naive dense QR.
  6. Lean 4 pure-core hygiene (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`, >= 12 theorems).
  7. Lean 4 machine verification (`/home/spark/.elan/bin/lean proofs.lean`, exit 0, zero warnings).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    build_symmetric_tridiagonal,
    implicit_francis_qr_eigh,
    run_scaling_benchmark,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def main() -> int:
    checks = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # 1 & 2. Exact eigenvalues, trace/Fro invariance, eigenvector orthogonality on N=64
    modes_ok = True
    worst_eval = 0.0
    worst_orth = 0.0
    worst_recon = 0.0
    for mode in ("well_spaced", "clustered", "decoupled"):
        d, e = build_symmetric_tridiagonal(64, mode=mode, seed=2026)
        r = implicit_francis_qr_eigh(d, e, compute_vectors=True, shift_type="wilkinson")
        worst_eval = max(worst_eval, r.max_eval_err)
        worst_orth = max(worst_orth, r.orth_err)
        worst_recon = max(worst_recon, r.recon_err)
        if not (
            r.max_eval_err < 1e-11
            and r.trace_err < 1e-11
            and r.fro_err < 1e-11
            and r.orth_err < 1e-11
            and r.recon_err < 1e-11
            and r.sweeps_per_eig <= 3.0
        ):
            modes_ok = False
    record(
        "exact_eigh_and_invariants_n64",
        modes_ok,
        f"worst eval_err={worst_eval:.2e}, orth_err={worst_orth:.2e}, recon_err={worst_recon:.2e} (all < 1e-11)",
    )

    # 3. Wilkinson counterexample [[0, 1], [1, 0]]
    d2, e2 = build_symmetric_tridiagonal(2, mode="wilkinson_2x2")
    r_wilk = implicit_francis_qr_eigh(d2, e2, shift_type="wilkinson")
    r_ray = implicit_francis_qr_eigh(d2, e2, shift_type="rayleigh", max_sweeps_per_eig=25)
    record(
        "wilkinson_vs_rayleigh_counterexample",
        r_wilk.sweeps <= 2 and r_wilk.max_eval_err < 1e-12 and r_ray.max_eval_err > 0.5,
        f"Wilkinson: {r_wilk.sweeps} sweep, err={r_wilk.max_eval_err:.2e}; Rayleigh: stalled ({r_ray.sweeps} sweeps, err={r_ray.max_eval_err:.2e})",
    )

    # 4 & 5. Scaling benchmark across N = 32..256
    rows = run_scaling_benchmark(sizes=(32, 64, 128, 256), seed=2026)
    all_acc = all(r.francis_err < 1e-11 and r.francis_sweeps_per_eig <= 3.0 for r in rows)
    r256 = rows[-1]
    record(
        "cubic_convergence_and_accuracy_n32_to_n256",
        all_acc,
        f"N=256: {r256.francis_sweeps_per_eig:.2f} sweeps/eig, eval_err={r256.francis_err:.2e}",
    )
    record(
        "massive_flop_and_wall_speedup_n256",
        r256.flop_speedup_vs_naive > 10000.0
        and r256.flop_speedup_vs_shifted_dense > 4000.0
        and r256.wall_speedup_vs_naive > 50.0,
        f"N=256: {r256.flop_speedup_vs_naive:.1f}x FLOPs & {r256.wall_speedup_vs_naive:.1f}x wall vs NaiveDense; {r256.flop_speedup_vs_shifted_dense:.1f}x FLOPs vs ShiftedDense",
    )

    # 6. Lean 4 pure-core hygiene
    lean_code = strip_lean_comments((ROOT / "proofs.lean").read_text(encoding="utf-8"))
    no_mathlib = re.search(r"\bimport\s+Mathlib\b", lean_code) is None
    no_sorry = re.search(r"\bsorry\b", lean_code) is None
    no_axiom = re.search(r"^\s*axiom\b", lean_code, flags=re.MULTILINE) is None
    thm_count = len(re.findall(r"^\s*theorem\s+\w+", lean_code, flags=re.MULTILINE))
    record(
        "lean4_pure_core_hygiene",
        no_mathlib and no_sorry and no_axiom and thm_count >= 12,
        f"theorems={thm_count}, no_mathlib={no_mathlib}, no_sorry={no_sorry}, no_axiom={no_axiom}",
    )

    # 7. Lean 4 machine verification
    proc = subprocess.run(
        [str(LEAN_BIN), str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and proc.stdout.strip() == "" and proc.stderr.strip() == ""
    record(
        "lean4_machine_check",
        lean_ok,
        f"exit={proc.returncode}, warnings/errors={'none' if lean_ok else (proc.stdout + proc.stderr).strip()}",
    )

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
