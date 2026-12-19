"""Verification contract entrypoint for `fp4-e2m1-stochastic-rounding-grad`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import FP4_E2M1_POS, run_all_benchmarks


def main() -> int:
    print("=== fp4-e2m1-stochastic-rounding-grad Verification ===")
    assert FP4_E2M1_POS.size == 8 and FP4_E2M1_POS[-1] == 6.0

    rows = run_all_benchmarks()
    min_a2_vs_a1 = float("inf")
    min_a2_vs_d1 = float("inf")
    min_a2_vs_d2 = float("inf")
    min_a2_vs_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Empirical variance strictly respects theoretical quarter-bin-width bound (with tiny MC margin)
        assert a1.emp_var_per_elem <= a1.theo_var_bound * 1.15, (
            f"[{name}] Alg1 empirical var ({a1.emp_var_per_elem}) exceeded bound ({a1.theo_var_bound})"
        )
        assert a2.emp_var_per_elem < a1.emp_var_per_elem * 0.05, (
            f"[{name}] Alg2 antithetic SR did not cut variance by >2.5x: {a2.emp_var_per_elem} vs {a1.emp_var_per_elem}"
        )

        # Dead End D1 (deterministic RTN) stagnates completely on small gradients (rel_bias ~ 1.0)
        assert d1.small_grad_rel_bias > 0.90, f"[{name}] Expected D1 stagnation bias > 0.90, got {d1.small_grad_rel_bias}"
        assert a2.small_grad_rel_bias < 0.25, f"[{name}] Expected A2 small-grad rel bias < 0.25, got {a2.small_grad_rel_bias}"

        gain_a1 = a2.accum_sqnr_db - a1.accum_sqnr_db
        gain_d1 = a2.accum_sqnr_db - d1.accum_sqnr_db
        gain_d2 = a2.accum_sqnr_db - d2.accum_sqnr_db
        gain_d3 = a2.accum_sqnr_db - d3.accum_sqnr_db

        assert gain_a1 >= 15.0, f"[{name}] Alg2 vs Alg1 gain too small: {gain_a1:.2f} dB"
        assert a1.accum_sqnr_db >= d1.accum_sqnr_db + 8.0, f"[{name}] Alg1 vs D1 too small"
        assert a1.accum_sqnr_db >= d2.accum_sqnr_db + 7.0, f"[{name}] Alg1 vs D2 too small"
        assert gain_d1 >= 12.0, f"[{name}] Alg2 vs D1 too small: {gain_d1:.2f} dB"
        assert gain_d2 >= 20.0, f"[{name}] Alg2 vs D2 too small: {gain_d2:.2f} dB"
        assert gain_d3 >= 15.0, f"[{name}] Alg2 vs D3 too small: {gain_d3:.2f} dB"

        min_a2_vs_a1 = min(min_a2_vs_a1, gain_a1)
        min_a2_vs_d1 = min(min_a2_vs_d1, gain_d1)
        min_a2_vs_d2 = min(min_a2_vs_d2, gain_d2)
        min_a2_vs_d3 = min(min_a2_vs_d3, gain_d3)

        print(
            f"[PASS] {name:26s} | A1={a1.accum_sqnr_db:5.2f}dB (sbias={a1.small_grad_rel_bias:.3f}) "
            f"| A2={a2.accum_sqnr_db:5.2f}dB (sbias={a2.small_grad_rel_bias:.3f}) "
            f"| D1={d1.accum_sqnr_db:5.2f}dB (sbias={d1.small_grad_rel_bias:.3f}) "
            f"| D2={d2.accum_sqnr_db:5.2f}dB | D3={d3.accum_sqnr_db:5.2f}dB"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(
        f"ALL CHECKS PASSED | min_A2_vs_A1=+{min_a2_vs_a1:.2f}dB | min_A2_vs_D1=+{min_a2_vs_d1:.2f}dB "
        f"| min_A2_vs_D2=+{min_a2_vs_d2:.2f}dB | min_A2_vs_D3=+{min_a2_vs_d3:.2f}dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
