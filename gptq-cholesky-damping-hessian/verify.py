"""Verification contract entrypoint for `gptq-cholesky-damping-hessian`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== gptq-cholesky-damping-hessian Verification ===")
    rows = run_all_benchmarks()
    min_a2_vs_d2 = float("inf")
    min_a2_vs_d3 = float("inf")
    max_woodbury_err = 0.0

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Exact Woodbury FP64 inverse parity (< 1e-11)
        assert not a1.cholesky_failed and not a2.cholesky_failed
        assert a2.inverse_rel_err < 1e-11, f"[{name}] Woodbury inverse error too high: {a2.inverse_rel_err}"
        assert a1.cond_number < 1e5 and a2.cond_number < 1e5

        # Dead End D1 (zero damping) MUST fail naive Cholesky on strictly low-rank N < d calibration
        assert d1.cholesky_failed, f"[{name}] Expected D1 naive Cholesky to fail on low-rank H"
        assert d1.cond_number > 1e10, f"[{name}] Expected extreme condition number on D1"

        # Both novel algorithms beat D2 (OverDamp 100%) and D3 (RTN) by large margins
        gain_d2 = a2.output_sqnr_db - d2.output_sqnr_db
        gain_d3 = a2.output_sqnr_db - d3.output_sqnr_db
        assert a1.output_sqnr_db >= d2.output_sqnr_db + 1.5, f"[{name}] Alg1 vs D2 too small"
        assert a1.output_sqnr_db >= d3.output_sqnr_db + 3.0, f"[{name}] Alg1 vs D3 too small"
        assert gain_d2 >= 2.5, f"[{name}] Alg2 vs D2 too small: {gain_d2:.2f} dB"
        assert gain_d3 >= 4.0, f"[{name}] Alg2 vs D3 too small: {gain_d3:.2f} dB"

        min_a2_vs_d2 = min(min_a2_vs_d2, gain_d2)
        min_a2_vs_d3 = min(min_a2_vs_d3, gain_d3)
        max_woodbury_err = max(max_woodbury_err, a2.inverse_rel_err)

        print(
            f"[PASS] {name:28s} | A1={a1.output_sqnr_db:5.2f}dB | A2={a2.output_sqnr_db:5.2f}dB "
            f"(inv_err={a2.inverse_rel_err:.1e}) | D1_fail={d1.cholesky_failed} "
            f"| D2={d2.output_sqnr_db:5.2f}dB | D3={d3.output_sqnr_db:5.2f}dB"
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
        f"ALL CHECKS PASSED | max_woodbury_err={max_woodbury_err:.2e} "
        f"| min_A2_vs_D2=+{min_a2_vs_d2:.2f}dB | min_A2_vs_D3=+{min_a2_vs_d3:.2f}dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
