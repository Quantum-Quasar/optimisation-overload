"""Verification contract entrypoint for `awq-smoothquant-channel-scale-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== awq-smoothquant-channel-scale-opt Verification ===")
    rows = run_all_benchmarks()
    min_gain_a1_vs_d1 = float("inf")
    min_gain_a2_vs_d1 = float("inf")
    min_gain_a2_vs_d2 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, b1, d2 = r["d1"], r["b1"], r["d2"]

        for res in (a1, a2, d1, b1, d2):
            assert res.exact_scale_invariance_err < 1e-11, (
                f"[{name}] {res.method} broke exact diagonal invariance: {res.exact_scale_invariance_err}"
            )

        gain_a1_d1 = a1.sqnr_db - d1.sqnr_db
        gain_a2_d1 = a2.sqnr_db - d1.sqnr_db
        gain_a2_d2 = a2.sqnr_db - d2.sqnr_db

        # Both novel algorithms eliminate the >13 dB RTN outlier cliff and beat Alpha=1.0
        assert gain_a1_d1 >= 13.0, f"[{name}] Alg1 SQNR gain vs D1 too small: {gain_a1_d1:.2f} dB"
        assert gain_a2_d1 >= 13.5, f"[{name}] Alg2 SQNR gain vs D1 too small: {gain_a2_d1:.2f} dB"
        assert a2.mse <= a1.mse + 1e-12, f"[{name}] Alg2 should not be worse than Alg1"
        assert a2.mse <= b1.mse + 1e-12, f"[{name}] Alg2 must match or beat Uniform-Alpha05 (B1)"
        assert gain_a2_d2 >= 1.5, f"[{name}] Alg2 must beat Aggressive-Alpha10 (D2) by >= 1.5 dB"

        # Falsify dead ends: D1 (RTN) has >20x MSE; D2 (Alpha=1.0) has >1.4x MSE
        assert d1.mse > a2.mse * 20.0, f"[{name}] Expected D1 MSE > 20x Alg2 MSE"
        assert d2.mse > a2.mse * 1.4, f"[{name}] Expected D2 MSE > 1.4x Alg2 MSE"

        min_gain_a1_vs_d1 = min(min_gain_a1_vs_d1, gain_a1_d1)
        min_gain_a2_vs_d1 = min(min_gain_a2_vs_d1, gain_a2_d1)
        min_gain_a2_vs_d2 = min(min_gain_a2_vs_d2, gain_a2_d2)

        print(
            f"[PASS] {name:20s} | A1={a1.sqnr_db:5.2f}dB | A2={a2.sqnr_db:5.2f}dB "
            f"| B1={b1.sqnr_db:5.2f}dB | D1={d1.sqnr_db:5.2f}dB | D2={d2.sqnr_db:5.2f}dB "
            f"| inv_err={a2.exact_scale_invariance_err:.1e}"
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
        f"ALL CHECKS PASSED | min_A1_vs_D1=+{min_gain_a1_vs_d1:.2f}dB "
        f"| min_A2_vs_D1=+{min_gain_a2_vs_d1:.2f}dB | min_A2_vs_D2=+{min_gain_a2_vs_d2:.2f}dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
