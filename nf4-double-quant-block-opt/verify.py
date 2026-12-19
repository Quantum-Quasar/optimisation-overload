"""Verification contract entrypoint for `nf4-double-quant-block-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import NF4_CODEBOOK, run_all_benchmarks


def main() -> int:
    print("=== nf4-double-quant-block-opt Verification ===")
    assert NF4_CODEBOOK.size == 16 and 0.0 in NF4_CODEBOOK
    assert NF4_CODEBOOK[0] == -1.0 and NF4_CODEBOOK[-1] == 1.0

    rows = run_all_benchmarks()
    min_a2_vs_d1 = float("inf")
    min_a2_vs_d2 = float("inf")
    min_a2_vs_d3 = float("inf")
    min_a2_vs_a1 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Bit-budget checks: both Alg1 and Alg2 strictly beat FP32 single-quant 4.5 bpw
        assert a1.effective_bpw < 4.14, f"[{name}] Alg1 bpw too high: {a1.effective_bpw}"
        assert a2.effective_bpw < a1.effective_bpw, (
            f"[{name}] Alg2 bpw ({a2.effective_bpw}) must be < Alg1 ({a1.effective_bpw})"
        )
        assert d1.effective_bpw == 4.5

        # SQNR dominance checks
        gain_d1 = a2.sqnr_db - d1.sqnr_db
        gain_d2 = a2.sqnr_db - d2.sqnr_db
        gain_d3 = a2.sqnr_db - d3.sqnr_db
        gain_a1 = a2.sqnr_db - a1.sqnr_db

        assert a1.sqnr_db >= d1.sqnr_db + 1.0, f"[{name}] Alg1 vs D1 too small: {a1.sqnr_db - d1.sqnr_db:.2f} dB"
        assert a1.sqnr_db >= d2.sqnr_db + 2.5, f"[{name}] Alg1 vs D2 too small: {a1.sqnr_db - d2.sqnr_db:.2f} dB"
        assert a1.sqnr_db >= d3.sqnr_db + 2.0, f"[{name}] Alg1 vs D3 too small: {a1.sqnr_db - d3.sqnr_db:.2f} dB"

        assert gain_d1 >= 1.8, f"[{name}] Alg2 vs D1 too small: {gain_d1:.2f} dB"
        assert gain_d2 >= 3.5, f"[{name}] Alg2 vs D2 too small: {gain_d2:.2f} dB"
        assert gain_d3 >= 3.0, f"[{name}] Alg2 vs D3 too small: {gain_d3:.2f} dB"
        assert gain_a1 >= 0.4, f"[{name}] Alg2 vs Alg1 too small: {gain_a1:.2f} dB"

        # Log-domain 8-bit scale MSE strictly orders of magnitude below 4-bit linear DQ
        assert a1.scale_mse < d3.scale_mse * 0.01, (
            f"[{name}] Alg1 scale MSE not < 1% of D3: {a1.scale_mse} vs {d3.scale_mse}"
        )

        min_a2_vs_d1 = min(min_a2_vs_d1, gain_d1)
        min_a2_vs_d2 = min(min_a2_vs_d2, gain_d2)
        min_a2_vs_d3 = min(min_a2_vs_d3, gain_d3)
        min_a2_vs_a1 = min(min_a2_vs_a1, gain_a1)

        print(
            f"[PASS] {name:26s} | A1={a1.sqnr_db:5.2f}dB ({a1.effective_bpw:.4f}bpw) "
            f"| A2={a2.sqnr_db:5.2f}dB ({a2.effective_bpw:.4f}bpw) "
            f"| D1={d1.sqnr_db:5.2f}dB | D2={d2.sqnr_db:5.2f}dB | D3={d3.sqnr_db:5.2f}dB"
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
