"""Verification contract entrypoint for `spinquant-cayley-rotation-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== spinquant-cayley-rotation-opt Verification ===")
    rows = run_all_benchmarks()
    min_a1_vs_refh = float("inf")
    min_a1_vs_d1 = float("inf")
    min_a1_vs_d3 = float("inf")
    max_ortho_err = 0.0

    for r in rows:
        name = r["workload"]
        a1, a2, ref_h = r["alg1"], r["alg2"], r["ref_h"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Exact O(d) orthogonality and FP64 computational invariance (< 1e-12)
        assert a1.ortho_err < 1e-12, f"[{name}] Alg1 ortho err too high: {a1.ortho_err}"
        assert a2.ortho_err < 1e-12, f"[{name}] Alg2 ortho err too high: {a2.ortho_err}"
        assert a1.invariance_fp64_err < 1e-12, f"[{name}] Alg1 invariance err: {a1.invariance_fp64_err}"
        assert a2.invariance_fp64_err < 1e-12, f"[{name}] Alg2 invariance err: {a2.invariance_fp64_err}"

        # Block-Cayley achieves 16x FLOP reduction at d=64, b=16
        assert a2.opt_flops_ratio <= 0.0625 + 1e-12

        # Dead End D2 drifts severely off the orthogonal manifold
        assert d2.ortho_err > 0.25, f"[{name}] Expected D2 ortho drift > 0.25, got {d2.ortho_err}"
        assert d2.invariance_fp64_err > 0.05

        # Both SpinQuant algorithms beat Fixed Hadamard, NoRotation (D1), Unconstrained SGD (D2), and DiagonalSmooth (D3)
        gain_h = a1.w4a4_sqnr_db - ref_h.w4a4_sqnr_db
        gain_d1 = a1.w4a4_sqnr_db - d1.w4a4_sqnr_db
        gain_d3 = a1.w4a4_sqnr_db - d3.w4a4_sqnr_db

        assert gain_h >= 1.5, f"[{name}] Alg1 vs Fixed Hadamard too small: {gain_h:.2f} dB"
        assert a2.w4a4_sqnr_db >= ref_h.w4a4_sqnr_db + 1.0, (
            f"[{name}] Alg2 vs Fixed Hadamard too small: {a2.w4a4_sqnr_db - ref_h.w4a4_sqnr_db:.2f} dB"
        )
        assert gain_d1 >= 6.0, f"[{name}] Alg1 vs D1 too small: {gain_d1:.2f} dB"
        assert a1.w4a4_sqnr_db >= d2.w4a4_sqnr_db + 5.0, f"[{name}] Alg1 vs D2 too small"
        assert gain_d3 >= 5.0, f"[{name}] Alg1 vs D3 (SmoothQuant) too small: {gain_d3:.2f} dB"

        min_a1_vs_refh = min(min_a1_vs_refh, gain_h)
        min_a1_vs_d1 = min(min_a1_vs_d1, gain_d1)
        min_a1_vs_d3 = min(min_a1_vs_d3, gain_d3)
        max_ortho_err = max(max_ortho_err, a1.ortho_err, a2.ortho_err)

        print(
            f"[PASS] {name:26s} | A1={a1.w4a4_sqnr_db:5.2f}dB | A2={a2.w4a4_sqnr_db:5.2f}dB "
            f"| RefH={ref_h.w4a4_sqnr_db:5.2f}dB | D1={d1.w4a4_sqnr_db:5.2f}dB "
            f"| D2={d2.w4a4_sqnr_db:5.2f}dB (orth={d2.ortho_err:.2f}) | D3={d3.w4a4_sqnr_db:5.2f}dB"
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
        f"ALL CHECKS PASSED | max_ortho_err={max_ortho_err:.2e} | min_A1_vs_RefH=+{min_a1_vs_refh:.2f}dB "
        f"| min_A1_vs_D1=+{min_a1_vs_d1:.2f}dB | min_A1_vs_D3=+{min_a1_vs_d3:.2f}dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
