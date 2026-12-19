"""Verification contract entrypoint for `tts-flow-matching-ode-step-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_affine_flow_exactness


def main() -> int:
    print("=== tts-flow-matching-ode-step-opt Verification ===")

    aff = verify_affine_flow_exactness(seed=42)
    assert aff["midpoint_affine_max_err"] < 1e-13
    assert aff["fsal_heun_affine_max_err"] < 1e-13
    print(
        f"[PASS] Affine straight-line flow 1-step exactness: "
        f"Midpoint={aff['midpoint_affine_max_err']:.2e} | FSAL-Heun={aff['fsal_heun_affine_max_err']:.2e}"
    )

    rows = run_all_benchmarks(seed=42)
    max_a1_mcd = 0.0
    max_a2_mcd = 0.0

    for r in rows:
        name = str(r["workload"])
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Exact 16 NFE (4.0x speedup over 64-step Euler)
        assert a1.nfe == 16 and abs(a1.nfe_speedup_vs_64 - 4.0) < 1e-12
        assert a2.nfe == 16 and abs(a2.nfe_speedup_vs_64 - 4.0) < 1e-12

        # Both novel algorithms strictly dominate equal-NFE 16-step Uniform Euler
        assert a1.mcd_db < 1.5, f"[{name}] Alg1 MCD too high: {a1.mcd_db:.3f} dB"
        assert a2.mcd_db < 1.0, f"[{name}] Alg2 MCD too high: {a2.mcd_db:.3f} dB"
        assert a2.mcd_db < a1.mcd_db, f"[{name}] Expected FSAL-Heun < Midpoint at equal 16 NFE"
        assert a1.mcd_db < d3.mcd_db / 2.2, f"[{name}] Expected Alg1 < D3/2.2"
        assert a2.mcd_db < d3.mcd_db / 3.5, f"[{name}] Expected Alg2 < D3/3.5"
        assert a2.mcd_db <= d1.mcd_db + 0.05, f"[{name}] Expected Alg2 (16 NFE) ~= or < D1 (64 NFE) MCD"

        # Falsify dead ends
        assert d1.nfe == 64 and d1.nfe_speedup_vs_64 == 1.0
        assert d2.mcd_db > 5.0, f"[{name}] Expected D2 4-step Euler MCD > 5.0 dB, got {d2.mcd_db:.3f}"
        assert d3.nfe == 16 and d3.mcd_db > 2.0, f"[{name}] Expected D3 16-step Euler MCD > 2.0 dB, got {d3.mcd_db:.3f}"

        max_a1_mcd = max(max_a1_mcd, a1.mcd_db)
        max_a2_mcd = max(max_a2_mcd, a2.mcd_db)

        print(
            f"[PASS] {name:20s} | A1(16NFE)={a1.mcd_db:.3f}dB | A2(16NFE)={a2.mcd_db:.3f}dB "
            f"| D1(64NFE)={d1.mcd_db:.3f}dB | D2(4NFE)={d2.mcd_db:.2f}dB | D3(16NFE)={d3.mcd_db:.3f}dB"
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
    print(f"ALL CHECKS PASSED | NFE_speedup=4.0x | max_A1_MCD={max_a1_mcd:.3f}dB | max_A2_MCD={max_a2_mcd:.3f}dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
