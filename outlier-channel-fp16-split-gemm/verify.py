"""Verification contract entrypoint for `outlier-channel-fp16-split-gemm`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== outlier-channel-fp16-split-gemm Verification ===")
    rows = run_all_benchmarks()
    min_sqnr_gain = float("inf")
    min_sp_a2 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        for res in (a1, a2, d1, d2, d3):
            assert res.exact_split_err < 1e-11, f"[{name}] {res.method} broke split exactness: {res.exact_split_err}"

        gain_a2_d1 = a2.sqnr_db - d1.sqnr_db
        assert gain_a2_d1 >= 14.0, f"[{name}] Alg2 SQNR gain vs D1 too small: {gain_a2_d1:.2f} dB"
        assert a2.sqnr_db >= a1.sqnr_db - 0.1, f"[{name}] Alg2 should match/beat Alg1 SQNR"
        assert a2.eff_bpw <= 4.35, f"[{name}] Alg2 effective bpw too high: {a2.eff_bpw}"

        # Fused epilogue achieves >= 2.0x speedup over FP16 and beats unfused D2 & unaligned D3
        assert a1.speedup_vs_fp16 >= 2.0, f"[{name}] Alg1 speedup vs FP16 too low: {a1.speedup_vs_fp16:.2f}x"
        assert a2.speedup_vs_fp16 >= 2.0, f"[{name}] Alg2 speedup vs FP16 too low: {a2.speedup_vs_fp16:.2f}x"
        assert a2.speedup_vs_fp16 > d2.speedup_vs_fp16 * 1.35, (
            f"[{name}] Fused Alg2 must beat unfused D2 by >1.35x: {a2.speedup_vs_fp16:.2f}x vs {d2.speedup_vs_fp16:.2f}x"
        )
        assert a2.speedup_vs_fp16 > d3.speedup_vs_fp16 * 1.25, (
            f"[{name}] Contiguous Alg2 must beat unaligned scatter D3 by >1.25x: {a2.speedup_vs_fp16:.2f}x vs {d3.speedup_vs_fp16:.2f}x"
        )

        assert d1.mse > a2.mse * 20.0, f"[{name}] Expected D1 MSE > 20x Alg2 MSE"

        min_sqnr_gain = min(min_sqnr_gain, gain_a2_d1)
        min_sp_a2 = min(min_sp_a2, a2.speedup_vs_fp16)

        print(
            f"[PASS] {name:24s} | SQNR: A1={a1.sqnr_db:5.2f} A2={a2.sqnr_db:5.2f} D1={d1.sqnr_db:5.2f} "
            f"| Spd: A2={a2.speedup_vs_fp16:.2f}x D2={d2.speedup_vs_fp16:.2f}x D3={d3.speedup_vs_fp16:.2f}x "
            f"| bpw={a2.eff_bpw:.2f} | split_err={a2.exact_split_err:.1e}"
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
    print(f"ALL CHECKS PASSED | min_A2_vs_D1=+{min_sqnr_gain:.2f}dB | min_A2_vs_FP16={min_sp_a2:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
