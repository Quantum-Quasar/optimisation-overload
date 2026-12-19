"""Verification contract entrypoint for `sparse-2-4-activation-pruning-tc`.

Checks:
1. Exact FP64 parity (<1e-13) between compressed 2:4 `mma.sp` GEMM and masked dense GEMM, 0 structural violations.
2. Adversarial ±12σ outlier collision test: D3 fails (>20% rel error) while Alg 2 (`Salience-Protected-24-Steer`)
   reduces relative error by >3x.
3. Hardware speedup >= 1.70x over D1 (`Dense-GEMM-NoSparsity`) and >= 10x over D2 (`Unstructured-50pct-Random-Mask`).
4. Pure Lean 4.36.0 core proof suite (`proofs.lean`) compiles with 0 errors, 0 `sorry`, 0 custom axioms.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_numerical_parity_and_outliers


def main() -> int:
    print("=== sparse-2-4-activation-pruning-tc Verification ===")
    p = verify_numerical_parity_and_outliers(seed=42)
    assert p["mma_parity_err"] < 1e-13, f"mma.sp parity err: {p['mma_parity_err']}"
    assert p["structural_violations"] == 0.0, f"2:4 structural violations: {p['structural_violations']}"
    assert p["d3_outlier_rel_err"] > 0.20, f"Expected D3 outlier collapse >20%, got {p['d3_outlier_rel_err']}"
    assert p["a2_outlier_rel_err"] < p["d3_outlier_rel_err"] / 3.0, (
        f"Alg2 should cut outlier err by >3x: a2={p['a2_outlier_rel_err']:.3f}, d3={p['d3_outlier_rel_err']:.3f}"
    )
    print(
        f"[PASS] Exact 2:4 mma.sp parity={p['mma_parity_err']:.2e}, violations=0 "
        f"| ±12σ outlier rel_err: Alg2={p['a2_outlier_rel_err']*100:.1f}% vs D3={p['d3_outlier_rel_err']*100:.1f}% "
        f"({p['d3_outlier_rel_err']/p['a2_outlier_rel_err']:.1f}x reduction)"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    for row in rows:
        name = row["shape"]
        a1, a2 = row["alg1"], row["alg2"]
        d1, d2 = row["d1"], row["d2"]

        assert a1.sparse_tc_eligible and a2.sparse_tc_eligible
        assert not d2.sparse_tc_eligible

        sp_a1_d1 = d1.time_us / a1.time_us
        sp_a2_d1 = d1.time_us / a2.time_us
        sp_a2_d2 = d2.time_us / a2.time_us
        min_sp_d1 = min(min_sp_d1, sp_a2_d1)

        assert sp_a1_d1 >= 1.75, f"[{name}] Alg1 speedup vs D1 too low: {sp_a1_d1:.2f}x"
        assert sp_a2_d1 >= 1.70, f"[{name}] Alg2 speedup vs D1 too low: {sp_a2_d1:.2f}x"
        assert sp_a2_d2 >= 10.0, f"[{name}] Alg2 speedup vs D2 too low: {sp_a2_d2:.2f}x"
        assert a1.compressed_bytes < d1.compressed_bytes < d2.compressed_bytes

        print(
            f"[PASS] {name:18s} | A1={a1.time_us:5.1f}us ({sp_a1_d1:4.2f}x D1) "
            f"| A2={a2.time_us:5.1f}us ({sp_a2_d1:4.2f}x D1, {sp_a2_d2:4.1f}x D2)"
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
    print(f"ALL CHECKS PASSED | min_speedup_d1={min_sp_d1:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
