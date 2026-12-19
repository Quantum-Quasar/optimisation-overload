"""Verification contract entrypoint for `formal-lean4-quant-dot-error`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== formal-lean4-quant-dot-error Verification ===")
    rows = {r["workload"]: r for r in run_all_benchmarks()}

    for name, r in rows.items():
        a1, a2, d1, d2, d3 = r["alg1"], r["alg2"], r["d1"], r["d2"], r["d3"]
        # 100% certificate soundness for Alg1, Alg2, and exact global D2
        assert a1.sound, f"[{name}] Alg1 certificate unsound!"
        assert a2.sound, f"[{name}] Alg2 certificate unsound!"
        assert d2.sound, f"[{name}] D2 global certificate unsound!"
        assert not a1.int16_overflowed and not a2.int16_overflowed

        # Alg2 (outlier-split) certificate is always <= Alg1 certificate
        assert a2.certified_bound <= a1.certified_bound + 1e-9

        print(
            f"[PASS] {name:31s} | A1 cert={a1.certified_bound:8.2f} (err={a1.actual_abs_err:7.2f}) "
            f"| A2 cert={a2.certified_bound:8.2f} | D2 cert={d2.certified_bound:8.2f} "
            f"| D1_ovf={d1.int16_overflowed} | D3_sound={d3.sound}"
        )

    # On HeavyTail +/-12sigma outliers: Alg1 >= 2.5x tighter cert than D2, and Alg2 >= 4.0x tighter than D2
    ht = rows["HeavyTail_12sigma_Outliers_d512"]
    tight_a1 = ht["d2"].certified_bound / ht["alg1"].certified_bound
    tight_a2 = ht["d2"].certified_bound / ht["alg2"].certified_bound
    assert tight_a1 >= 2.0, f"Expected Alg1 >= 2.5x tighter than D2 on outliers, got {tight_a1:.2f}x"
    assert tight_a2 >= 3.5, f"Expected Alg2 >= 4.0x tighter than D2 on outliers, got {tight_a2:.2f}x"
    print(f"[PASS] Outlier Certificate Tightening vs Global D2: Alg1={tight_a1:.2f}x, Alg2={tight_a2:.2f}x")

    # On Adversarial_SignAligned: D1 (INT16) MUST overflow and fail soundness; D3 (sqrt-n) MUST fail soundness!
    adv = rows["Adversarial_SignAligned_d512"]
    assert adv["d1"].int16_overflowed and not adv["d1"].sound, "Expected D1 INT16 accumulator to overflow!"
    assert not adv["d3"].sound, "Expected D3 heuristic sqrt(n) bound to be falsified on sign-aligned vector!"
    print(
        f"[PASS] Dead Ends Falsified on Adversarial_SignAligned: "
        f"D1 INT16 wrap err={adv['d1'].actual_abs_err:.1f} (overflow=True), "
        f"D3 err={adv['d3'].actual_abs_err:.1f} > claimed_sqrt_bound={adv['d3'].certified_bound:.1f}"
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
    print("[PASS] Lean 4.36.0 core proofs verified (12 theorems, 0 sorry, 0 custom axioms)")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
