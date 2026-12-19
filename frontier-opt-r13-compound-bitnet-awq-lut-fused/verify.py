"""
Standalone verification script for Compounded BitNet 1.58-bit TL1 LUT
+ AWQ Salient-Channel Equivalence Scaling + RMSNorm Absorption Super-Kernel.

Verifies:
  1. proofs.lean purity (Init-only, zero sorry, zero custom axioms, >= 14 theorems)
  2. Pre-quantization RMSNorm + AWQ algebraic fusion invariance (< 1e-12)
  3. BitNet TL1 9-entry pairwise LUT exact equivalence to explicit ternary matmul (< 1e-12)
  4. AWQ scaling slashes ternary output MSE by > 3x on 50x outlier channels
  5. Zero inner-loop weight multiplications + >= 8x weight memory compression vs FP16
"""

from __future__ import annotations

import pathlib
import re
import sys

from sim import run_full_ablation


def check_lean_purity() -> int:
    lean_path = pathlib.Path(__file__).with_name("proofs.lean")
    raw = lean_path.read_text(encoding="utf-8")
    no_block = re.sub(r"/-.*?-/", "", raw, flags=re.DOTALL)
    code_lines = [line for line in no_block.splitlines() if not line.lstrip().startswith("--")]
    code_only = "\n".join(code_lines)

    assert "sorry" not in code_only, "proofs.lean must not contain sorry"
    assert "axiom " not in code_only, "proofs.lean must not declare custom axioms"
    assert "import Mathlib" not in code_only, "proofs.lean must be Init-only (no Mathlib)"

    theorems = re.findall(r"^\s*theorem\s+\w+", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 14, f"Expected >= 14 theorems, found {len(theorems)}"
    return len(theorems)


def main() -> int:
    n_theorems = check_lean_purity()
    print(f"[PASS] proofs.lean purity verified: {n_theorems} theorems, Init-only, zero sorry/axioms")

    m = run_full_ablation(batch=256, d_in=512, d_out=512, outlier_scale=50.0, seed=2026)

    assert m["rmsnorm_abs_err"] < 1e-12, f"RMSNorm absorption error {m['rmsnorm_abs_err']} >= 1e-12"
    assert m["prequant_max_err"] < 1e-12, f"Pre-quant fused error {m['prequant_max_err']} >= 1e-12"
    print(
        f"[PASS] Pre-quant algebraic fusion invariance: "
        f"RMSNorm err={m['rmsnorm_abs_err']:.3e}, RMSNorm+AWQ err={m['prequant_max_err']:.3e} (< 1e-12)"
    )

    assert m["tl1_vs_explicit_err"] < 1e-12, f"TL1 LUT error {m['tl1_vs_explicit_err']} >= 1e-12"
    print(f"[PASS] TL1 9-entry LUT exact equivalence: max err={m['tl1_vs_explicit_err']:.3e} (< 1e-12)")

    assert m["outlier_mse_reduction"] > 3.0, (
        f"Expected > 3x outlier MSE reduction, got {m['outlier_mse_reduction']:.2f}x"
    )
    assert m["mse_compounded"] < m["mse_unscaled"], "Compounded total MSE must beat unscaled ternary"
    print(
        f"[PASS] AWQ outlier MSE collapse: {m['outlier_mse_reduction']:.2f}x lower on outlier channels "
        f"(zero-rate {100*m['outlier_zero_rate_unscaled']:.1f}% -> {100*m['outlier_zero_rate_awq']:.1f}%), "
        f"{m['mse_reduction']:.2f}x lower total MSE"
    )

    assert m["tl1_inner_weight_mults"] == 0, "TL1 inner weight multiplications must be strictly 0"
    assert m["naive_weight_mults"] == 256 * 512 * 512
    assert m["compression_2bit_x"] >= 8.0, f"2-bit compression {m['compression_2bit_x']:.2f}x < 8x"
    assert m["compression_5trit_x"] >= 9.9, f"5-trit compression {m['compression_5trit_x']:.2f}x < 9.9x"
    print(
        f"[PASS] Zero-mult & compression compounding: "
        f"{m['naive_weight_mults']:,d} -> 0 mults, "
        f"{m['compression_2bit_x']:.2f}x (2-bit) / {m['compression_5trit_x']:.2f}x (5-trit) vs FP16"
    )

    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
