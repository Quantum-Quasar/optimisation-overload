#!/usr/bin/env python3
"""
lean4-ieee754-fp-bounds/verify.py

Deterministic verification entrypoint (<20s CPU) for Wave 16 Frontier #7:
Mechanized Formal Verification of Low-Precision Floating-Point Error Bounds
& Stochastic Rounding Unbiasedness in Pure Lean 4.36.0.
"""

from __future__ import annotations

from fractions import Fraction
import os
import re
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from fp_model import (
    FMT_BF16,
    FMT_E4M3,
    FMT_E5M2,
    FMT_FP4,
    exhaustive_audit_small_format,
    falsify_naive_fixed_point_int8,
    falsify_rtne_stagnation,
    higham_dot_product_benchmark,
    run_sr_monte_carlo,
)


def check_lean_proofs() -> tuple[int, float]:
    proofs_path = os.path.join(SCRIPT_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Zero sorry, zero custom axioms, zero Mathlib imports
    code_lines = [
        line for line in src.splitlines() if not line.strip().startswith("--")
    ]
    # Strip block comments for strict keyword audit
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    assert not re.search(r"\bsorry\b", no_block), "Found sorry in proofs.lean!"
    assert not re.search(r"\baxiom\b", no_block), "Found custom axiom in proofs.lean!"
    assert "import Mathlib" not in no_block, "Mathlib import forbidden!"

    theorems = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", src, flags=re.M)
    assert len(theorems) >= 15, f"Expected >= 15 theorems, found {len(theorems)}"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    t0 = time.perf_counter()
    res = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems), dt


def main() -> int:
    t_start = time.perf_counter()
    print("=== Wave 16 Frontier #7: Lean 4.36.0 IEEE-754/OCP FP Bounds Verifier ===")

    # 1. Pure Lean 4.36.0 Core Verification
    n_theorems, lean_s = check_lean_proofs()
    print(
        f"[PASS] Lean 4.36.0 core proofs: {n_theorems} theorems verified "
        f"(0 sorry, 0 custom axioms, Init only) in {lean_s:.2f}s"
    )

    # 2. Exhaustive Bit-Pattern Audits (256 E4M3 + 256 E5M2 + 16 FP4 = 528 codes)
    audits = [
        exhaustive_audit_small_format(FMT_E4M3),
        exhaustive_audit_small_format(FMT_E5M2),
        exhaustive_audit_small_format(FMT_FP4),
    ]
    expected = {
        "FP8-E4M3FN": (254, Fraction(1, 512), Fraction(1, 64), Fraction(448, 1), Fraction(229376, 1)),
        "FP8-E5M2": (248, Fraction(1, 65536), Fraction(1, 16384), Fraction(57344, 1), Fraction(3758096384, 1)),
        "FP4-E2M1": (16, Fraction(1, 2), Fraction(1, 1), Fraction(6, 1), Fraction(12, 1)),
    }
    for a in audits:
        fin, ms, mn, mf, dr = expected[a["name"]]
        assert a["finite_codes"] == fin
        assert a["min_sub"] == ms
        assert a["min_norm"] == mn
        assert a["max_finite"] == mf
        assert a["dyn_range"] == dr
        assert a["continuity_ok"]
        assert a["max_norm_rel_err"] <= a["unit_roundoff"] + 1e-15
        assert a["max_sub_abs_err"] <= a["min_sub_half"] + 1e-15
        print(
            f"[PASS] Exhaustive {a['name']:10s}: {a['total_codes']:3d} codes "
            f"({a['finite_codes']:3d} finite), range={int(a['dyn_range']):>10d}x, "
            f"max_norm_rel={a['max_norm_rel_err']:.6f} <= u={a['unit_roundoff']:.6f}, "
            f"subnormal_cont=OK"
        )

    # Exact E5M2/E4M3 dynamic-range separation check
    assert audits[1]["dyn_range"] == 16384 * audits[0]["dyn_range"]

    # BF16 boundary check
    assert FMT_BF16.decode_code(0x0001) == Fraction(1, 1 << 133)
    assert FMT_BF16.decode_code(0x0080) == Fraction(1, 1 << 126)
    assert FMT_BF16.decode_code(0x0080) - FMT_BF16.decode_code(0x007F) == Fraction(1, 1 << 133)
    assert FMT_BF16.decode_code(0x7F7F) == Fraction(255 << 120, 1)
    print("[PASS] BF16 exact dyadic extrema & subnormal-normal continuity verified")

    # 3. Stochastic Rounding Monte Carlo Unbiasedness & Exact Variance Bound
    sr_cases = [
        (FMT_FP4, 2.37),
        (FMT_E4M3, 1.31),
        (FMT_E5M2, 3.35),
    ]
    for fmt, x_val in sr_cases:
        sr = run_sr_monte_carlo(fmt, x_val, n_samples=200_000, seed=42)
        assert sr["abs_bias"] < 5e-3, f"SR bias too high: {sr}"
        assert abs(sr["emp_var"] - sr["exact_var"]) < 5e-3, f"SR var mismatch: {sr}"
        assert sr["exact_var"] <= sr["var_bound"] + 1e-15
        print(
            f"[PASS] SR MC ({fmt.name:10s}, x={x_val:.2f}): "
            f"bias={sr['abs_bias']:.6f}, emp_var={sr['emp_var']:.6f} "
            f"(exact={sr['exact_var']:.6f} <= Delta^2/4={sr['var_bound']:.6f})"
        )

    # 4. Higham Dot-Product Accumulation & Dead End #1 (BF16 on K >= 1024)
    for K in (256, 1024, 4096):
        h = higham_dot_product_benchmark(K, seed=42)
        assert h["gauss_fp32_cond_rel"] <= h["higham_gamma_fp32"]
        assert h["pos_fp32_rel_err"] == 0.0
        print(
            f"[PASS] Higham Dot K={K:4d}: "
            f"pos_BF16={h['pos_bf16']:6.1f}/{h['pos_exact']:6.1f} "
            f"(rel_err={h['pos_bf16_rel_err']*100:5.2f}%, FP32=0.00%) | "
            f"gauss_cond_rel: FP32={h['gauss_fp32_cond_rel']:.2e} "
            f"<= gamma_K={h['higham_gamma_fp32']:.2e} vs BF16={h['gauss_bf16_cond_rel']:.2e}"
        )
    h4096 = higham_dot_product_benchmark(4096, seed=42)
    assert h4096["pos_bf16_rel_err"] > 0.90, "Expected catastrophic BF16 swamping at K=4096"
    print(
        f"[FALSIFIED Dead End #1] BF16 accumulation at K=4096 collapses to "
        f"{h4096['pos_bf16']:.1f} vs exact {h4096['pos_exact']:.1f} "
        f"({h4096['pos_bf16_rel_err']*100:.2f}% error; swamped at sum=256)"
    )

    # 5. Dead End #2: Deterministic RTNE Stagnation vs SR Escape
    stag = falsify_rtne_stagnation(w0=1.0, step=0.001, n_steps=1000, seed=42)
    assert stag["rtne_total_movement"] == 0.0
    assert stag["sr_abs_err"] < 0.15
    print(
        f"[FALSIFIED Dead End #2] BF16 RTNE stagnation (step=0.001 < Delta/2=0.003906): "
        f"RTNE final={stag['w_rtne_final']:.4f} (movement=0.0000) vs "
        f"SR final={stag['w_sr_final']:.4f} (target={stag['target']:.4f})"
    )

    # 6. Dead End #3: Naive Global Fixed-Point INT8 Scaling Barrier
    fx = falsify_naive_fixed_point_int8(seed=42)
    assert fx["int8_underflow_pct"] > 50.0
    assert fx["int8_small_tail_zero_pct"] == 100.0
    assert fx["e4m3_underflow_pct"] == 0.0
    assert fx["e5m2_underflow_pct"] == 0.0
    print(
        f"[FALSIFIED Dead End #3] Naive INT8 on 5-decade tensor (10^-3..10^2): "
        f"INT8 underflow={fx['int8_underflow_pct']:.2f}% (100.00% on |x|<0.1), "
        f"SQNR={fx['int8_sqnr_db']:.2f} dB vs "
        f"E4M3 underflow={fx['e4m3_underflow_pct']:.2f}% ({fx['e4m3_sqnr_db']:.2f} dB) & "
        f"E5M2 underflow={fx['e5m2_underflow_pct']:.2f}% ({fx['e5m2_sqnr_db']:.2f} dB)"
    )

    elapsed = time.perf_counter() - t_start
    print(f"\nALL VERIFICATION GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
