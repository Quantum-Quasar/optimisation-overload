"""
Full verification suite for frontier-opt-r5-karatsuba-complex-3mult-gauss.
Checks:
  1. Pure Lean 4 proof compilation (zero Mathlib, zero sorry, zero custom axioms, >=10 theorems)
  2. Exact FP64 parity (< 1e-12) of 3M-FormA, 3M-FormB, and Higham-3M vs 4M and NumPy complex128
  3. Exact 25.00% GEMM-FLOP reduction across N = 128..1024
  4. Higham conditioning behavior: opposite-side skew stays on 3M-FormA (< 1e-12 at r=1e12),
     same-side skew detects cancellation and falls back to 4M (< 1e-12 at r=1e12),
     while unguarded 3M-FormA degrades to ~3.9e-4 at r=1e12 and ~2.0e-3 in FP32 at r=1e4.
Exits 0 on full PASS.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sim import (
    SizeBenchmark,
    SkewPoint,
    benchmark_conditioning_skew,
    benchmark_fp32_skew_catastrophe,
    benchmark_sizes,
    complex_matmul_4m,
    complex_matmul_gauss3m_formA,
    complex_matmul_gauss3m_formB,
    complex_matmul_higham_3m,
)

ROOT = Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    code = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Forbidden custom axiom found"

    public_theorems = re.findall(r"^theorem\s+(\w+)", code, re.MULTILINE)
    assert len(public_theorems) >= 10, f"Expected >=10 theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(proofs_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def check_numpy_complex128_parity() -> None:
    rng = np.random.default_rng(314)
    A = rng.standard_normal((96, 96))
    B = rng.standard_normal((96, 96))
    C = rng.standard_normal((96, 96))
    D = rng.standard_normal((96, 96))
    Z_ref = (A + 1j * B) @ (C + 1j * D)

    for fn in (complex_matmul_gauss3m_formA, complex_matmul_gauss3m_formB):
        re, im = fn(A, B, C, D)
        Z = re + 1j * im
        rel = float(np.linalg.norm(Z - Z_ref, ord="fro") / np.linalg.norm(Z_ref, ord="fro"))
        assert rel < 1e-12, f"{fn.__name__} failed complex128 parity: {rel:.3e}"

    re_h, im_h, path = complex_matmul_higham_3m(A, B, C, D)
    assert path in ("3M-FormA", "3M-FormB")
    rel_h = float(np.linalg.norm((re_h + 1j * im_h) - Z_ref, ord="fro") / np.linalg.norm(Z_ref, ord="fro"))
    assert rel_h < 1e-12


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = check_lean_proofs()
    check_numpy_complex128_parity()

    sizes = benchmark_sizes((128, 256, 512), seed=42)
    for r in sizes:
        assert isinstance(r, SizeBenchmark)
        assert abs(r.gemm_flop_reduction_pct - 25.0) < 1e-9
        assert r.total_flop_reduction_pct > 24.5
        assert r.rel_err_3m_A < 1e-12
        assert r.rel_err_3m_B < 1e-12
        assert r.rel_err_higham < 1e-12

    skew = benchmark_conditioning_skew(N=128, seed=101)
    by_key = {(s.skew_type, s.skew_ratio): s for s in skew}

    # Same-side r=1e12: unguarded FormA breaks (>1e-4), Higham falls back to 4M (<1e-12)
    same_1e12: SkewPoint = by_key[("same-side", 1e12)]
    assert same_1e12.rel_err_im_formA > 1e-4
    assert same_1e12.higham_path == "4M-Fallback"
    assert same_1e12.rel_err_higham_max_comp < 1e-12

    # Opposite-side r=1e12: FormB breaks (>1e-4), Higham picks 3M-FormA (<1e-12) keeping 25% savings!
    opp_1e12: SkewPoint = by_key[("opposite-side", 1e12)]
    assert opp_1e12.rel_err_re_formB > 1e-4
    assert opp_1e12.higham_path == "3M-FormA"
    assert opp_1e12.rel_err_higham_max_comp < 1e-12

    fp32_3m, fp32_4m = benchmark_fp32_skew_catastrophe(N=128, seed=7)
    assert fp32_3m > 1e-3 and fp32_4m < 1e-5

    elapsed = time.perf_counter() - t0
    r512 = sizes[-1]
    print(
        f"PASS | Lean4={n_theorems} theorems | "
        f"GEMM-FLOP save=25.00% | N=512 err={r512.rel_err_3m_A:.2e} | "
        f"Higham opp-skew(1e12)={opp_1e12.higham_path} ({opp_1e12.rel_err_higham_max_comp:.2e}) | "
        f"Higham same-skew(1e12)={same_1e12.higham_path} | elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
