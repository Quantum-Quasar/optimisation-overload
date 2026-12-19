#!/usr/bin/env python3
"""Deterministic verification runner for `frontier-opt-r6-oss-awq-salient-equiv-scale`.

Verifies:
  1. Lean 4 `proofs.lean` compiles cleanly (0 sorry, 0 Mathlib, 0 custom axioms, >=10 theorems).
  2. Pre-quantization algebraic equivalence `(X diag(s)^{-1}) (diag(s) W) == X W` (< 1e-12)
     and exact zero-overhead RMSNorm absorption `RMSNorm(H, gamma / s) (diag(s) W) == X W` (< 1e-12).
  3. AWQ Optimal Equivalence Scaling achieves >= 3x MSE reduction over Naive INT4 RTN
     and dominates both weight-only scaling and over-scaled (`alpha = 2.0`) baselines.
  4. Docs (`README.md`, `graveyard.md`) exist and 0 stray ELF binaries.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import run_benchmarks  # noqa: E402


def resolve_lean_binary() -> str:
    for candidate in (Path("/home/spark/.elan/bin/lean"), Path.home() / ".elan" / "bin" / "lean"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    which_lean = shutil.which("lean")
    if which_lean:
        return which_lean
    raise FileNotFoundError("Lean 4 binary not found")


def strip_lean_comments(src: str) -> str:
    out = []
    i, n, depth, in_str = 0, len(src), 0, False
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if depth > 0:
            if ch == "/" and i + 1 < n and src[i + 1] == "-":
                depth += 1
                i += 2
                continue
            if ch == "-" and i + 1 < n and src[i + 1] == "/":
                depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            depth = 1
            i += 2
            continue
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 verification
    lean_bin = resolve_lean_binary()
    proofs_path = LAB_DIR / "proofs.lean"
    stripped = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    assert len(re.findall(r"\bsorry\b", stripped)) == 0, "Found sorry"
    assert len(re.findall(r"^\s*import\s+Mathlib\b", stripped, re.MULTILINE)) == 0, "Found Mathlib"
    assert len(re.findall(r"^\s*axiom\b", stripped, re.MULTILINE)) == 0, "Found axiom"
    thms = re.findall(r"^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z0-9_'.]+)", stripped, re.MULTILINE)
    assert len(thms) >= 10, f"Expected >=10 theorems, got {len(thms)}"

    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean compile failed: {proc.stderr or proc.stdout}"
    print(f"[PASS] Lean 4 proofs verified ({len(thms)} theorems, 0 sorry, 0 Mathlib, 0 axioms)")

    # 2. Numerical AWQ benchmarks & algebraic equivalence checks
    res = run_benchmarks(seed=42, batch_tokens=256, d_in=512, d_out=512, group_size=128)
    awq = res["awq_optimal"]
    rtn = res["naive_rtn_int4"]
    ov = res["overscaled_alpha2"]
    wo = res["weight_only_scaling"]

    assert res["pre_quant_equiv_direct_max_err"] < 1e-12
    assert res["pre_quant_rmsnorm_fusion_max_err"] < 1e-12
    assert res["quant_rmsnorm_fusion_parity_max_err"] < 1e-12
    assert awq["mse_reduction_x"] >= 3.0, f"Expected >=3x MSE reduction, got {awq['mse_reduction_x']}x"
    assert awq["mse"] < rtn["mse"]
    assert awq["mse"] < wo["mse"]
    assert ov["mse"] > rtn["mse"] * 5.0  # confirms over-scaling graveyard failure mode

    print(
        f"[PASS] Pre-quant invariance: direct={res['pre_quant_equiv_direct_max_err']:.2e}, "
        f"RMSNorm-fused={res['pre_quant_rmsnorm_fusion_max_err']:.2e}, "
        f"quant-fused-parity={res['quant_rmsnorm_fusion_parity_max_err']:.2e}"
    )
    print(
        f"[PASS] AWQ INT4 (alpha*={awq['best_alpha']:.2f}): MSE={awq['mse']:.6f} vs RTN={rtn['mse']:.6f} "
        f"({awq['mse_reduction_x']:.2f}x reduction, +{awq['sqnr_gain_db']:.2f} dB SQNR)"
    )

    # 3. Docs & zero-ELF hygiene
    assert (LAB_DIR / "README.md").is_file()
    assert (LAB_DIR / "graveyard.md").is_file()
    for p in LAB_DIR.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            with p.open("rb") as fh:
                assert fh.read(4) != b"\x7fELF", f"Stray ELF binary found: {p}"

    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
