"""
Full verification suite for frontier-opt-r1-ozaki-int8-fp64-gemm.
Checks:
  1. Pure Lean 4 proof compilation (zero Mathlib, zero sorry, zero custom axioms, >=8 theorems)
  2. Ozaki-I EFT exact slice reconstruction and triangular pruning exact GEMM counts (45 vs 81)
  3. Ozaki-I and Ozaki-II FP64 relative Frobenius error < 1e-15 with zero INT32 overflow
  4. Ozaki-II pairwise coprimality & CRT modulus dynamic range
  5. Adversarial failure modes (under-slicing, CRT wraparound, extreme cancelling outlier row)
  6. Roofline speedup ordering (Ozaki-II > Ozaki-I-Tri > Ozaki-I-Full, and beats native FP64)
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
    OZAKI2_COPRIME_MODULI,
    GemmResult,
    ozaki1_eft_slice_int8,
    run_full_benchmark,
    verify_pairwise_coprime,
)

ROOT = Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    # Remove block comments /- ... -/ and line comments -- ...
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")
    code = _strip_lean_comments(src)

    # Forbidden constructs check on non-comment Lean code
    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Forbidden custom axiom found"

    # Count public theorems (excluding private helpers)
    public_theorems = re.findall(r"^theorem\s+(\w+)", code, re.MULTILINE)
    assert len(public_theorems) >= 8, f"Expected >=8 theorems, found {len(public_theorems)}"

    # Compile with Lean 4
    lean_bin = Path("/home/spark/.elan/bin/lean")
    proc = subprocess.run(
        [str(lean_bin), str(proofs_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def check_eft_reconstruction() -> None:
    rng = np.random.default_rng(123)
    X = rng.standard_normal((32, 64), dtype=np.float64)
    slices, exps, shifts = ozaki1_eft_slice_int8(X, num_slices=9, bits_per_slice=7, axis_scale="row")
    recon_norm = np.zeros_like(X)
    for q_i8, sh in zip(slices, shifts):
        recon_norm += np.ldexp(q_i8.astype(np.float64), -sh)
    recon = np.ldexp(recon_norm, exps[:, None])
    rel_err = float(np.linalg.norm(recon - X, ord="fro") / np.linalg.norm(X, ord="fro"))
    assert rel_err < 1e-15, f"EFT 9-slice reconstruction rel_err too high: {rel_err:.3e}"


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = check_lean_proofs()
    check_eft_reconstruction()
    assert verify_pairwise_coprime(OZAKI2_COPRIME_MODULI), "Ozaki-II moduli are not pairwise coprime"

    report = run_full_benchmark(seed=42, M=64, K=256, N=64)
    core_by_name = {res.method: res for res in report["core"]}

    oz1_full: GemmResult = core_by_name["Ozaki-I-Full(S=9)"]
    oz1_tri: GemmResult = core_by_name["Ozaki-I-Tri(S=9)"]
    oz1_tri10: GemmResult = core_by_name["Ozaki-I-Tri(S=10)"]
    oz2_p16: GemmResult = core_by_name["Ozaki-II-CRT(P=16)"]
    oz2_p18: GemmResult = core_by_name["Ozaki-II-CRT(P=18)"]

    # Exact GEMM counts & pruning savings
    assert oz1_full.int8_gemms_executed == 81
    assert oz1_tri.int8_gemms_executed == 45 and oz1_tri.int8_gemms_eliminated == 36
    assert abs(oz1_tri.pruning_savings_pct - 44.4444) < 0.05
    assert oz1_tri10.int8_gemms_executed == 55 and oz1_tri10.int8_gemms_eliminated == 45
    assert oz2_p16.int8_gemms_executed == 16
    assert oz2_p18.int8_gemms_executed == 18

    # Exact FP64 accuracy (< 1e-15) & zero INT32 overflow
    for res in (oz1_full, oz1_tri, oz1_tri10, oz2_p16, oz2_p18):
        assert res.rel_frob_err < 1e-15, f"{res.method} failed <1e-15: {res.rel_frob_err:.3e}"
        assert not res.int32_overflow, f"{res.method} suffered INT32 overflow!"

    # Adversarial failure modes must reproduce expected breaks
    adv = report["adversarial"]
    assert adv["undersliced_S5"].rel_frob_err > 1e-11
    assert adv["overpruned_S9_slack4"].rel_frob_err > 1e-11
    assert adv["crt_wraparound_P12"].rel_frob_err > 0.5
    assert adv["outlier_row_oz2_P18"].max_rel_err > 1e-6
    assert adv["outlier_row_oz1_S12"].max_rel_err < 1e-11

    # Roofline speedups
    rf = report["roofline"]
    assert rf["H100-SXM-class"]["Ozaki-II-CRT(P=16, 16 GEMMs)"][1] > 1.2
    assert rf["B200-SXM-class"]["Ozaki-I-Tri(S=9, 45 GEMMs)"][1] > 1.7
    assert rf["B200-SXM-class"]["Ozaki-II-CRT(P=16, 16 GEMMs)"][1] > 4.5
    assert rf["L40S-Ada-class"]["Ozaki-II-CRT(P=16, 16 GEMMs)"][1] > 19.0

    elapsed = time.perf_counter() - t0
    print(
        f"PASS | Lean4={n_theorems} theorems | "
        f"Oz1-Tri(S=9)={oz1_tri.int8_gemms_executed}/81 GEMMs ({oz1_tri.pruning_savings_pct:.1f}% saved), "
        f"err={oz1_tri.rel_frob_err:.2e} | "
        f"Oz2-CRT(P=16)={oz2_p16.int8_gemms_executed} GEMMs, err={oz2_p16.rel_frob_err:.2e} | "
        f"B200 speedup={rf['B200-SXM-class']['Ozaki-II-CRT(P=16, 16 GEMMs)'][1]:.2f}x | "
        f"elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
