"""
Full deterministic verification suite for frontier-opt-r5-nystrom-landmark-kernel-attn.
Checks:
  1. Lean 4 pure-Init proofs compile cleanly (0 sorry, 0 Mathlib, 0 custom axioms, >=10 theorems).
  2. Exact rank-16 PSD Nyström recovery (< 1e-12 relative Frobenius error).
  3. Strict Schur-complement trace monotonicity across all pivoted steps.
  4. Pivoted-Cholesky adaptive landmarks beat uniform landmarks by >25x output error at m=64.
  5. FLOP (>100x) and memory (127x) collapse at N=8192, m=64, plus CPU wall-clock speedup at N=4096.
  6. Graveyard failure boundaries (unscaled NS pinv sigma_max >= 2.0 + K=4 truncation cliff).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import (
    print_report,
    probe_pinv_truncation,
    probe_unscaled_pinv_divergence,
    run_accuracy_vs_m,
    run_scaling_benchmark,
    verify_exact_low_rank_recovery,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def verify_lean() -> int:
    proof_path = ROOT / "proofs.lean"
    src = proof_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "Forbidden Mathlib import found!"
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.S)
    stripped = re.sub(r"--.*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped), "Forbidden `sorry` found in proofs.lean!"
    assert not re.search(r"\baxiom\b", stripped), "Forbidden custom `axiom` found in proofs.lean!"

    public_theorems = re.findall(r"^theorem\s+\w+", stripped, flags=re.M)
    assert len(public_theorems) >= 10, f"Expected >=10 public theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, str(proof_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("Lean verification FAILED:\n", proc.stdout, proc.stderr, file=sys.stderr)
        sys.exit(1)
    return len(public_theorems)


def main() -> None:
    t0 = time.perf_counter()
    n_theorems = verify_lean()

    lr_err = verify_exact_low_rank_recovery()
    acc_rows, traces = run_accuracy_vs_m()
    scale_rows = run_scaling_benchmark()
    print_report(lr_err, acc_rows, scale_rows)

    assert lr_err < 1e-12, f"Exact low-rank recovery failed: {lr_err:.2e}"
    for i in range(len(traces) - 1):
        assert traces[i + 1] < traces[i], f"Schur trace not strictly decreasing at step {i}"

    acc_by_m = {r.m: r for r in acc_rows}
    assert acc_by_m[64].out_err_gain > 25.0, f"Expected >25x error gain at m=64, got {acc_by_m[64].out_err_gain:.1f}x"
    assert acc_by_m[64].piv_out_err < 0.02

    sc_by_n = {r.N: r for r in scale_rows}
    assert sc_by_n[8192].asymp_ratio == 128.0
    assert sc_by_n[8192].flop_ratio > 100.0
    assert sc_by_n[8192].mem_ratio > 125.0
    assert sc_by_n[4096].wall_speedup is not None and sc_by_n[4096].wall_speedup > 15.0

    div = probe_unscaled_pinv_divergence()
    assert div[1.9] is False and div[2.05] is True and div[4.0] is True
    trunc = probe_pinv_truncation(32)
    assert trunc[4] > 0.5 and trunc[20] < 1e-12

    elapsed = time.perf_counter() - t0
    print(
        f"\n[PASS] frontier-opt-r5-nystrom-landmark-kernel-attn verified in {elapsed:.2f}s | "
        f"rank-16 exact err={lr_err:.2e} | m=64 Pivoted vs Uniform={acc_by_m[64].out_err_gain:.1f}x lower err | "
        f"N=8192: {sc_by_n[8192].flop_ratio:.1f}x FLOPs, {sc_by_n[8192].mem_ratio:.1f}x Mem | "
        f"Lean 4 Init PASS ({n_theorems} public theorems, 0 sorry)"
    )


if __name__ == "__main__":
    main()
