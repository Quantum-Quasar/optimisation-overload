"""Full verification suite for ConfGPU-BounceOpt (Wave 34).

Checks:
  1. Pure Lean 4 (`Init` only) compilation of proofs.lean (>=8 theorems, 0 sorry, 0 axioms, 0 Mathlib)
  2. Interior HBM compute invariance & analytical vs empirical B* crossover (<5% at B*=4, <2% at B=8)
  3. Throughput parity at B=64 (<0.5% overhead vs Naive Sync CC >35% & Frequent Re-Attestation >70%)
  4. Pytest suite execution
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_batch_amortization_sweep, theoretical_hiding_crossover_b_star

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean() -> int:
    lean_path = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_path.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code, "Mathlib import forbidden"
    assert re.search(r"\bsorry\b", code) is None, "sorry forbidden"
    assert re.search(r"\baxiom\b", code) is None, "custom axiom forbidden"
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, got {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = verify_lean()
    print(f"[PASS] Lean 4 pure Init verification ({n_theorems} theorems, 0 sorry, 0 axioms)")

    res = run_batch_amortization_sweep()
    b_theo = theoretical_hiding_crossover_b_star()
    assert b_theo == res["b_star_5pct"] == 4
    assert res["b_star_2pct"] == 8
    assert res["naive_b_star_5pct"] is None

    row1 = res["table"][1]
    row4 = res["table"][4]
    row64 = res["table"][64]
    row128 = res["table"][128]
    assert row4["confgpu_bounceopt"].overhead_pct < 5.0
    assert row64["confgpu_bounceopt"].overhead_pct < 0.5
    assert row64["naive_sync_cc"].overhead_pct > 35.0
    assert row64["frequent_reattest_cc"].overhead_pct > 70.0
    assert row128["confgpu_bounceopt"].overhead_pct < 0.35

    print(
        f"[PASS] Batch Amortization Crossover: B*_theo={b_theo}, empirical B*(<5%)={res['b_star_5pct']} "
        f"(+{row4['confgpu_bounceopt'].overhead_pct:.2f}%), B(<2%)={res['b_star_2pct']}, "
        f"B=1 (+{row1['confgpu_bounceopt'].overhead_pct:.2f}%) -> B=64 (+{row64['confgpu_bounceopt'].overhead_pct:.2f}%) "
        f"-> B=128 (+{row128['confgpu_bounceopt'].overhead_pct:.2f}%)"
    )
    print(
        f"[PASS] Baselines at B=64: Naive Sync CC (+{row64['naive_sync_cc'].overhead_pct:.2f}%), "
        f"Single-Buffer Async (+{row64['single_buffer_async_cc'].overhead_pct:.2f}%), "
        f"Frequent Re-Attestation (+{row64['frequent_reattest_cc'].overhead_pct:.1f}%)"
    )

    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_confgpu.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pytest_proc.returncode == 0, f"pytest failed:\n{pytest_proc.stdout}\n{pytest_proc.stderr}"
    print(f"[PASS] Pytest: {pytest_proc.stdout.strip()}")

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
