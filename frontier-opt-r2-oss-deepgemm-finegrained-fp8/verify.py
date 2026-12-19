"""
Standalone verification script for frontier-opt-r2-oss-deepgemm-finegrained-fp8.
Verifies:
  1. Pure Lean 4 proofs (`proofs.lean`) via `/home/spark/.elan/bin/lean`
     (zero Mathlib, zero sorry, zero custom axioms, >=8 theorems).
  2. Deterministic simulator (`sim.py`):
     - Exact 128x scale-multiply op reduction vs PerElement-Dequant-FP8.
     - DeepGEMM rel-L2 error >=3.0x lower and SNR >=10 dB higher than Naive-PerTensor-FP8.
     - DeepGEMM matches PerElement-Dequant-FP8 accuracy within 0.05 dB while achieving
       >30x higher H100 TFLOP/s (>75% TC utilization vs <5% for PerElement-Dequant).
     - Exact two-level FP32 promotion eliminates 14-bit Hopper WGMMA truncation drift (G3).
Exits 0 on PASS.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import numpy as np

import sim

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
LEAN_BIN = "/home/spark/.elan/bin/lean"


def check_lean_proofs() -> int:
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert "import Mathlib" not in code_only, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, proofs_path],
        cwd=LAB_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def check_simulation() -> dict:
    res = sim.run_full_benchmark()
    m = res["methods"]
    dg = m["DeepGEMM-1x128-TwoLevel"]
    nt = m["Naive-PerTensor-FP8"]
    dq = m["PerElement-Dequant-FP8"]

    # 1. Exact 128x scale-op reduction
    assert res["exact_scale_op_reduction"] == 128
    assert dq.scale_ops == 128 * dg.scale_ops

    # 2. Accuracy dominance over Naive Per-Tensor FP8 on outlier activations
    l2_gain = nt.rel_l2_err / dg.rel_l2_err
    snr_gain = dg.snr_db - nt.snr_db
    assert l2_gain >= 3.0, f"Expected >=3x L2 improvement, got {l2_gain:.2f}x"
    assert snr_gain >= 10.0, f"Expected >=10 dB SNR gain, got {snr_gain:.2f} dB"

    # 3. Accuracy parity with Per-Element Dequant FP8
    assert abs(dg.snr_db - dq.snr_db) < 0.05

    # 4. Tensor Core utilization & throughput dominance over Per-Element Dequant
    assert dg.tc_utilization_pct >= 75.0
    assert dq.tc_utilization_pct <= 5.0
    assert dg.h100_tflops > 30.0 * dq.h100_tflops

    # 5. Graveyard checks
    gy = res["graveyard"]
    assert gy["g1_outlier_sweep"][-1]["l2_improvement_x"] >= 3.0
    assert gy["g3_no_promotion_rel_l2"] > 0.005
    assert gy["g3_two_level_rel_l2"] < 1e-6

    return res


def main() -> int:
    t0 = time.perf_counter()
    n_thms = check_lean_proofs()
    res = check_simulation()
    elapsed = time.perf_counter() - t0

    m = res["methods"]
    dg = m["DeepGEMM-1x128-TwoLevel"]
    nt = m["Naive-PerTensor-FP8"]
    dq = m["PerElement-Dequant-FP8"]

    print(f"[PASS] Lean 4 verification: {n_thms} pure Init theorems (0 sorry, 0 axioms, 0 Mathlib)")
    print(
        f"[PASS] DeepGEMM 1x128x128x128 Two-Level: rel_l2={dg.rel_l2_err:.5f} ({nt.rel_l2_err/dg.rel_l2_err:.2f}x better than Per-Tensor {nt.rel_l2_err:.5f}), "
        f"SNR={dg.snr_db:.2f} dB (+{dg.snr_db - nt.snr_db:.2f} dB vs Per-Tensor)"
    )
    print(
        f"[PASS] Exact {res['exact_scale_op_reduction']}x scale-op reduction ({dq.scale_ops:,} -> {dg.scale_ops:,}) | "
        f"H100: {dg.h100_tflops:.1f} TFLOP/s ({dg.tc_utilization_pct:.2f}% TC util) vs {dq.h100_tflops:.1f} TFLOP/s ({dq.tc_utilization_pct:.2f}%) Dequant"
    )
    print(
        f"[PASS] G3 Two-Level FP32 Promotion eliminates 14-bit Hopper drift "
        f"(rel_l2 {res['graveyard']['g3_no_promotion_rel_l2']} -> {res['graveyard']['g3_two_level_rel_l2']}) | Runtime: {elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
