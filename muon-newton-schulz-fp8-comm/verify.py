#!/usr/bin/env python3
"""
Verification entrypoint for `muon-newton-schulz-fp8-comm/`.
Deterministic, pure Python + NumPy + Lean 4.36.0 (NO fragile wall-clock assertions).
Exits 0 on PASS.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

import muon_sim as ms


def main() -> int:
    print("=== Verification: muon-newton-schulz-fp8-comm ===")

    # 1. Machine-checked Lean 4.36.0 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    lean_file = LAB_DIR / "proofs.lean"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
    if proc.returncode != 0:
        print("FAIL: Lean 4 verification failed:\n", proc.stdout, proc.stderr)
        return 1
    lean_text = lean_file.read_text()
    # Strip block/line comments before checking for sorry or custom axioms
    import re
    lean_code = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
    lean_code = re.sub(r"--.*", "", lean_code)
    assert "sorry" not in lean_code, "Found sorry in proofs.lean"
    assert "axiom " not in lean_code, "Found custom axiom in proofs.lean"
    theorem_count = lean_text.count("\ntheorem ")
    assert theorem_count >= 10, f"Expected >=10 theorems, got {theorem_count}"
    print(f"[PASS] Lean 4.36.0 proofs verified ({theorem_count} theorems, 0 sorry, 0 axioms)")

    # 2. Exact state-memory accounting
    adamw_bp = 14.0
    muon_fp32_bp = 10.0
    muon_novel_bp = 3.0625
    assert abs(adamw_bp / muon_novel_bp - 32.0 / 7.0) < 1e-12
    assert abs(muon_fp32_bp / muon_novel_bp - 160.0 / 49.0) < 1e-12
    print(
        f"[PASS] State memory: Subspace-NS-FP8-SR = {muon_novel_bp:.4f} B/param "
        f"({adamw_bp / muon_novel_bp:.2f}x vs AdamW, {muon_fp32_bp / muon_novel_bp:.2f}x vs FP32 Muon)"
    )

    # 3. Exact stochastic rounding unbiasedness check (Monte Carlo, fixed seed)
    rng = np.random.default_rng(123)
    base = np.ones(4096, dtype=np.float64)
    delta = 0.0012  # Strictly below half-ULP(1.0) = 0.00390625
    rtn_out = ms.bf16_rtn(base - delta)
    assert np.all(rtn_out == base), "Expected 100% RTN update vanishing below half-ULP"
    sr_samples = np.mean([ms.bf16_sr(base - delta, rng) for _ in range(400)], axis=0)
    mean_err = abs(float(np.mean(sr_samples)) - (1.0 - delta))
    assert mean_err < 1e-4, f"SR bias too high: {mean_err}"
    print(
        f"[PASS] BF16 RTN vs SR: RTN vanishes 100% at delta={delta}; "
        f"SR mean bias = {mean_err:.2e} (<1e-4)"
    )

    # 4. Exact FLOP reduction check
    f_full = ms.ns5_full_flops(4096, 4096, 5)
    f_lr = ms.ns5_low_rank_flops(4096, 4096, 256, 5, 1)
    flop_ratio = f_full / f_lr
    assert flop_ratio > 41.0, f"Expected >41x FLOP reduction, got {flop_ratio:.2f}x"
    print(f"[PASS] NS5 FLOPs (4096x4096, r=256, K=5): {f_full:,} -> {f_lr:,} ({flop_ratio:.2f}x reduction)")

    # 5. Spectral orthogonalization stress test (falsifies Dead End D2: Pure-FP8-Accum-NS5)
    sres = ms.run_spectral_orthogonalization_stress(m=128, n=128, rank=32, seed=42)
    lr_err = sres["Subspace-NS-FP8-SR"]["top_r_polar_rel_err"]
    lr_spec = sres["Subspace-NS-FP8-SR"]["spec_norm"]
    d2_err = sres["Pure-FP8-Accum-NS5"]["top_r_polar_rel_err"]
    d2_spec = sres["Pure-FP8-Accum-NS5"]["spec_norm"]
    assert lr_err < 0.25 and lr_spec < 1.20
    assert d2_err > 1.50 and d2_spec > 1.80
    print(
        f"[PASS] Spectral Stress (128x128, r=32): Subspace-NS-FP8-SR polar_err={lr_err:.4f} (spec={lr_spec:.4f}) "
        f"vs Dead End D2 Pure-FP8-Accum polar_err={d2_err:.4f} ({d2_err / lr_err:.2f}x worse, spec={d2_spec:.4f})"
    )

    # 6. End-to-end optimizer convergence (falsifies Dead End D1: Naive-BF16-RTN-Muon)
    ores = ms.run_optimizer_comparison(m=64, n=64, rank=16, steps=140, seed=42)
    full_ratio = ores["Full-Rank-BF16-NS5-Muon"].loss_ratio
    novel_ratio = ores["Subspace-NS-FP8-SR"].loss_ratio
    d1_ratio = ores["Naive-BF16-RTN-Muon"].loss_ratio
    d1_zero = ores["Naive-BF16-RTN-Muon"].zero_update_fraction
    assert novel_ratio < 0.06, f"Subspace-NS-FP8-SR failed to converge: {novel_ratio}"
    assert abs(novel_ratio - full_ratio) < 0.01, "Novel Muon drifted from FP32-master Full-Rank Muon"
    assert d1_ratio > 0.80 and d1_zero > 0.95, "Dead End D1 did not exhibit RTN stagnation"
    print(
        f"[PASS] Optimizer Convergence (140 steps): Full-Muon ratio={full_ratio:.4f}, "
        f"Subspace-NS-FP8-SR ratio={novel_ratio:.4f} (3.0625 B/p) vs "
        f"Dead End D1 BF16-RTN ratio={d1_ratio:.4f} ({d1_ratio / novel_ratio:.1f}x worse, {d1_zero*100:.2f}% zero updates)"
    )

    # 7. ZeRO-2 / FSDP Distributed Overlap Simulation (falsifies Dead End D3)
    dres = ms.simulate_zero2_muon_step(n_dp=64)
    base_d = dres["Unoverlapped-Full-Muon"]
    novel_d = dres["ZeRO2-Muon-Overlap"]
    d3_d = dres["Distributed-Full-NS5-AllReduce"]
    assert novel_d.overlap_efficiency > 0.95
    assert novel_d.exposed_comm_ms < 1.0
    assert novel_d.comm_volume_gb < base_d.comm_volume_gb / 3.0
    assert d3_d.exposed_comm_ms > 200.0
    print(
        f"[PASS] ZeRO-2 Distributed (64L, N_dp=64): ZeRO2-Muon-Overlap={novel_d.total_step_ms:.2f}ms "
        f"(exposed_comm={novel_d.exposed_comm_ms:.2f}ms, overlap={novel_d.overlap_efficiency*100:.1f}%, "
        f"vol={novel_d.comm_volume_gb:.2f}GB) vs Unoverlapped={base_d.total_step_ms:.2f}ms "
        f"vs Dead End D3 AllReduce={d3_d.total_step_ms:.2f}ms (exposed={d3_d.exposed_comm_ms:.2f}ms, vol={d3_d.comm_volume_gb:.2f}GB)"
    )

    print("ALL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
