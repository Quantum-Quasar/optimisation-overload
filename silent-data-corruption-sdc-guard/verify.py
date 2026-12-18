#!/usr/bin/env python3
"""
silent-data-corruption-sdc-guard/verify.py

Deterministic verification entrypoint (<15s CPU, zero wall-clock assertions)
for Wave 22 (Reliability & Fault Tolerance Frontiers):
Low-Overhead Algorithm-Based Fault Tolerance (ABFT) Checksums for FP8/FP4
Tensor Core GEMMs Against Silent Data Corruption (SDC) Bit-Flips.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from sdc_abft import (
    AllOnesABFT,
    FixedThresholdABFT,
    RandProjFP32ABFT,
    TileGuardABFT,
    abft_extra_flops,
    abft_overhead_pct,
    dmr_extra_flops,
    inject_antisymmetric_dual_flip,
    inject_bf16_bitflip,
    inject_fp32_bitflip,
    simulate_cluster_sdc_recovery,
    tensor_core_gemm,
    tiled_abft_overhead_pct,
)


def verify_lean_proofs() -> int:
    proofs_path = os.path.join(SCRIPT_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    code_only = "\n".join(
        line for line in no_block.splitlines() if not line.strip().startswith("--")
    )
    assert not re.search(r"\bsorry\b", code_only), "Found sorry in proofs.lean!"
    assert not re.search(r"\baxiom\b", code_only), "Found custom axiom in proofs.lean!"
    assert "import Mathlib" not in code_only, "Mathlib import forbidden!"

    theorems = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.M)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    res = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def main() -> int:
    print("=== Wave 22: Silent Data Corruption (SDC) ABFT Guard Verifier ===")
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 1. Pure Lean 4.36.0 Core Formal Proofs
    # ------------------------------------------------------------------
    n_theorems = verify_lean_proofs()
    print(
        f"[PASS] Lean 4.36.0 core proofs: {n_theorems} theorems verified "
        "(Init only, 0 Mathlib, 0 sorry, 0 custom axioms)"
    )

    # ------------------------------------------------------------------
    # 2. Exact FLOP Overhead vs DMR (O(1/N) Scaling)
    # ------------------------------------------------------------------
    oh_4096 = abft_overhead_pct(4096, 4096, 4096, r=2)
    oh_2048 = abft_overhead_pct(2048, 2048, 2048, r=2)
    oh_1024 = abft_overhead_pct(1024, 1024, 1024, r=2)
    oh_512 = abft_overhead_pct(512, 512, 512, r=2)
    oh_tiled_4096 = tiled_abft_overhead_pct(4096, 4096, 4096, r=2, num_tiles=8)
    dmr_ratio_4096 = dmr_extra_flops(4096, 4096, 4096) / abft_extra_flops(4096, 4096, 4096, r=2)

    assert oh_4096 < 0.5, f"Expected <0.5% overhead at N=4096, got {oh_4096:.4f}%"
    assert oh_512 < 1.5, f"Expected <1.5% overhead at N=512, got {oh_512:.4f}%"
    assert oh_tiled_4096 < 0.5, f"Expected <0.5% TileGuard overhead at N=4096, got {oh_tiled_4096:.4f}%"
    print(
        f"[PASS] FLOP overhead: RandProj(r=2) = {oh_4096:.4f}% (N=4096, {dmr_ratio_4096:.1f}x cheaper than DMR), "
        f"{oh_2048:.4f}% (N=2048), {oh_1024:.4f}% (N=1024), {oh_512:.4f}% (N=512); "
        f"TileGuard(r=2, T=8) = {oh_tiled_4096:.4f}% (N=4096)"
    )

    # ------------------------------------------------------------------
    # 3. Clean False-Positive Rate (<0.01%) Across Scales & Formats
    # ------------------------------------------------------------------
    for in_fmt, out_fmt in [("fp8_e4m3", "fp32"), ("fp4_e2m1", "fp32"), ("fp8_e4m3", "bf16")]:
        guard = RandProjFP32ABFT(r=2, z_alpha=6.0, output_fmt=out_fmt)
        fp_count = 0
        trials = 100
        max_ratio = 0.0
        for _ in range(trials):
            scale_a = float(10.0 ** rng.uniform(-2.0, 2.0))
            scale_b = float(10.0 ** rng.uniform(-2.0, 2.0))
            A = (rng.standard_normal((128, 256)) * scale_a).astype(np.float32)
            B = (rng.standard_normal((256, 128)) * scale_b).astype(np.float32)
            Aq, Bq, C = tensor_core_gemm(A, B, input_fmt=in_fmt, output_fmt=out_fmt)
            res = guard.check(Aq, Bq, C, rng)
            if res.detected:
                fp_count += 1
            max_ratio = max(max_ratio, res.max_ratio)
        fpr_pct = 100.0 * fp_count / trials
        assert fpr_pct < 0.01, f"FPR too high for {in_fmt}->{out_fmt}: {fpr_pct:.4f}%"
        print(
            f"[PASS] Clean FPR ({in_fmt}->{out_fmt}): {fp_count}/{trials} ({fpr_pct:.4f}% < 0.01%), "
            f"max |R|/tau = {max_ratio:.4f}"
        )

    # ------------------------------------------------------------------
    # 4. Sign & Exponent SDC Bit-Flip Detection (>=99.9%) in FP8 & FP4 GEMMs
    # ------------------------------------------------------------------
    for in_fmt in ["fp8_e4m3", "fp4_e2m1"]:
        guard = RandProjFP32ABFT(r=2, z_alpha=6.0, output_fmt="fp32")
        A = rng.standard_normal((128, 256)).astype(np.float32)
        B = rng.standard_normal((256, 128)).astype(np.float32)
        Aq, Bq, C = tensor_core_gemm(A, B, input_fmt=in_fmt, output_fmt="fp32")
        det = 0
        total = 1000
        for _ in range(total):
            r_i = int(rng.integers(0, 128))
            c_j = int(rng.integers(0, 128))
            while abs(float(C[r_i, c_j])) < 1e-2:
                r_i = int(rng.integers(0, 128))
                c_j = int(rng.integers(0, 128))
            bit = int(rng.choice([31, 30, 29, 28, 27, 26, 25, 24, 23]))
            C_bad = inject_fp32_bitflip(C, r_i, c_j, bit)
            if guard.check(Aq, Bq, C_bad, rng).detected:
                det += 1
        det_pct = 100.0 * det / total
        assert det_pct >= 99.9, f"Expected >=99.9% detection for {in_fmt}, got {det_pct:.2f}%"
        print(f"[PASS] RandProj-FP32-ABFT ({in_fmt}->fp32) sign/exp bit-flip detection: {det}/{total} ({det_pct:.2f}% >= 99.9%)")

    # ------------------------------------------------------------------
    # 5. TileGuard-ABFT + Online Rollback-on-Detect on Post-Cast BF16 GEMM
    # ------------------------------------------------------------------
    tg = TileGuardABFT(tile_rows=64, r=2, z_alpha=6.0, output_fmt="bf16")
    A = rng.standard_normal((512, 256)).astype(np.float32)
    B = rng.standard_normal((256, 128)).astype(np.float32)
    Aq, Bq, C = tensor_core_gemm(A, B, input_fmt="fp8_e4m3", output_fmt="bf16")
    # Verify clean BF16 triggers 0 tile recomputes
    clean_tg = tg.check_and_recover(Aq, Bq, C, rng)
    assert not clean_tg.detected and len(clean_tg.recomputed_tiles) == 0

    # Verify upper exponent (bits 8..14) + sign (bit 15) catastrophic flips on significant entries
    det_tg = 0
    rec_tg = 0
    total_tg = 200
    for _ in range(total_tg):
        r_i = int(rng.integers(0, 512))
        c_j = int(rng.integers(0, 128))
        while abs(float(C[r_i, c_j])) < 4.0:
            r_i = int(rng.integers(0, 512))
            c_j = int(rng.integers(0, 128))
        bit = int(rng.choice([15, 14, 13, 12, 11, 10, 9, 8]))
        C_bad = inject_bf16_bitflip(C, r_i, c_j, bit)
        res = tg.check_and_recover(Aq, Bq, C_bad, rng)
        if res.detected:
            det_tg += 1
        if res.recovered_clean and np.array_equal(res.C_clean, C):
            rec_tg += 1
    tg_pct = 100.0 * det_tg / total_tg
    assert tg_pct >= 99.0 and rec_tg == det_tg, f"TileGuard BF16 failed: det={det_tg}/{total_tg}, rec={rec_tg}"
    print(
        f"[PASS] TileGuard-ABFT (fp8->bf16, B_M=64) catastrophic sign/exp detection & exact recovery: "
        f"{det_tg}/{total_tg} ({tg_pct:.2f}%), bit-exact rollback recovery={rec_tg}/{det_tg}"
    )

    # ------------------------------------------------------------------
    # 6. Falsification of Dead End #2: All-Ones Checksum vs Anti-Symmetric Dual Flips
    # ------------------------------------------------------------------
    all_ones = AllOnesABFT(output_fmt="fp32")
    rand_guard = RandProjFP32ABFT(r=2, z_alpha=6.0, output_fmt="fp32")
    A = rng.standard_normal((128, 256)).astype(np.float32)
    B = rng.standard_normal((256, 128)).astype(np.float32)
    Aq, Bq, C = tensor_core_gemm(A, B, input_fmt="fp8_e4m3", output_fmt="fp32")
    ao_det, rp_det = 0, 0
    for _ in range(200):
        r1, r2 = rng.choice(128, size=2, replace=False)
        c_j = int(rng.integers(0, 128))
        delta = float(rng.uniform(0.5, 50.0))
        C_bad = inject_antisymmetric_dual_flip(C, int(r1), int(r2), c_j, delta)
        if all_ones.check(Aq, Bq, C_bad).detected:
            ao_det += 1
        if rand_guard.check(Aq, Bq, C_bad, rng).detected:
            rp_det += 1
    assert ao_det == 0, f"Expected 0% AllOnes detection on anti-symmetric flips, got {ao_det}/200"
    assert rp_det == 200, f"Expected 100% RandProj detection on anti-symmetric flips, got {rp_det}/200"
    print(
        f"[PASS] Dead End #2 falsified (Anti-Symmetric Dual Flips): "
        f"AllOnes = {ao_det}/200 (0.0%), RandProj-FP32-ABFT = {rp_det}/200 (100.0%)"
    )

    # ------------------------------------------------------------------
    # 7. Falsification of Dead End #3: Uncalibrated Fixed Threshold tau
    # ------------------------------------------------------------------
    fixed_tight = FixedThresholdABFT(tau_fixed=1e-2)
    fp_tight = 0
    n_k8192 = 20
    for _ in range(n_k8192):
        A_big = rng.standard_normal((32, 8192)).astype(np.float32)
        B_big = rng.standard_normal((8192, 32)).astype(np.float32)
        Aq_b, Bq_b, C_b = tensor_core_gemm(A_big, B_big, input_fmt="bf16", output_fmt="bf16")
        if fixed_tight.check(Aq_b, Bq_b, C_b, rng).detected:
            fp_tight += 1
    fpr_tight_pct = 100.0 * fp_tight / n_k8192
    assert fpr_tight_pct > 40.0, f"Expected >40% FPR for tight fixed tau, got {fpr_tight_pct:.1f}%"

    fixed_loose = FixedThresholdABFT(tau_fixed=10.0)
    miss_loose = 0
    for _ in range(100):
        A_sm = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
        B_sm = (rng.standard_normal((128, 64)) * 0.05).astype(np.float32)
        Aq_s, Bq_s, C_s = tensor_core_gemm(A_sm, B_sm, input_fmt="fp8_e4m3", output_fmt="fp32")
        r_i, c_j = int(rng.integers(0, 64)), int(rng.integers(0, 64))
        C_s_bad = inject_fp32_bitflip(C_s, r_i, c_j, 31)
        if not fixed_loose.check(Aq_s, Bq_s, C_s_bad, rng).detected:
            miss_loose += 1
    assert miss_loose == 100, f"Expected 100% miss for loose fixed tau, got {miss_loose}/100"
    print(
        f"[PASS] Dead End #3 falsified (Fixed Threshold): "
        f"tight tau=1e-2 triggers {fp_tight}/{n_k8192} ({fpr_tight_pct:.1f}% > 40%) FPR on clean K=8192 BF16 GEMMs; "
        f"loose tau=10.0 misses {miss_loose}/100 (100.0%) sign flips on small-scale layers"
    )

    # ------------------------------------------------------------------
    # 8. Falsification of Dead Ends #1 & #4: 100K-GPU Cluster Goodput
    # ------------------------------------------------------------------
    sim = simulate_cluster_sdc_recovery(seed=42)
    abft_rep = sim["randproj_abft_rollback"]
    dmr_rep = sim["dmr_2x"]
    loss_rep = sim["loss_spike_only"]

    assert abft_rep.effective_goodput_pct > 99.5
    assert dmr_rep.effective_goodput_pct == 50.0
    assert loss_rep.effective_goodput_pct < 90.0
    assert abft_rep.wasted_gpu_hours * 100.0 < loss_rep.wasted_gpu_hours
    print(
        f"[PASS] Dead Ends #1 & #4 falsified (100K-GPU cluster, {abft_rep.sdc_events} SDCs): "
        f"RandProj-ABFT+Rollback = {abft_rep.effective_goodput_pct:.2f}% goodput ({abft_rep.wasted_gpu_hours:.1f} wasted GPU-h) vs "
        f"Loss-Spike-Only = {loss_rep.effective_goodput_pct:.2f}% ({loss_rep.wasted_gpu_hours:.1f} wasted GPU-h) vs "
        f"DMR = {dmr_rep.effective_goodput_pct:.2f}% ({dmr_rep.wasted_gpu_hours:.1f} wasted GPU-h)"
    )

    print("=== ALL VERIFICATION GATES PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
