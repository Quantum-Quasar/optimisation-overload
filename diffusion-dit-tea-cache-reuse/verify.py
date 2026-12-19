#!/usr/bin/env python3
"""Deterministic verification suite for `diffusion-dit-tea-cache-reuse` (Wave 29).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `/home/spark/.elan/bin/lean`
   (no Mathlib, zero sorry, zero custom axioms, >= 8 theorems).
2. Polynomial-rescaled timestep-embedding delta estimator calibration (`R^2 > 0.85`).
3. 4-way comparison across low/standard/high CFG scales (`3.0, 7.5, 12.0`):
   Full 50-Step DiT vs Fixed Every-2nd-Step Cache vs Naive Aggressive Threshold vs `TeaCache-DiTBound`.
4. Strict simultaneous speed + quality dominance over Fixed Every-2nd-Step Cache at `tau = 0.145`
   and strong high-CFG quality preservation at `tau = 0.125`.
5. Quantitative graveyard failure modes (naive aggressive threshold collapse `FID > 0.30` / `PSNR < 29 dB`,
   fixed uniform step-skipping high-CFG FID degradation).

Exits 0 on PASS, non-zero on FAIL.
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

from sim import CFG_SCALES, run_cfg_sweep, run_threshold_sweep


def verify_lean_proofs() -> int:
    """Compile proofs.lean and verify zero sorry, zero Mathlib, zero custom axioms, >= 8 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "proofs.lean must NOT import Mathlib"
    assert not re.search(r"\bsorry\b", src), "proofs.lean must contain ZERO sorry"
    assert not re.search(
        r"^\s*axiom\b", src, re.MULTILINE
    ), "proofs.lean must contain ZERO custom axioms"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found"
        lean_bin = found

    t0 = time.perf_counter()
    proc = subprocess.run(
        [lean_bin, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Lean 4 verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    print(f"[PASS] Lean 4 proofs verified ({len(theorems)} theorems, 0 sorry, 0 axioms, {dt:.2f}s)")
    return len(theorems)


def verify_all() -> None:
    t_start = time.perf_counter()

    # 1. Lean 4 proofs
    verify_lean_proofs()

    # 2. Full CFG sweep (3.0, 7.5, 12.0)
    res, poly_r2 = run_cfg_sweep(cfg_scales=CFG_SCALES, num_samples=32, seed=42)
    assert poly_r2 > 0.85, f"Expected polynomial estimator R^2 > 0.85, got {poly_r2:.4f}"
    print(f"[PASS] Poly-3 timestep-embedding delta estimator calibrated: R^2 = {poly_r2:.4f}")

    # CFG=3.0: faster than Fixed Every-2nd-Step at matched quality
    r3_fix = res[3.0]["fixed_every2"]
    r3_tea = res[3.0]["teacache_ditbound"]
    assert r3_tea.e2e_speedup > r3_fix.e2e_speedup
    assert r3_tea.psnr_db > 39.0

    # CFG=7.5: much lower L2, higher PSNR, 2.7x lower FID than fixed_every2
    r7_fix = res[7.5]["fixed_every2"]
    r7_agg = res[7.5]["naive_aggressive"]
    r7_tea = res[7.5]["teacache_ditbound"]
    assert r7_tea.rel_l2_error < r7_fix.rel_l2_error * 0.65
    assert r7_tea.psnr_db > r7_fix.psnr_db + 4.0
    assert r7_tea.fid_proxy < r7_fix.fid_proxy * 0.40
    assert r7_agg.psnr_db < 29.0 and r7_agg.fid_proxy > 0.30

    # CFG=12.0: 3.6x+ lower FID, +5.9 dB PSNR vs fixed_every2; 60x better FID than aggressive
    r12_fix = res[12.0]["fixed_every2"]
    r12_agg = res[12.0]["naive_aggressive"]
    r12_tea = res[12.0]["teacache_ditbound"]
    assert r12_tea.rel_l2_error < r12_fix.rel_l2_error * 0.55
    assert r12_tea.psnr_db > r12_fix.psnr_db + 5.5
    assert r12_tea.fid_proxy < r12_fix.fid_proxy * 0.30
    assert r12_agg.fid_proxy > 0.80
    assert r12_tea.early_exec_ratio >= 0.85 and r12_tea.late_exec_ratio >= 0.95
    print(
        f"[PASS] CFG sweep (3.0/7.5/12.0): "
        f"CFG=3.0 TeaCache={r3_tea.e2e_speedup:.2f}x (PSNR={r3_tea.psnr_db:.2f}dB); "
        f"CFG=7.5 TeaCache={r7_tea.e2e_speedup:.2f}x (L2={r7_tea.rel_l2_error:.4f}, PSNR={r7_tea.psnr_db:.2f}dB, FID={r7_tea.fid_proxy:.4f}) "
        f"vs Fix2 (2.00x, FID={r7_fix.fid_proxy:.4f}) vs Agg (FID={r7_agg.fid_proxy:.4f}); "
        f"CFG=12.0 TeaCache={r12_tea.e2e_speedup:.2f}x (FID={r12_tea.fid_proxy:.4f} vs Fix2 {r12_fix.fid_proxy:.4f} vs Agg {r12_agg.fid_proxy:.4f})"
    )

    # 3. Iso-speedup / simultaneous strict dominance check at tau=0.145 & collapse cliff at tau>=0.35
    tsweep = run_threshold_sweep(cfg_scale=7.5, num_samples=32, seed=42)
    r_iso = tsweep[0.145]
    assert r_iso.e2e_speedup > r7_fix.e2e_speedup  # 2.16x > 2.00x
    assert r_iso.rel_l2_error < r7_fix.rel_l2_error  # 0.0087 < 0.0102
    assert r_iso.psnr_db > r7_fix.psnr_db  # 41.32 > 39.88 dB
    assert r_iso.fid_proxy < r7_fix.fid_proxy  # 0.0154 < 0.0208
    assert tsweep[0.35].psnr_db < 32.0 and tsweep[0.35].fid_proxy > 0.14
    print(
        f"[PASS] Simultaneous speed+quality dominance @tau=0.145 (CFG=7.5): "
        f"TeaCache {r_iso.e2e_speedup:.2f}x > Fix2 {r7_fix.e2e_speedup:.2f}x, "
        f"L2 {r_iso.rel_l2_error:.4f} < {r7_fix.rel_l2_error:.4f}, "
        f"PSNR {r_iso.psnr_db:.2f} > {r7_fix.psnr_db:.2f}dB, "
        f"FID {r_iso.fid_proxy:.4f} < {r7_fix.fid_proxy:.4f}"
    )

    elapsed = time.perf_counter() - t_start
    print(f"[PASS] ALL CHECKS PASSED in {elapsed:.2f}s")


if __name__ == "__main__":
    verify_all()
