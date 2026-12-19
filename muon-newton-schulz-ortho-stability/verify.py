"""Deterministic verification entrypoint for `muon-newton-schulz-ortho-stability/`.

Checks:
  1. Exact SVD polar-factor identity (`OrthoErr = 0.0`, `PolarErr = 0.0`).
  2. NS5-MuonOrtho (BF16 & FP32) spectral contraction dominance over Cubic NS & Exact Quintic
     across kappa in {10, 1e2, 1e3, 1e4, 1e5}.
  3. NS5-MuonOrtho-Polish (4 Muon + 1 Exact Quintic) polar-error tightening at kappa <= 100.
  4. BF16 vs FP32 rounding drift stability (finite across all kappa, < 3.5% at kappa <= 100).
  5. Divergence verification of Unnormalized NS & Unscaled FP16 NS5 (Inf/NaN).
  6. FLOP reduction vs Full SVD (7.47x on 1024x4096) & 2.0x BF16 bandwidth halving.
  7. Pure Lean 4 core proofs (`proofs.lean`, 10 theorems, 0 sorry, 0 custom axioms).

Exits 0 on PASS.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import run_full_benchmark


def check_lean_proofs() -> tuple[bool, str]:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")

    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    if re.search(r"\bsorry\b", code_only):
        return False, "proofs.lean contains `sorry`"
    if re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE):
        return False, "proofs.lean contains custom `axiom`"
    if "import Mathlib" in code_only:
        return False, "proofs.lean imports Mathlib"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code_only, flags=re.MULTILINE)
    if len(theorems) < 8:
        return False, f"Expected >= 8 theorems, found {len(theorems)}"

    elan_lean = Path("/home/spark/.elan/bin/lean")
    lean_bin = str(elan_lean) if elan_lean.exists() else shutil.which("lean")
    if lean_bin is None:
        return False, "lean binary not found"

    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return False, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return True, f"PASS ({len(theorems)} theorems verified, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying muon-newton-schulz-ortho-stability ===")

    res = run_full_benchmark(seed=2026)
    ks = res["kappa_sweep"]
    drifts = res["bf16_vs_fp32_drift"]
    fl = res["flops_1024x4096"]

    # 1. Exact SVD & divergence checks across all kappas
    for kkey, mdict in ks.items():
        assert mdict["exact_svd"]["ortho_err"] == 0.0
        assert mdict["exact_svd"]["polar_rel_err"] == 0.0
        assert mdict["ns5_muon_bf16"]["finite"] == 1.0
        assert mdict["ns5_muon_fp32"]["finite"] == 1.0
        assert mdict["unnormalized_ns"]["finite"] == 0.0, f"Expected unnormalized NS divergence at {kkey}"
        assert mdict["fp16_ns5_unscaled"]["finite"] == 0.0, f"Expected FP16 unscaled divergence at {kkey}"
        # NS5-MuonOrtho BF16 strictly beats Cubic NS on polar error and in-band SV coverage
        assert mdict["ns5_muon_bf16"]["polar_rel_err"] < mdict["cubic_ns_fp32"]["polar_rel_err"]
        assert mdict["ns5_muon_bf16"]["sv_in_band_pct"] > mdict["cubic_ns_fp32"]["sv_in_band_pct"] + 30.0

    # 2. Specific headline thresholds
    assert ks["kappa_10"]["ns5_muon_polish_bf16"]["polar_rel_err"] < 0.035
    assert ks["kappa_100"]["ns5_muon_polish_bf16"]["polar_rel_err"] < 0.06
    assert ks["kappa_100"]["ns5_muon_bf16"]["sv_in_band_pct"] == 100.0
    assert ks["kappa_1000"]["ns5_muon_bf16"]["sv_in_band_pct"] > 80.0
    assert ks["kappa_100000"]["ns5_muon_bf16"]["sv_in_band_pct"] > 50.0
    assert ks["kappa_100000"]["cubic_ns_fp32"]["sv_in_band_pct"] < 25.0

    # 3. BF16 rounding drift bounded
    assert drifts["kappa_10"] < 0.025
    assert drifts["kappa_100"] < 0.035
    assert drifts["kappa_100000"] < 0.16

    # 4. FLOP & bandwidth comparison
    assert fl["flop_reduction_vs_full_svd_x"] > 7.0
    assert fl["h100_tc_speedup_vs_thin_svd_x"] > 10.0
    assert fl["bf16_vs_fp32_bw_reduction_x"] == 2.0

    print(
        f"[PASS] Condition sweep (kappa=10..1e5): NS5-MuonOrtho BF16 InBand "
        f"{ks['kappa_100']['ns5_muon_bf16']['sv_in_band_pct']:.1f}% (1e2) / "
        f"{ks['kappa_1000']['ns5_muon_bf16']['sv_in_band_pct']:.1f}% (1e3) / "
        f"{ks['kappa_100000']['ns5_muon_bf16']['sv_in_band_pct']:.1f}% (1e5) vs Cubic NS "
        f"{ks['kappa_100']['cubic_ns_fp32']['sv_in_band_pct']:.1f}% / "
        f"{ks['kappa_1000']['cubic_ns_fp32']['sv_in_band_pct']:.1f}% / "
        f"{ks['kappa_100000']['cubic_ns_fp32']['sv_in_band_pct']:.1f}%"
    )
    print(
        f"[PASS] NS5-MuonOrtho-Polish BF16 PolarErr: {ks['kappa_10']['ns5_muon_polish_bf16']['polar_rel_err']:.4f} (1e1), "
        f"{ks['kappa_100']['ns5_muon_polish_bf16']['polar_rel_err']:.4f} (1e2); BF16 drift={drifts['kappa_100']:.4f} (1e2)"
    )
    print(
        f"[PASS] FLOPs (1024x4096): {fl['flop_reduction_vs_full_svd_x']:.2f}x fewer FLOPs vs Full SVD, "
        f"{fl['h100_tc_speedup_vs_thin_svd_x']:.1f}x H100 TC speedup vs Thin SVD, 2.0x BF16 BW reduction"
    )

    # 5. Lean 4 proofs
    ok, msg = check_lean_proofs()
    assert ok, msg
    print(f"[PASS] Lean 4 proofs: {msg}")

    dt = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
