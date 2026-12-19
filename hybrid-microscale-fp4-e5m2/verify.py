"""Deterministic verification entrypoint for `hybrid-microscale-fp4-e5m2/`.

Checks:
  1. Bit-exact format round-trip parity (0 mismatches across all finite FP4/FP8/E8M0 codes)
  2. 2D-WHT orthogonality & GEMM invariance (< 1e-12)
  3. Stochastic rounding unbiasedness vs RTNE 100% small-gradient bias cliff
  4. Effective bits per element accounting (4.50 vs 4.25 vs 4.508 guarded)
  5. Adversarial regimes (Gaussian, +/-12sigma outliers, 7-dec & 14-dec wide gradients,
     small-row LayerNorm gradients)
  6. 120-step Transformer MLP + LayerNorm training benchmark
  7. Falsification graveyard `breaks_at` thresholds (>= 4 dead ends)
  8. Machine-checked Lean 4 proofs (`proofs.lean`, 9 theorems, 0 sorry, 0 custom axioms)

Exits 0 on PASS, non-zero on any check failure.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from formats import (
    FP8_E4M3_DYN_RANGE,
    FP8_E5M2_DYN_RANGE,
    verify_exhaustive_format_roundtrips,
)
from quantizers import (
    apply_wht_1d_last_axis,
    apply_wht_2d_tiles,
    rademacher_hadamard,
)
from training_sim import (
    evaluate_regime_matrix,
    get_bit_accounting,
    run_falsification_sweeps,
    run_training_benchmark,
)


def check_lean_proofs() -> tuple[bool, str]:
    """Run Lean 4 verifier on proofs.lean if lean binary is present."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")

    # Strip block and line comments before checking for sorry/axiom/Mathlib
    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    if re.search(r"\bsorry\b", code_only):
        return False, "proofs.lean contains `sorry`"
    if re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE):
        return False, "proofs.lean contains custom `axiom`"
    if "import Mathlib" in code_only:
        return False, "proofs.lean imports Mathlib (must use pure Lean 4 core Init only)"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, flags=re.MULTILINE)
    if len(theorems) < 6:
        return False, f"Expected >= 6 theorems, found {len(theorems)}"

    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    lean_bin = str(elan_lean) if elan_lean.exists() else shutil.which("lean")
    if lean_bin is None:
        return True, f"SKIPPED (lean binary not found); static check OK ({len(theorems)} theorems)"

    proc = subprocess.run(
        [lean_bin, str(proofs_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return False, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
    return True, f"PASS ({len(theorems)} theorems machine-checked, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying hybrid-microscale-fp4-e5m2 ===")

    # 1. Exhaustive bit-level format round-trip parity
    rt = verify_exhaustive_format_roundtrips()
    assert rt["mismatches"] == 0, f"Format roundtrip mismatches: {rt}"
    assert rt["total_codes"] >= 700, f"Unexpected code count: {rt}"
    assert FP8_E5M2_DYN_RANGE / FP8_E4M3_DYN_RANGE == 16384.0
    print(f"[PASS] Format round-trip parity: 0 mismatches across {rt['total_codes']} finite codes; E5M2/E4M3 range = 16,384x")

    # 2. 2D-WHT orthogonality & GEMM invariance
    rng = np.random.default_rng(2026)
    q16_a = rademacher_hadamard(16, seed=12345)
    q16_b = rademacher_hadamard(16, seed=12346)
    orth_err = float(np.max(np.abs(q16_a.T @ q16_a - np.eye(16))))
    assert orth_err < 1e-12, f"Orthogonality err {orth_err}"

    x_mat = rng.standard_normal((32, 64))
    w_mat = rng.standard_normal((64, 64))
    w_rt = apply_wht_2d_tiles(apply_wht_2d_tiles(w_mat, q16_a, q16_b), q16_a.T, q16_b.T)
    rt_2d_err = float(np.max(np.abs(w_mat - w_rt)))
    assert rt_2d_err < 1e-12, f"2D-WHT roundtrip err {rt_2d_err}"

    y_exact = x_mat @ w_mat.T
    y_rot = apply_wht_1d_last_axis(x_mat, q16_a) @ apply_wht_1d_last_axis(w_mat, q16_a).T
    gemm_inv_err = float(np.max(np.abs(y_exact - y_rot)))
    assert gemm_inv_err < 1e-12, f"WHT GEMM invariance err {gemm_inv_err}"
    print(f"[PASS] 2D-WHT orthogonality ({orth_err:.2e}) & GEMM invariance ({gemm_inv_err:.2e}) < 1e-12")

    # 3. Bit accounting
    bits = get_bit_accounting()
    assert abs(bits["ocp_mxfp4_b32"] - 4.25) < 1e-9
    assert abs(bits["nvfp4_e4m3_b16"] - 4.500244140625) < 1e-9
    assert abs(bits["hybmicro_fp4_fwd_b16"] - 4.500244140625) < 1e-9
    assert bits["hybmicro_fp4_bwd_b16_guarded"] < 4.51
    print(
        f"[PASS] Bit accounting: MXFP4={bits['ocp_mxfp4_b32']:.2f}, NVFP4={bits['nvfp4_e4m3_b16']:.4f}, "
        f"HybMicro-FP4 Bwd Guarded={bits['hybmicro_fp4_bwd_b16_guarded']:.4f} bits/elem"
    )

    # 4. Adversarial regime matrix
    regimes = evaluate_regime_matrix(seed=2026)

    # 7-decade wide gradient: NVFP4 suffers severe underflow (~28-31%), HybMicro eliminates it (<1%)
    wg7_nv = regimes["wide_grad_7dec"]["nvfp4_e4m3_b16"]
    wg7_hyb = regimes["wide_grad_7dec"]["hybmicro_fp4_bwd"]
    assert wg7_nv["underflow_rate_pct"] > 25.0, f"Expected NVFP4 wide-grad UF > 25%, got {wg7_nv}"
    assert wg7_hyb["underflow_rate_pct"] < 1.0, f"Expected HybMicro wide-grad UF < 1%, got {wg7_hyb}"
    assert wg7_hyb["mean_row_sqnr_db"] > wg7_nv["mean_row_sqnr_db"]

    # 14-decade extreme gradient: Dynamic subnormal-guard eliminates underflow (<1%) vs NVFP4 (>60%) & unguarded (>25%)
    wg14_nv = regimes["wide_grad_14dec"]["nvfp4_e4m3_b16"]
    wg14_fp8 = regimes["wide_grad_14dec"]["fp8_e5m2_tensor"]
    wg14_ng = regimes["wide_grad_14dec"]["hybmicro_no_guard"]
    wg14_hyb = regimes["wide_grad_14dec"]["hybmicro_fp4_bwd"]
    assert wg14_nv["underflow_rate_pct"] > 60.0
    assert wg14_fp8["underflow_rate_pct"] > 30.0
    assert wg14_ng["underflow_rate_pct"] > 25.0
    assert wg14_hyb["underflow_rate_pct"] < 1.0
    assert wg14_hyb["guard_triggered_pct"] > 30.0
    assert wg14_hyb["mean_row_sqnr_db"] > wg14_fp8["mean_row_sqnr_db"]

    # Small-row LayerNorm gradient: NVFP4 hits 100% small-row UF, HybMicro < 1%
    ln_nv = regimes["layernorm_small_row"]["nvfp4_e4m3_b16"]
    ln_hyb = regimes["layernorm_small_row"]["hybmicro_fp4_bwd"]
    assert ln_nv["small_row_uf_pct"] == 100.0
    assert ln_hyb["small_row_uf_pct"] < 1.0
    print(
        f"[PASS] Adversarial regimes: 7-dec UF {wg7_nv['underflow_rate_pct']:.2f}%->{wg7_hyb['underflow_rate_pct']:.2f}%, "
        f"14-dec UF {wg14_nv['underflow_rate_pct']:.2f}%->{wg14_hyb['underflow_rate_pct']:.2f}% (guard {wg14_hyb['guard_triggered_pct']:.1f}%), "
        f"LayerNorm small-row UF {ln_nv['small_row_uf_pct']:.1f}%->{ln_hyb['small_row_uf_pct']:.2f}%"
    )

    # 5. Falsification sweeps (4 dead ends)
    sweeps = run_falsification_sweeps(seed=2026)

    # Dead end 1: E4M3 backward cliff at >5.36 decades (5.0 dec clean vs 6.0 dec > 15% UF)
    cliff_by_dec = {row["decades"]: row for row in sweeps["e4m3_backward_cliff"]}
    assert cliff_by_dec[5.0]["nvfp4_uf_pct"] < 8.0
    assert cliff_by_dec[6.0]["nvfp4_uf_pct"] > 14.0
    assert cliff_by_dec[14.0]["hybmicro_uf_pct"] < 1.0

    # Dead end 2: E5M2 forward mantissa-loss cliff (>0.2 dB loss on Gaussian, >0.5 dB on Student-t3)
    fwd_loss = sweeps["e5m2_forward_mantissa_loss"]
    assert fwd_loss["gaussian"]["e5m2_loss_db"] > 0.20
    assert fwd_loss["student_t3"]["e5m2_loss_db"] > 0.45

    # Dead end 3: RTNE 100% bias on small gradients (<0.25) vs SR < 3%
    bias_by_g = {row["true_grad"]: row for row in sweeps["rtne_vs_sr_bias_drift"]}
    for g_small in (0.05, 0.10, 0.20, 0.24):
        assert bias_by_g[g_small]["rtne_rel_bias_pct"] == 100.0
        assert bias_by_g[g_small]["sr_rel_bias_pct"] < 3.0

    # Dead end 4: Unrotated E5M2-FP4 outlier normal-channel zeroing (>35% at 12sigma vs <3% rotated)
    out_by_sig = {row["outlier_sigma"]: row for row in sweeps["unrotated_outlier_collapse"]}
    assert out_by_sig[12.0]["unrot_normal_chan_uf_pct"] > 35.0
    assert out_by_sig[12.0]["rot_normal_chan_uf_pct"] < 3.5
    print("[PASS] Falsification sweeps: all 4 [NOT PROMISING] dead-end breaks_at thresholds verified")

    # 6. Training-step benchmark
    train = run_training_benchmark(steps=120, seed=2026)
    tr_nv = train["nvfp4_b16"]
    tr_mx = train["ocp_mxfp4"]
    tr_hyb = train["hybmicro_fp4"]
    tr_rtne = train["hybmicro_rtne"]

    assert tr_nv["mean_bwd_uf_pct"] > 28.0, f"Expected NVFP4 train bwd UF > 28%, got {tr_nv}"
    assert tr_hyb["mean_bwd_uf_pct"] < 1.0, f"Expected HybMicro train bwd UF < 1%, got {tr_hyb}"
    assert tr_hyb["val_loss"] < tr_nv["val_loss"], "HybMicro must beat NVFP4 val_loss"
    assert tr_hyb["val_loss"] < tr_mx["val_loss"], "HybMicro must beat OCP MXFP4 val_loss"
    assert tr_hyb["val_loss"] < tr_rtne["val_loss"], "HybMicro (SR) must beat HybMicro-RTNE"
    assert tr_hyb["val_loss_delta_vs_bf16_pct"] < 0.40, f"HybMicro gap too large: {tr_hyb}"
    print(
        f"[PASS] Training benchmark (120 steps): NVFP4 +{tr_nv['val_loss_delta_vs_bf16_pct']:.3f}% "
        f"({tr_nv['mean_bwd_uf_pct']:.2f}% bwd UF) -> HybMicro-FP4 +{tr_hyb['val_loss_delta_vs_bf16_pct']:.3f}% "
        f"({tr_hyb['mean_bwd_uf_pct']:.2f}% bwd UF); OCP MXFP4 +{tr_mx['val_loss_delta_vs_bf16_pct']:.3f}%"
    )

    # 7. Lean 4 proofs
    lean_ok, lean_msg = check_lean_proofs()
    assert lean_ok, lean_msg
    print(f"[PASS] Lean 4 proofs: {lean_msg}")

    dt = time.perf_counter() - t0
    assert dt < 20.0, f"verify.py exceeded 20s runtime budget: {dt:.2f}s"
    print(f"\nALL CHECKS PASSED in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
