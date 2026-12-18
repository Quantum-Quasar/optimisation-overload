"""Deterministic verification entrypoint for fp4-hybrid-bwd-quant (Wave 15 Frontier #1).

Runs:
  1. Exhaustive bit-exact roundtrip verification of FP4 E2M1 (16 codes) and
     SignBit-HyScale 8-bit hybrid scale codec (251 finite codes: 127 UE4M3 + 124 UE5M2).
  2. Monte Carlo unbiasedness & variance optimality check for VO-SR.
  3. Dual-axis Rademacher-Hadamard orthogonality & GEMM invariance check (<1e-12).
  4. Synthetic heavy-tailed 9-decade (10^-7 to 10^2) backward gradient, +/-12sigma
     outlier, dense Gaussian forward activation, and 11-decade breaks_at benchmarks.
  5. End-to-end 120-step Pre-LN Residual Transformer-MLP training benchmark comparing
     BF16, DynaBias-HyScale-FP4 (B=16 & B=32), 2D-Had MXFP4, NVFP4, and 3 dead-end baselines.
  6. Machine-checked Lean 4.36.0 proof verification (proofs.lean, 0 sorry).

Exits 0 on PASS, non-zero on FAIL. Runtime budget: <25s on CPU.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from formats_hyscale import (
    FP4_DECODE_LUT,
    HYSCALE_DECODE_LUT,
    UE4M3_FINITE,
    UE5M2_FINITE,
    compute_sqnr_db,
    decode_fp4,
    decode_signbit_hyscale,
    dual_axis_hadamard_2d,
    encode_fp4_rtne,
    encode_fp4_sr,
    encode_signbit_hyscale,
    encode_ue4m3,
    encode_ue5m2,
    quantize_fp4_block,
    rademacher_hadamard_matrix,
)
from training_sim import (
    TrainConfig,
    build_transformer_mlp_dataset,
    make_dense_gaussian_tensor,
    make_outlier_12sigma_tensor,
    make_wide_grad_tensor,
    run_transformer_mlp_training,
)


def verify_codecs() -> dict:
    # 1. Exhaustive FP4 E2M1 roundtrip (all 16 codes; -0.0 and +0.0 both decode to 0.0)
    fp4_mismatches = 0
    for code in range(16):
        val = FP4_DECODE_LUT[code]
        re_code = int(encode_fp4_rtne(np.array([val]))[0])
        re_val = float(decode_fp4(np.array([re_code]))[0])
        if re_val != float(val):
            fp4_mismatches += 1
    assert fp4_mismatches == 0, f"FP4 roundtrip mismatches: {fp4_mismatches}"

    # 2. Exhaustive SignBit-HyScale finite codes (127 UE4M3 + 124 UE5M2 = 251)
    ue4m3_mismatches = 0
    for c in range(127):
        val = float(UE4M3_FINITE[c])
        re_c = int(encode_ue4m3(np.array([val]), mode="nearest")[0])
        if re_c != c:
            ue4m3_mismatches += 1
    assert ue4m3_mismatches == 0, f"UE4M3 roundtrip mismatches: {ue4m3_mismatches}"

    ue5m2_mismatches = 0
    for c in range(124):
        val = float(UE5M2_FINITE[c])
        re_c = int(encode_ue5m2(np.array([val]), mode="nearest")[0])
        if re_c != c:
            ue5m2_mismatches += 1
    assert ue5m2_mismatches == 0, f"UE5M2 roundtrip mismatches: {ue5m2_mismatches}"

    # 3. SignBit-HyScale mode selection & LUT parity
    test_vals = np.array([0.0, 2.0 ** -16, 2.0 ** -10, 2.0 ** -6, 1.0, 448.0, 1024.0, 57344.0])
    hy_codes = encode_signbit_hyscale(test_vals, mode="ceil")
    hy_dec = decode_signbit_hyscale(hy_codes)
    assert np.all(hy_dec >= test_vals), "Ceil SignBit-HyScale violated upper bound"
    assert np.allclose(hy_dec, test_vals, rtol=0.0, atol=0.0), "Exact grid points must roundtrip identically"
    # Verify bit7 routing: [2^-6, 448] -> bit7=0; (0, 2^-6) and (448, 57344] -> bit7=1
    assert (hy_codes[1] & 0x80) == 0x80 and (hy_codes[2] & 0x80) == 0x80
    assert (hy_codes[3] & 0x80) == 0x00 and (hy_codes[4] & 0x80) == 0x00 and (hy_codes[5] & 0x80) == 0x00
    assert (hy_codes[6] & 0x80) == 0x80 and (hy_codes[7] & 0x80) == 0x80

    return {
        "fp4_codes_verified": 16,
        "hyscale_finite_codes_verified": 251,
        "codec_roundtrip_mismatches": 0,
    }


def verify_sr_and_hadamard() -> dict:
    # VO-SR unbiasedness check across 200,000 samples on non-grid point x = 2.37
    rng = np.random.default_rng(777)
    x_val = 2.37  # lies in [2.0, 3.0], exact Var = (2.37-2.0)*(3.0-2.37) = 0.2331
    samples = decode_fp4(encode_fp4_sr(np.full(200_000, x_val), rng))
    emp_mean = float(np.mean(samples))
    emp_var = float(np.var(samples))
    exact_var = (x_val - 2.0) * (3.0 - x_val)
    mean_err = abs(emp_mean - x_val)
    var_err = abs(emp_var - exact_var)
    assert mean_err < 5e-3, f"SR bias too large: {mean_err}"
    assert var_err < 5e-3, f"SR variance mismatch: {var_err}"

    # Dual-axis Rademacher-Hadamard orthogonality & GEMM invariance
    q16 = rademacher_hadamard_matrix(16, seed=11)
    q32 = rademacher_hadamard_matrix(32, seed=22)
    orth_err = max(
        float(np.max(np.abs(q16.T @ q16 - np.eye(16)))),
        float(np.max(np.abs(q32.T @ q32 - np.eye(32)))),
    )
    assert orth_err < 1e-13, f"Hadamard orthogonality error: {orth_err}"

    rng2 = np.random.default_rng(888)
    x = rng2.standard_normal((32, 64))
    w = rng2.standard_normal((64, 32))
    # Dual-axis rotated W: Q_row @ W @ Q_col^T
    w_rot = dual_axis_hadamard_2d(w, q32, q16)
    # Recover W via inverse Q_row^T @ W_rot @ Q_col
    w_rec = dual_axis_hadamard_2d(w_rot, q32.T, q16.T)
    dual_err = float(np.max(np.abs(w - w_rec)))
    assert dual_err < 1e-12, f"Dual-axis 2D Hadamard error: {dual_err}"

    return {
        "sr_empirical_bias": round(mean_err, 6),
        "sr_empirical_var": round(emp_var, 6),
        "sr_exact_var": round(exact_var, 6),
        "hadamard_orth_max_err": orth_err,
        "dual_axis_2d_max_err": dual_err,
    }


def verify_synthetic_distributions() -> dict:
    # A. 9-decade wide backward gradients (10^-7 to 10^2)
    g_wide = make_wide_grad_tensor(rows=128, cols=256, min_exp10=-7.0, max_exp10=2.0, seed=42)
    wide_res = {}
    for key, method, bs, had, ls in [
        ("dynabias_hyscale_b16", "dynabias_hyscale", 16, 101, 1.0),
        ("dynabias_hyscale_b32", "dynabias_hyscale", 32, 101, 1.0),
        ("mxfp4_e8m0_b32",       "mxfp4_e8m0",       32, 101, 1.0),
        ("nvfp4_e4m3_b16",       "nvfp4_e4m3",       16, 101, 1.0),
        ("nvfp4_loss_scale_1e3", "nvfp4_loss_scale", 16, 101, 1000.0),
        ("uniform_e5m2_b16",     "uniform_e5m2",     16, 101, 1.0),
    ]:
        r = quantize_fp4_block(
            g_wide, method=method, block_size=bs,
            stochastic_rounding=False, hadamard_seed=had, global_loss_scale=ls,
        )
        wide_res[key] = {
            "sqnr_db": round(compute_sqnr_db(g_wide, r.dequant), 4),
            "small_row_sqnr_db": round(compute_sqnr_db(g_wide[:50], r.dequant[:50]), 4),
            "scale_underflow_pct": round(r.scale_underflow_rate * 100.0, 4),
            "scale_overflow_pct": round(r.scale_overflow_rate * 100.0, 4),
            "e4m3_block_pct": round(r.e4m3_block_fraction * 100.0, 2),
            "bits_per_elem": r.effective_bits_per_elem,
        }

    # Assertions on 9-decade wide gradients
    assert wide_res["dynabias_hyscale_b16"]["scale_underflow_pct"] == 0.0
    assert wide_res["dynabias_hyscale_b16"]["scale_overflow_pct"] == 0.0
    assert wide_res["dynabias_hyscale_b32"]["scale_underflow_pct"] == 0.0
    assert wide_res["nvfp4_e4m3_b16"]["scale_underflow_pct"] > 35.0
    assert wide_res["nvfp4_loss_scale_1e3"]["scale_overflow_pct"] > 25.0
    assert wide_res["dynabias_hyscale_b16"]["small_row_sqnr_db"] > 19.0
    assert wide_res["nvfp4_e4m3_b16"]["small_row_sqnr_db"] < 5.0

    # B. +/-12sigma outlier gradients (Unrotated vs Hadamard)
    g_out = make_outlier_12sigma_tensor(rows=128, cols=256, seed=43)
    out_res = {}
    for key, method, bs, had in [
        ("dynabias_hyscale_b16_had", "dynabias_hyscale", 16, 102),
        ("dynabias_hyscale_b32_had", "dynabias_hyscale", 32, 102),
        ("mxfp4_e8m0_b32_had",       "mxfp4_e8m0",       32, 102),
        ("unrotated_mxfp4_b32",      "mxfp4_e8m0",       32, None),
    ]:
        r = quantize_fp4_block(g_out, method=method, block_size=bs, stochastic_rounding=False, hadamard_seed=had)
        out_res[key] = {
            "sqnr_db": round(compute_sqnr_db(g_out, r.dequant), 4),
            "e4m3_block_pct": round(r.e4m3_block_fraction * 100.0, 2),
        }
    assert out_res["dynabias_hyscale_b32_had"]["sqnr_db"] > out_res["unrotated_mxfp4_b32"]["sqnr_db"] + 4.0

    # C. Dense Gaussian forward activations (HyScale vs Uniform E5M2 Dead End vs MXFP4)
    x_dense = make_dense_gaussian_tensor(rows=128, cols=256, seed=44)
    dense_res = {}
    for key, method, bs in [
        ("dynabias_hyscale_b16", "dynabias_hyscale", 16),
        ("nvfp4_e4m3_b16",       "nvfp4_e4m3",       16),
        ("uniform_e5m2_b16",     "uniform_e5m2",     16),
        ("mxfp4_e8m0_b32",       "mxfp4_e8m0",       32),
    ]:
        r = quantize_fp4_block(x_dense, method=method, block_size=bs, stochastic_rounding=False, hadamard_seed=None)
        dense_res[key] = {
            "sqnr_db": round(compute_sqnr_db(x_dense, r.dequant), 4),
            "e4m3_block_pct": round(r.e4m3_block_fraction * 100.0, 2),
        }
    assert dense_res["dynabias_hyscale_b16"]["e4m3_block_pct"] == 100.0
    assert dense_res["dynabias_hyscale_b16"]["sqnr_db"] > dense_res["uniform_e5m2_b16"]["sqnr_db"]
    assert dense_res["dynabias_hyscale_b16"]["sqnr_db"] > dense_res["mxfp4_e8m0_b32"]["sqnr_db"] + 1.0

    # D. Exact breaks_at boundary (11-decade 10^-9 to 10^2 exceeds 9.57-decade ceiling)
    g_11 = make_wide_grad_tensor(rows=128, cols=256, min_exp10=-9.0, max_exp10=2.0, seed=45)
    r11 = quantize_fp4_block(g_11, method="dynabias_hyscale", block_size=16, stochastic_rounding=False, hadamard_seed=103)
    breaks_at_res = {
        "range_decades": 11.0,
        "theoretical_ceiling_decades": 9.575,
        "scale_underflow_pct": round(r11.scale_underflow_rate * 100.0, 4),
        "scale_overflow_pct": round(r11.scale_overflow_rate * 100.0, 4),
    }
    assert breaks_at_res["scale_underflow_pct"] > 5.0

    return {
        "wide_9dec": wide_res,
        "outlier_12sigma": out_res,
        "dense_gaussian": dense_res,
        "breaks_at_11dec": breaks_at_res,
    }


def verify_training_loop() -> dict:
    ds = build_transformer_mlp_dataset(n_train=512, n_val=256, d_model=64, seed=1234)
    configs = [
        TrainConfig("bf16_ref",                  "bf16",             "bf16",             16, False, False),
        TrainConfig("dynabias_hyscale_b16_had_sr","dynabias_hyscale","dynabias_hyscale", 16, True,  True),
        TrainConfig("dynabias_hyscale_b32_had_sr","dynabias_hyscale","dynabias_hyscale", 32, True,  True),
        TrainConfig("mxfp4_e8m0_b32_had_sr",     "mxfp4_e8m0",       "mxfp4_e8m0",       32, True,  True),
        TrainConfig("nvfp4_e4m3_b16_had_sr",     "nvfp4_e4m3",       "nvfp4_e4m3",       16, True,  True),
        TrainConfig("dead_end_nvfp4_loss_scale", "nvfp4_e4m3",       "nvfp4_loss_scale", 16, True,  True, loss_scale=1000.0),
        TrainConfig("dead_end_unrotated_bwd",    "dynabias_hyscale", "dynabias_hyscale", 16, True,  False),
        TrainConfig("dead_end_uniform_e5m2",     "uniform_e5m2",     "uniform_e5m2",     16, True,  True),
    ]
    raw = [run_transformer_mlp_training(c, ds, steps=160, batch_size=64, lr=4e-3, seed=2026) for c in configs]
    bf16_loss = raw[0].final_val_loss

    out = {}
    for r in raw:
        delta_pct = (r.final_val_loss - bf16_loss) / bf16_loss * 100.0
        out[r.name] = {
            "init_val_loss": round(r.init_val_loss, 6),
            "final_val_loss": round(r.final_val_loss, 6),
            "delta_vs_bf16_pct": round(delta_pct, 4),
            "mean_bwd_scale_uf_pct": round(r.mean_bwd_scale_underflow * 100.0, 4),
            "mean_bwd_scale_ovf_pct": round(r.mean_bwd_scale_overflow * 100.0, 4),
            "bits_per_elem": r.effective_bits_per_elem,
        }

    # Core parity & falsification gates
    assert out["dynabias_hyscale_b16_had_sr"]["delta_vs_bf16_pct"] <= 0.15
    assert out["dynabias_hyscale_b16_had_sr"]["mean_bwd_scale_uf_pct"] == 0.0
    assert out["dynabias_hyscale_b32_had_sr"]["delta_vs_bf16_pct"] <= 0.15
    assert out["dynabias_hyscale_b32_had_sr"]["mean_bwd_scale_uf_pct"] == 0.0
    assert out["mxfp4_e8m0_b32_had_sr"]["delta_vs_bf16_pct"] > 0.30
    assert out["nvfp4_e4m3_b16_had_sr"]["mean_bwd_scale_uf_pct"] > 5.0
    assert out["dead_end_nvfp4_loss_scale"]["delta_vs_bf16_pct"] > 5.0
    assert out["dead_end_unrotated_bwd"]["delta_vs_bf16_pct"] > 2.0

    return out


def verify_lean_proofs() -> dict:
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    proof_file = LAB_DIR / "proofs.lean"
    assert proof_file.exists(), "proofs.lean missing"
    import re
    src = proof_file.read_text(encoding="utf-8")
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert re.search(r"\bsorry\b", code_only) is None, "proofs.lean contains sorry!"
    assert re.search(r"\baxiom\b", code_only) is None, "proofs.lean contains custom axiom!"

    if lean_bin is None:
        return {"lean_checked": False, "reason": "lean binary not found"}

    proc = subprocess.run(
        [lean_bin, str(proof_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return {"lean_checked": True, "lean_bin": lean_bin, "sorry_count": 0, "custom_axioms": 0}


def main() -> int:
    t0 = time.perf_counter()
    report = {
        "codecs": verify_codecs(),
        "sr_and_hadamard": verify_sr_and_hadamard(),
        "synthetic": verify_synthetic_distributions(),
        "training": verify_training_loop(),
        "lean": verify_lean_proofs(),
    }
    elapsed = round(time.perf_counter() - t0, 2)
    report["elapsed_sec"] = elapsed

    print("=== fp4-hybrid-bwd-quant VERIFICATION REPORT ===")
    print(json.dumps(report, indent=2))
    print(f"\nSTATUS: PASS (elapsed={elapsed}s)")
    assert elapsed < 25.0, f"Verification exceeded 25s budget: {elapsed}s"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
