"""Deterministic verification contract for neural-pde-operator-lab (<20s, exits 0).

Verifies all five pillars of the Neural PDE Operator Lab:
  1. Spectral Aliasing & Zero-Shot Super-Resolution (1D Burgers, N=64 -> 512)
  2. Sharp Shock Gibbs Ringing & Spectral+Local Hybrid Cure (1D Burgers shock)
  3. 2D/3D Factorized F-FNO & Tucker-FNO Memory Blowup & Accuracy Retention
  4. 2D High-Contrast Darcy Elliptic PDE (Multigrid V-Cycle & Hybrid PCG)
  5. H100-SXM5 & B200-SXM Hardware Roofline & Exact Crossover Points
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments import run_all_experiments


def main() -> None:
    res = run_all_experiments()
    elapsed = res["elapsed_seconds"]

    # --- 1. Activation Aliasing & Zero-Shot Super-Resolution ---
    e1 = res["exp1_aliasing_superres"]
    gelu_al = e1["activation_aliasing"]["gelu"]
    relu_al = e1["activation_aliasing"]["relu"]
    sq_al = e1["activation_aliasing"]["square"]

    assert gelu_al["naive_aliasing_rel_l2"] > 0.03, "Expected >3% naive GeLU aliasing"
    assert gelu_al["aliasing_reduction_x"] > 80.0, "Expected >80x GeLU aliasing cut via 2/3 dealiasing"
    assert relu_al["aliasing_reduction_x"] > 5.0, "Expected >5x ReLU aliasing cut"
    assert sq_al["naive_aliasing_rel_l2"] > 0.04, "Expected >4% naive quadratic aliasing above N/3"
    assert sq_al["dealiased_rel_l2"] < 1e-12, "Expected machine-zero quadratic aliasing with 2/3 rule"

    assert e1["superres_dealiased_rel_l2"]["512"] < e1["superres_vanilla_rel_l2"]["512"]
    assert e1["dealiased_gain_at_512_pct"] > 8.0
    assert abs(e1["dealiased_drift_64_to_512"]) < abs(e1["vanilla_drift_64_to_512"])

    # --- 2. Burgers Shock Formation & Gibbs Ringing ---
    e2 = res["exp2_burgers_shock_gibbs"]
    assert e2["spectral_truncation_floor_rel_l2"] > 0.15
    assert e2["spectral_truncation_floor_gibbs_linf"] > 0.45
    assert e2["hybrid_fno_local_rel_l2"] < e2["vanilla_fno_rel_l2"]
    assert e2["hybrid_fno_local_gibbs_linf"] < e2["vanilla_fno_gibbs_linf"]
    assert e2["l2_error_reduction_x"] > 1.35
    assert e2["gibbs_linf_reduction_x"] > 1.45

    # --- 3. 2D/3D Spectral Weight Factorization & 3D Memory Blowup ---
    e3 = res["exp3_factorization_3d"]
    fp3d_256 = e3["weight_footprints"]["3d_c256_k16_l8"]
    fp3d_128 = e3["weight_footprints"]["3d_c128_k16_l4"]
    assert fp3d_256["full_train_state_gb_fp32"] == 256.0, "3D C=256 k=16 L=8 must hit 256 GB train state"
    assert fp3d_128["ffno_compression_x"] > 340.0
    assert fp3d_128["tucker_compression_x"] > 990.0

    ns = e3["navier_stokes_2d_retention"]
    assert ns["full_fno_2d"]["rel_l2_error"] < 0.08
    assert ns["factorized_ffno_2d"]["compression_x"] == 10.0
    assert ns["factorized_ffno_2d"]["rel_l2_error"] < 0.09
    assert ns["tucker_fno_r25"]["compression_x"] > 50.0

    # --- 4. 2D High-Contrast Darcy Elliptic PDE ---
    e4 = res["exp4_darcy_multigrid"]["darcy_2d_scaling"]
    assert e4["256"]["standalone_spectral"]["rel_l2_error"] > 0.20
    assert e4["128"]["cg_unpreconditioned"]["iterations"] > 900
    assert e4["256"]["cg_unpreconditioned"]["converged"] is False
    assert e4["256"]["pcg_spectral_only"]["converged"] is False
    assert e4["256"]["pcg_hybrid_spectral_local"]["converged"] is True
    assert e4["256"]["pcg_multigrid_vcycle"]["converged"] is True
    assert e4["256"]["pcg_multigrid_vcycle"]["iterations"] <= 32
    assert e4["256"]["pcg_multigrid_vcycle"]["rel_l2_error_vs_exact"] < 1e-9

    # --- 5. H100 & B200 Hardware Roofline & Crossovers ---
    e5 = res["exp5_roofline"]
    cx = e5["crossovers"]
    assert abs(cx["h100_fp16_ridge_point"] - 295.2238805970149) < 1e-6
    assert abs(cx["b200_fp16_ridge_point"] - 281.25) < 1e-6
    assert e5["fno_3d_h100_c32_n128"]["regime"] == "HBM_BOUND"
    assert e5["fno_3d_h100_c32_n128"]["compute_utilization_pct"] < 3.0
    assert e5["fno_3d_h100_c32_n128"]["fft_byte_share_pct"] > 80.0
    assert cx["h100_2d_n256_fp16_c_star_compute_bound"] == 3936
    assert cx["h100_2d_n256_fp32_c_star_compute_bound"] == 368
    assert cx["b200_2d_n256_fp32_c_star_compute_bound"] == 192
    assert cx["h100_2d_c32_fp16_n_star_fno_slower_than_conv3x3"] == 32

    assert elapsed < 20.0, f"Verification exceeded 20s budget: {elapsed:.2f}s"

    print("=== neural-pde-operator-lab VERIFICATION PASS ===")
    print(f"Runtime: {elapsed:.2f}s (<20s budget)")
    print(
        f"[Exp 1] Aliasing (N=64, k_max=24): GeLU {gelu_al['naive_aliasing_rel_l2']:.4f} -> "
        f"{gelu_al['dealiased_rel_l2']:.5f} ({gelu_al['aliasing_reduction_x']:.1f}x cut) | "
        f"u^2 {sq_al['naive_aliasing_rel_l2']:.4f} -> {sq_al['dealiased_rel_l2']:.1e} | "
        f"Zero-shot N=512 err: Vanilla {e1['superres_vanilla_rel_l2']['512']:.4f} vs "
        f"Dealiased {e1['superres_dealiased_rel_l2']['512']:.4f} (-{e1['dealiased_gain_at_512_pct']:.1f}%)"
    )
    print(
        f"[Exp 2] Burgers Shock (N=128, k_max=10): Spectral floor L2={e2['spectral_truncation_floor_rel_l2']:.4f} "
        f"Linf={e2['spectral_truncation_floor_gibbs_linf']:.4f} | "
        f"Vanilla FNO L2={e2['vanilla_fno_rel_l2']:.4f} Linf={e2['vanilla_fno_gibbs_linf']:.4f} -> "
        f"Hybrid+Local L2={e2['hybrid_fno_local_rel_l2']:.4f} ({e2['l2_error_reduction_x']:.2f}x) "
        f"Linf={e2['hybrid_fno_local_gibbs_linf']:.4f} ({e2['gibbs_linf_reduction_x']:.2f}x)"
    )
    print(
        f"[Exp 3] 3D Blowup (C=256, k=16, L=8): Full={fp3d_256['full_train_state_gb_fp32']:.0f} GB train state "
        f"vs F-FNO {fp3d_256['ffno_weights_mb_fp32']:.0f} MB ({fp3d_256['ffno_compression_x']:.1f}x) "
        f"& Tucker {fp3d_256['tucker_weights_mb_fp32']:.1f} MB ({fp3d_256['tucker_compression_x']:.1f}x) | "
        f"2D NS: Full={ns['full_fno_2d']['rel_l2_error']:.4f}, F-FNO={ns['factorized_ffno_2d']['rel_l2_error']:.4f} (10x)"
    )
    print(
        f"[Exp 4] 2D High-Contrast Darcy (N=32->256): Standalone Spectral L2={e4['256']['standalone_spectral']['rel_l2_error']:.3f} | "
        f"CG iters={e4['32']['cg_unpreconditioned']['iterations']}/{e4['64']['cg_unpreconditioned']['iterations']}/"
        f"{e4['128']['cg_unpreconditioned']['iterations']}/>200(DNC) | "
        f"Hybrid PCG={e4['32']['pcg_hybrid_spectral_local']['iterations']}/{e4['64']['pcg_hybrid_spectral_local']['iterations']}/"
        f"{e4['128']['pcg_hybrid_spectral_local']['iterations']}/{e4['256']['pcg_hybrid_spectral_local']['iterations']} | "
        f"MG V-Cycle PCG={e4['32']['pcg_multigrid_vcycle']['iterations']}/{e4['64']['pcg_multigrid_vcycle']['iterations']}/"
        f"{e4['128']['pcg_multigrid_vcycle']['iterations']}/{e4['256']['pcg_multigrid_vcycle']['iterations']} (exact 1e-8)"
    )
    print(
        f"[Exp 5] Roofline: 3D FNO (C=32, N=128) H100 OI={e5['fno_3d_h100_c32_n128']['operational_intensity']:.2f} FLOP/B "
        f"({e5['fno_3d_h100_c32_n128']['compute_utilization_pct']:.2f}% peak, "
        f"{e5['fno_3d_h100_c32_n128']['fft_byte_share_pct']:.1f}% FFT bytes) | "
        f"2D N=256 Compute-Bound C*: H100 FP16={cx['h100_2d_n256_fp16_c_star_compute_bound']}, "
        f"FP32={cx['h100_2d_n256_fp32_c_star_compute_bound']}, B200 FP32={cx['b200_2d_n256_fp32_c_star_compute_bound']}"
    )


if __name__ == "__main__":
    main()
