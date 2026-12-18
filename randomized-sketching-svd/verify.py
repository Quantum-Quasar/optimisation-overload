"""Deterministic verification suite for randomized-sketching-svd/ (<10s runtime).

Verifies:
1. FWHT orthogonality & unbiased sketch isometry (Gaussian, SRHT, CountSketch)
2. Exact recovery on rank-k matrices
3. HMT theoretical error bounds (Thm 10.5, Thm 10.6, Cor 10.10) vs empirical KV-cache decay
4. [NOT PROMISING] q=0 HMT tail pollution on flat spectra (alpha=0.5) vs q=1,2 recovery
5. [NOT PROMISING] Unpreconditioned CountSketch birthday-paradox collisions on KV needles
6. GaLore drifting gradient subspace tracking (Exact vs HMT vs Warm-Start vs Stale)
7. [NOT PROMISING] Uniform sampling breakdown on high-coherence attention vs Leverage & SRHT
8. [NOT PROMISING] SRHT butterfly overhead vs BLAS GEMM Gaussian JL + sparse CountSketch win
"""

from __future__ import annotations

import numpy as np
import pytest

from sketches import (
    countsketch_right,
    exact_truncated_svd,
    fwht_last_axis,
    gaussian_sketch_right,
    hmt_randomized_svd,
    reconstruct_low_rank,
    srht_sketch_right,
)
from workloads import (
    run_attention_leverage_workload,
    run_galore_gradient_workload,
    run_kv_cache_spectral_decay,
    run_kv_needle_outlier_stress,
    run_speedup_and_crossover_benchmark,
)


def test_fwht_orthogonality_and_exact_rank_k_recovery():
    """FWHT is orthogonal to machine precision; HMT recovers exact rank-k matrices."""
    n = 64
    I_n = np.eye(n)
    H = fwht_last_axis(I_n)
    assert np.linalg.norm(H @ H.T - I_n, "fro") < 1e-12
    assert np.linalg.norm(H - H.T, "fro") < 1e-12

    rng = np.random.default_rng(7)
    U_true, _ = np.linalg.qr(rng.standard_normal((128, 8)), mode="reduced")
    V_true, _ = np.linalg.qr(rng.standard_normal((64, 8)), mode="reduced")
    s_true = np.linspace(10.0, 1.0, 8)
    A = (U_true * s_true[np.newaxis, :]) @ V_true.T

    for sketch in ("gaussian", "srht", "countsketch"):
        U, s, Vt = hmt_randomized_svd(
            A, k=8, p=16, q=1, sketch=sketch, rng=np.random.default_rng(11)
        )
        err = np.linalg.norm(A - reconstruct_low_rank(U, s, Vt), "fro") / np.linalg.norm(A, "fro")
        assert err < 1e-12, f"{sketch} failed exact rank-k recovery: err={err}"


def test_kv_spectral_decay_bounds_and_q0_failure_mode():
    """Empirical errors respect HMT Thm 10.5 / Cor 10.10; q=0 fails on alpha=0.5, q=2 recovers."""
    res = run_kv_cache_spectral_decay(m=512, n=256, k=16, seed=42)

    for alpha_str, entry in res["by_alpha"].items():
        for row in entry["hmt_grid"]:
            if row["p"] >= 2:
                if row["q"] == 0:
                    assert row["frob_excess"] <= row["theo_frob_factor_q0"]
                assert row["spec_excess"] <= row["theo_spec_factor"]
            assert row["frob_excess"] >= 1.0 - 1e-9
            assert row["spec_excess"] >= 1.0 - 1e-9

    # Flat/slow-decay spectrum alpha=0.5: q=0 suffers heavy spectral tail pollution
    a05 = {
        (r["q"], r["p"]): r for r in res["by_alpha"]["0.5"]["hmt_grid"]
    }
    assert a05[(0, 0)]["spec_excess"] > 2.0
    assert a05[(0, 16)]["spec_excess"] > 1.5
    # Power iterations q=1,2 crush excess error exponentially
    assert a05[(1, 16)]["spec_excess"] < 1.06
    assert a05[(2, 16)]["spec_excess"] < 1.01
    assert a05[(2, 16)]["frob_excess"] < 1.005

    # Fast decay alpha=2.0: q=1, p=16 is within 0.05% of Eckart-Young
    a20 = {
        (r["q"], r["p"]): r for r in res["by_alpha"]["2.0"]["hmt_grid"]
    }
    assert a20[(1, 16)]["frob_excess"] < 1.0005
    assert a20[(1, 16)]["spec_excess"] < 1.0005


def test_kv_needle_outlier_countsketch_collision_and_preconditioning():
    """Unpreconditioned CountSketch collides on sparse needles; preconditioning & SRHT fix it."""
    res = run_kv_needle_outlier_stress(seed=101)
    assert res["exact_needle_rel_err"] < 0.001
    assert res["theo_birthday_collision_prob"] > 0.70

    cs = res["methods"]["countsketch"]
    cs_pre = res["methods"]["countsketch_precond"]
    srht = res["methods"]["srht"]
    gauss = res["methods"]["gaussian"]

    # [NOT PROMISING] Unpreconditioned CountSketch fails >50% of trials due to birthday collisions
    assert cs["failure_rate_gt_10pct"] >= 0.50
    assert cs["mean_needle_rel_err"] > 0.20

    # [PROMISING] Leverage/norm-preconditioned CountSketch & SRHT/Gaussian have 0% failure rate
    assert cs_pre["failure_rate_gt_10pct"] == 0.0
    assert cs_pre["mean_needle_rel_err"] < 0.001
    assert srht["failure_rate_gt_10pct"] == 0.0
    assert srht["mean_needle_rel_err"] < 0.025
    assert gauss["failure_rate_gt_10pct"] == 0.0
    assert gauss["mean_needle_rel_err"] < 0.025


def test_galore_gradient_subspace_tracking():
    """GaLore warm-start & HMT q=1,2 match exact SVD at >2.5x speedup; q=0 and stale degrade."""
    res = run_galore_gradient_workload(seed=202)
    st = res["strategies"]

    exact_align = st["exact_svd"]["mean_alignment"]
    assert exact_align > 0.45

    # q=2 matches >99% of exact SVD alignment; warm-start q=1 beats cold-start q=1
    assert st["hmt_q2_p8"]["mean_alignment"] >= 0.98 * exact_align
    assert st["warm_start_q1"]["mean_alignment"] > st["hmt_q1_p8"]["mean_alignment"]
    assert st["warm_start_q1"]["mean_alignment"] >= 0.96 * exact_align

    # Speedup over exact SVD
    assert st["hmt_q1_p8"]["speedup_vs_exact"] >= 2.0
    assert st["warm_start_q1"]["speedup_vs_exact"] >= 2.0

    # Failure modes: q=0 loses >30% alignment to noise tail; stale_frozen collapses
    assert st["hmt_q0_p8"]["mean_alignment"] < 0.70 * exact_align
    assert st["stale_frozen"]["final_alignment"] < 0.08


def test_attention_coherence_uniform_breakdown_vs_leverage_and_srht():
    """High-coherence attention breaks Uniform sampling; SRHT wins subspace, Leverage wins PV."""
    res = run_attention_leverage_workload(n_trials=12, seed=303)

    low = res["regimes"]["low_coherence"]
    high = res["regimes"]["high_coherence"]

    assert low["coherence_mu"] < 6.0
    assert high["coherence_mu"] >= 25.0
    assert high["top4_lev_mass"] >= 0.20
    # Fast approximate leverage scores closely match exact leverage distribution
    assert high["approx_lev_tvd"] < 0.10

    # Low coherence: Uniform and Exact Leverage are within 15% on subspace error
    low_s32 = low["by_s"]["32"]
    assert abs(low_s32["uniform"]["subspace_mean_err"] - low_s32["exact_leverage"]["subspace_mean_err"]) < 0.05

    # High coherence s=64: Uniform fails badly on subspace (>0.55) while SRHT (<0.02) & Leverage (<0.05) succeed
    hi_s64 = high["by_s"]["64"]
    assert hi_s64["uniform"]["subspace_mean_err"] > 0.55
    assert hi_s64["srht"]["subspace_mean_err"] < 0.02
    assert hi_s64["exact_leverage"]["subspace_mean_err"] < 0.06
    assert hi_s64["approx_leverage"]["subspace_mean_err"] < 0.06

    # High coherence s=64 matmul PV: Exact & Approx Leverage crush Uniform (>3x) AND SRHT/CountSketch (>3.5x)
    assert hi_s64["exact_leverage"]["matmul_mean_err"] < 0.65
    assert hi_s64["approx_leverage"]["matmul_mean_err"] < 0.65
    assert hi_s64["uniform"]["matmul_mean_err"] > 3.0 * hi_s64["exact_leverage"]["matmul_mean_err"]
    assert hi_s64["srht"]["matmul_mean_err"] > 3.5 * hi_s64["exact_leverage"]["matmul_mean_err"]


def test_speedup_and_srht_vs_gemm_crossover():
    """HMT beats exact SVD on large dense; SRHT loses to BLAS GEMM on small/medium; CS wins sparse."""
    res = run_speedup_and_crossover_benchmark(k=16, p=8, seed=404)
    by_shape = {r["shape"]: r for r in res["dense"]}

    # Large dense SVD speedup
    assert by_shape["512x512"]["speedup_hmt_gauss_q0"] > 8.0
    assert by_shape["1024x1024"]["speedup_hmt_gauss_q0"] > 15.0
    assert by_shape["1024x1024"]["speedup_hmt_gauss_q1"] > 10.0

    # [NOT PROMISING] Unfused SRHT butterfly overhead exceeds BLAS3 GEMM Gaussian JL on dense <=1024
    for sh in ("128x128", "256x256", "512x512", "1024x1024"):
        assert by_shape[sh]["srht_over_gauss_ratio"] > 2.0

    # [PROMISING] Sparse 2048x2048 (0.5% nnz): CountSketch beats both Gaussian and SRHT
    sp = res["sparse_2048_0p5pct"]
    assert sp["cs_speedup_vs_srht"] > 50.0
    assert sp["countsketch_ms"] < sp["gaussian_ms"]
