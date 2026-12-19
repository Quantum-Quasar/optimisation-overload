"""Thorough pytest test suite for EF4-GradComp (gradient-compression-error-feedback-fp4)."""

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import sim


def test_fp4_blockwise_levels_and_zero_preservation():
    x = np.zeros(64, dtype=np.float64)
    q = sim.quantize_fp4_blockwise(x, block_size=32)
    assert np.all(q == 0.0)

    rng = np.random.default_rng(0)
    y = rng.standard_normal(100) * 3.0  # Non-multiple of 32 tests padding/unpadding
    qy = sim.quantize_fp4_blockwise(y, block_size=32)
    assert qy.shape == y.shape
    rel_err = np.linalg.norm(qy - y) / np.linalg.norm(y)
    assert rel_err < 0.25


def test_error_feedback_exact_telescoping_conservation():
    rng = np.random.default_rng(11)
    p, d, steps = 4, 128, 50
    residuals = np.zeros((p, d), dtype=np.float64)
    sum_true = np.zeros(d, dtype=np.float64)
    sum_tx = np.zeros(d, dtype=np.float64)

    for _ in range(steps):
        grads = rng.standard_normal((p, d)) * 2.0
        avg_q, residuals = sim._compress_and_allreduce(grads, residuals, "ef4_gradcomp", block_size=32)
        sum_true += np.mean(grads, axis=0)
        sum_tx += avg_q

    mean_res = np.mean(residuals, axis=0)
    max_err = float(np.max(np.abs((sum_tx + mean_res) - sum_true)))
    assert max_err < 1e-12


def test_contraction_factor_blockwise_fp4():
    rng = np.random.default_rng(21)
    x = rng.standard_normal(512)
    q = sim.quantize_fp4_blockwise(x, block_size=32)
    res_sq = float(np.sum((x - q) ** 2))
    orig_sq = float(np.sum(x ** 2))
    # Empirical contraction factor (1 - delta) << 0.1 for Gaussian vectors
    assert res_sq / orig_sq < 0.10


def test_bandwidth_and_ring_allreduce_savings():
    s_bf16 = sim.ring_allreduce_comm_stats(7_000_000, 8, 100, "bf16_allreduce", block_size=32)
    s_ef4_32 = sim.ring_allreduce_comm_stats(7_000_000, 8, 100, "ef4_gradcomp", block_size=32)
    s_ef4_128 = sim.ring_allreduce_comm_stats(7_000_000, 8, 100, "ef4_gradcomp", block_size=128)

    assert s_bf16["bits_per_param"] == 16.0
    assert s_ef4_32["bits_per_param"] == 4.25
    assert abs(s_ef4_32["compression_vs_bf16"] - (16.0 / 4.25)) < 1e-9
    assert s_ef4_128["compression_vs_bf16"] > 3.93
    assert s_ef4_32["total_comm_mb_per_worker"] * 3.76 < s_bf16["total_comm_mb_per_worker"]


def test_ill_conditioned_quadratic_convergence_parity():
    res = sim.run_ill_conditioned_quadratic()
    assert res["ef4_gradcomp"].loss_ratio_vs_bf16 < 1.01
    assert res["ef4_gradcomp"].conservation_max_err < 1e-9
    assert res["naive_fp4_no_ef"].loss_ratio_vs_bf16 > 10.0
    assert res["topk_sparsification"].loss_ratio_vs_bf16 > 10.0


def test_mlp_distributed_convergence_parity():
    res = sim.run_mlp_training()
    assert abs(res["ef4_gradcomp"].loss_gap_vs_bf16) < 0.005
    assert res["ef4_gradcomp"].conservation_max_err < 1e-12
    assert res["ef4_gradcomp"].final_loss < res["naive_fp4_no_ef"].final_loss
    assert res["ef4_gradcomp"].final_accuracy > res["naive_fp4_no_ef"].final_accuracy
    assert res["ef4_gradcomp"].final_accuracy > res["topk_sparsification"].final_accuracy


def test_blockwise_vs_tensorwise_variance_reduction():
    diag = sim.run_graveyard_diagnostics()
    assert diag["tensorwise_zeroed_frac"] >= 0.99
    assert diag["blockwise_non_outlier_rel_err"] < 0.25
    assert diag["sr_vs_ef4_err_ratio"] > 15.0


def test_deterministic_reproducibility():
    r1 = sim.run_ill_conditioned_quadratic(steps=100, seed=99)
    r2 = sim.run_ill_conditioned_quadratic(steps=100, seed=99)
    for m in sim.METHODS:
        assert r1[m].final_loss == r2[m].final_loss
        assert r1[m].conservation_max_err == r2[m].conservation_max_err
