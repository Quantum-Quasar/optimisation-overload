"""Unit, numerical-parity, novel-algorithm, and falsification tests for quantized-comm-collectives."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from collectives import (
    HREFAllReduceState,
    exact_allreduce_mean,
    hier_direct_quant_allreduce_mean,
    hop_requant_ring_allreduce_mean,
    run_ef_convergence_experiment,
    simulate_moe_all_to_all,
)
from quantizers import (
    block_fwht_inverse,
    block_fwht_rotate,
    compute_metrics,
    generate_distribution,
    get_hadamard_matrix,
)
from topology import (
    hierarchical_2d_allreduce_time_us,
    theoretical_crossover_bytes,
)


def test_hadamard_exact_orthonormality_and_invertibility() -> None:
    """Verify H_B^T H_B = I_B and block FWHT exact invertibility to < 1e-13 FP64."""
    for b in (32, 64):
        h = get_hadamard_matrix(b)
        err_ortho = np.max(np.abs(h.T @ h - np.eye(b)))
        assert err_ortho < 1e-13, f"Hadamard orthogonality error {err_ortho}"

        rng = np.random.default_rng(7)
        x = rng.standard_normal(512)
        y = block_fwht_rotate(x, block_size=b, seed=42)
        x_rec = block_fwht_inverse(y, block_size=b, seed=42)
        assert np.max(np.abs(x_rec - x)) < 1e-13


def test_error_feedback_exact_telescoping_conservation() -> None:
    """Verify exact EF sum conservation: sum_t g_hat_t + sum_n(e_n^T)/P == sum_t g_t (<1e-12)."""
    p, dim, steps = 32, 512, 30
    state = HREFAllReduceState(
        n_nodes=p // 8, dim=dim, fmt="int4", block_size=64,
        gpus_per_node=8, use_error_feedback=True, use_hadamard=True, seed=99,
    )
    sum_true = np.zeros(dim, dtype=np.float64)
    sum_quant = np.zeros(dim, dtype=np.float64)
    for t in range(steps):
        grads = generate_distribution("heavy_tailed_12sigma", (p, dim), seed=200 + t)
        q_mean, _ = state.allreduce_mean(grads)
        sum_true += grads.mean(axis=0)
        sum_quant += q_mean

    residual_term = state.residuals.sum(axis=0) / float(p)
    max_err = float(np.max(np.abs((sum_quant + residual_term) - sum_true)))
    assert max_err < 1e-12, f"EF conservation violated: max_err={max_err}"


def test_hr_ef_allreduce_beats_unrotated_and_hop_ring_on_12sigma_outliers() -> None:
    """Verify HR-EF-AllReduce achieves O(1) quant rounds and 4x-12x+ lower MSE on +/-12 sigma outliers."""
    for p in (32, 64, 256):
        tensors = generate_distribution("heavy_tailed_12sigma", (p, 2048), seed=100 + p)
        ref = exact_allreduce_mean(tensors)

        hop_est, hop_rounds = hop_requant_ring_allreduce_mean(tensors, fmt="int4", group_size=64)
        direct_est, direct_rounds, _ = hier_direct_quant_allreduce_mean(
            tensors, fmt="int4", group_size=64, gpus_per_node=8, hadamard=False, seed=42
        )
        href_est, href_rounds, href_bits = hier_direct_quant_allreduce_mean(
            tensors, fmt="int4", group_size=64, gpus_per_node=8, hadamard=True, seed=42
        )

        assert hop_rounds == p - 1
        assert direct_rounds == 1
        assert href_rounds == 1
        assert href_bits == pytest.approx(4.25)

        m_hop = compute_metrics(ref, hop_est)
        m_direct = compute_metrics(ref, direct_est)
        m_href = compute_metrics(ref, href_est)

        # Falsification 1: Hop-by-hop Ring collapses SNR at P >= 32
        assert m_hop["snr_db"] < 8.0, f"Expected hop-ring SNR collapse at P={p}, got {m_hop['snr_db']}"
        # HR-EF achieves >= 10x lower MSE than unrotated direct INT4 (~12x empirically)
        mse_gain_vs_direct = m_direct["mse"] / m_href["mse"]
        assert mse_gain_vs_direct >= 10.0, f"Expected >=10x MSE gain vs direct, got {mse_gain_vs_direct}"
        assert m_href["snr_db"] > 28.0


def test_falsification_tiny_message_latency_crossover() -> None:
    """Falsification 2: Quantized collectives suffer net slowdown on tiny messages (M <= 256 KB)."""
    for p in (32, 64, 256):
        m_star = theoretical_crossover_bytes(p, inter_bits=4.25, use_hadamard=True)
        assert m_star > 256 * 1024

        for m_bytes in (64 * 1024, 256 * 1024):
            hier_bf16 = hierarchical_2d_allreduce_time_us(p, m_bytes, inter_bits=16.0)
            href_int4 = hierarchical_2d_allreduce_time_us(
                p, m_bytes, inter_bits=4.25, use_hadamard=True, use_nvshmem=True
            )
            assert href_int4["total_us"] > hier_bf16["total_us"], (
                f"Expected net slowdown at P={p}, M={m_bytes}: "
                f"HREF={href_int4['total_us']} vs HierBF16={hier_bf16['total_us']}"
            )

        # Conversely, at large M = 32 MB and 256 MB, HR-EF-AllReduce strictly wins + cuts IB ~3.76x
        for m_bytes in (32 * 1024 * 1024, 256 * 1024 * 1024):
            hier_bf16 = hierarchical_2d_allreduce_time_us(p, m_bytes, inter_bits=16.0)
            href_int4 = hierarchical_2d_allreduce_time_us(
                p, m_bytes, inter_bits=4.25, use_hadamard=True, use_nvshmem=True
            )
            assert href_int4["total_us"] < hier_bf16["total_us"]
            ib_ratio = hier_bf16["ib_bytes_per_rank"] / href_int4["ib_bytes_per_rank"]
            assert ib_ratio == pytest.approx(16.0 / 4.25, rel=1e-6)


def test_ring_vs_sharp_exact_volume_ratio() -> None:
    """Verify exact Ring vs SHARP inter-node volume ratio 2(N-1)/N vs 1."""
    for p in (32, 64, 256):
        n_nodes = p // 8
        m_bytes = 32 * 1024 * 1024
        hier_rhd = hierarchical_2d_allreduce_time_us(p, m_bytes, inter_bits=16.0, use_sharp=False)
        sharp = hierarchical_2d_allreduce_time_us(p, m_bytes, inter_bits=16.0, use_sharp=True)
        expected_ratio = 2.0 * (n_nodes - 1) / float(n_nodes)
        actual_ratio = hier_rhd["ib_bytes_per_rank"] / sharp["ib_bytes_per_rank"]
        assert actual_ratio == pytest.approx(expected_ratio, rel=1e-12)


def test_falsification_no_ef_stalls_while_hr_ef_converges() -> None:
    """Falsification 4: No-EF quantized AllReduce stalls on small gradients under +/-12 sigma outliers."""
    res = run_ef_convergence_experiment(p=32, dim=1024, steps=40, lr=0.05, fmt="int4", seed=123)
    init_loss = res["init_loss"]["loss"]
    fp64_loss = res["fp64_exact"]["loss"]
    href_loss = res["hr_ef_int4"]["loss"]
    noef_loss = res["no_ef_int4"]["loss"]

    assert res["hr_ef_int4"]["conservation_max_err"] < 1e-12
    # HR-EF matches FP64 within 1%
    assert href_loss < fp64_loss * 1.01
    # No-EF stalls, retaining > 95% of initial loss!
    assert noef_loss > 0.95 * init_loss
    assert noef_loss > 40.0 * href_loss


def test_asym_q_a2a_dominates_symmetric_int4_and_reversed_asym() -> None:
    """Novel Algorithm 2 & Falsification 3: Asym-Q-A2A beats INT4-Sym and Reversed-Asym on MoE."""
    res = simulate_moe_all_to_all(n_tokens=512, d_model=512, n_experts=8, top_k=2, seed=77)
    sym_int4 = res["INT4-Sym-A2A"]
    rev_asym = res["Reversed-Asym (BF16 + INT4)"]
    asym_bf16 = res["Asym-Q-A2A (INT4-Had + BF16)"]
    asym_outlier = res["Asym-Q-A2A-Outlier (INT4-Had + FP8-E5M2+1%BF16)"]
    asym_fp8 = res["Asym-Q-A2A-FP8 (FP8-E4M3-Had + BF16)"]
    sym_fp8_tensor = res["FP8-E4M3-Tensor-Sym-A2A"]

    # Falsification 3: Symmetric INT4 collapses bulk SNR (< 10 dB)
    assert sym_int4["bulk_snr_db"] < 10.0
    # Asym-Q-A2A (INT4-Had + BF16) beats Reversed-Asym at identical total bit budget
    assert asym_bf16["total_bits"] == pytest.approx(rev_asym["total_bits"])
    assert asym_bf16["snr_db"] > rev_asym["snr_db"] + 2.0
    assert asym_bf16["bulk_snr_db"] > rev_asym["bulk_snr_db"] + 6.0
    # Asym-Q-A2A-Outlier cuts comm > 2.5x while beating INT4-Sym by > 7 dB bulk SNR
    assert asym_outlier["comm_reduction_vs_bf16"] > 2.5
    assert asym_outlier["bulk_snr_db"] > sym_int4["bulk_snr_db"] + 7.0
    # Asym-Q-A2A-FP8 beats FP8-E4M3-Tensor-Sym by > 4 dB
    assert asym_fp8["snr_db"] > sym_fp8_tensor["snr_db"] + 4.0
