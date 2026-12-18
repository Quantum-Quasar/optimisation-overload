"""Unit and numerical-parity tests for `mechanistic-pruning-circuit-distill/`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from transformer_circuits import (  # noqa: E402
    build_teacher_model,
    evaluate_model,
    generate_benchmark_dataset,
)
from pruning_algorithms import (  # noqa: E402
    _generalized_jsd_grad,
    circuitguard_width_depth_prune,
    magnitude_width_prune,
    recover_with_onpolicy_gkd,
    score_all_units,
    shortgpt_bi_depth_prune,
    train_from_scratch_gkd,
    uniform_depth_prune,
    unstructured_magnitude_prune,
)
from early_exit_kvsync import (  # noqa: E402
    fit_kvsync_projectors,
    run_autoregressive_early_exit,
)
from roofline_pareto import (  # noqa: E402
    compute_h100_roofline_table,
    unstructured_tile_occupancy,
)


@pytest.fixture(scope="module")
def setup_lab():
    teacher = build_teacher_model(seed=42)
    ds = generate_benchmark_dataset(n_samples=64, seq_len=16, seed=123)
    scores = score_all_units(teacher, ds, n_calib=8)
    cg, cg_meta = circuitguard_width_depth_prune(teacher, scores, target_flop_ratio=0.50)
    cg_gkd, hist = recover_with_onpolicy_gkd(cg, teacher, ds, steps=45, lr=0.04)
    return teacher, ds, scores, cg, cg_meta, cg_gkd, hist


def test_teacher_exact_circuits(setup_lab):
    teacher, ds, *_ = setup_lab
    ev = evaluate_model(teacher, teacher, ds)
    assert ev["copy_acc"] == 1.0
    assert ev["reason_acc"] == 1.0
    assert ev["easy_kl"] == pytest.approx(0.0, abs=1e-12)


def test_jsd_beta_gradient_finite_diff_parity():
    rng = np.random.default_rng(11)
    t_logits = rng.normal(0.0, 1.0, size=(2, 2, 12))
    s_logits = rng.normal(0.0, 1.0, size=(2, 2, 12))
    _, g_ana = _generalized_jsd_grad(t_logits, s_logits, beta=0.5)
    eps = 1e-6
    g_fd = np.zeros_like(s_logits)
    for idx in np.ndindex(s_logits.shape):
        sp, sm = s_logits.copy(), s_logits.copy()
        sp[idx] += eps
        sm[idx] -= eps
        lp, _ = _generalized_jsd_grad(t_logits, sp, beta=0.5)
        lm, _ = _generalized_jsd_grad(t_logits, sm, beta=0.5)
        g_fd[idx] = (lp - lm) / (2.0 * eps)
    assert np.max(np.abs(g_ana - g_fd)) < 1e-9


def test_circuitguard_locks_mechanistic_circuits_and_hits_50pct_budget(setup_lab):
    teacher, ds, _, cg, cg_meta, cg_gkd, hist = setup_lab
    assert cg_meta["protected_layers"] == [1, 4, 6]
    assert cg_meta["protected_heads"] == [(1, 0), (4, 0), (6, 1)]
    assert cg_meta["protected_ffn_count"] == 16

    ev_no = evaluate_model(cg, teacher, ds)
    ev_gkd = evaluate_model(cg_gkd, teacher, ds)
    assert ev_no["copy_acc"] == 1.0 and ev_no["reason_acc"] == 1.0
    assert ev_gkd["copy_acc"] == 1.0 and ev_gkd["reason_acc"] == 1.0
    assert ev_gkd["flop_ratio"] <= 0.505
    assert ev_gkd["easy_kl"] < ev_no["easy_kl"] * 0.45
    assert hist[-1] < hist[0]


def test_from_scratch_gkd_dominated_at_equal_budget(setup_lab):
    teacher, ds, _, cg, _, cg_gkd, _ = setup_lab
    scratch, _ = train_from_scratch_gkd(cg, teacher, ds, steps=45, lr=0.04)
    ev_s = evaluate_model(scratch, teacher, ds)
    ev_cg = evaluate_model(cg_gkd, teacher, ds)
    assert ev_s["combined_circuit_acc"] < 0.15
    assert ev_cg["combined_circuit_acc"] == 1.0


def test_dead_end_1_uniform_depth_cliff_and_bi_magnitude_failures(setup_lab):
    teacher, ds, scores, *_ = setup_lab
    ev_25 = evaluate_model(uniform_depth_prune(teacher, [2, 5]), teacher, ds)
    ev_37 = evaluate_model(uniform_depth_prune(teacher, [1, 4, 7]), teacher, ds)
    ev_50 = evaluate_model(uniform_depth_prune(teacher, [1, 3, 5, 7]), teacher, ds)
    assert ev_25["combined_circuit_acc"] == 1.0
    assert ev_37["combined_circuit_acc"] < 0.05
    assert ev_50["combined_circuit_acc"] < 0.15

    m_bi, _ = shortgpt_bi_depth_prune(teacher, scores.layer_bi, 2)
    assert evaluate_model(m_bi, teacher, ds)["reason_acc"] == 0.0

    m_mag = magnitude_width_prune(teacher, scores, target_flop_ratio=0.50)
    assert evaluate_model(m_mag, teacher, ds)["reason_acc"] == 0.0


def test_dead_end_3_unstructured_tensor_core_tile_wall(setup_lab):
    teacher, *_ = setup_lab
    _, meta = unstructured_magnitude_prune(teacher, sparsity=0.50, tile_size=16)
    assert meta["achieved_sparsity"] == pytest.approx(0.50, abs=0.02)
    assert meta["active_tile_fraction"] > 0.95
    assert meta["effective_tensor_core_speedup"] < 1.0
    assert unstructured_tile_occupancy(0.90, tile_dim=16) > 0.999999999


def test_kvsync_early_exit_vs_naive_and_multiplicative_composition(setup_lab):
    teacher, ds, _, _, _, cg_gkd, _ = setup_lab
    calib = ds.mixed_tokens[:24]
    ev_tok = ds.mixed_tokens[24:]
    ev_tgt = ds.mixed_targets[24:]

    proj_t = fit_kvsync_projectors(teacher, calib, exit_layer_id=2)
    r_recomp = run_autoregressive_early_exit(teacher, ev_tok, ev_tgt, proj_t, mode="naive_recompute")
    r_zero = run_autoregressive_early_exit(teacher, ev_tok, ev_tgt, proj_t, mode="naive_zerofill")
    r_sync = run_autoregressive_early_exit(teacher, ev_tok, ev_tgt, proj_t, mode="kvsync")

    assert r_recomp["recompute_layer_tokens"] > 0
    assert r_recomp["effective_speedup_vs_dense"] < 1.0
    assert r_zero["accuracy"] == 0.0
    assert r_sync["accuracy"] == 1.0
    assert r_sync["recompute_layer_tokens"] == 0.0
    assert r_sync["effective_speedup_vs_dense"] >= 1.75

    proj_cg = fit_kvsync_projectors(cg_gkd, calib, exit_layer_id=1)
    c_sync = run_autoregressive_early_exit(cg_gkd, ev_tok, ev_tgt, proj_cg, mode="kvsync")
    assert c_sync["accuracy"] == 1.0
    assert c_sync["recompute_layer_tokens"] == 0.0
    assert c_sync["effective_speedup_vs_dense"] >= 3.90


def test_h100_roofline_pareto_invariants():
    roof = compute_h100_roofline_table()
    assert roof["circuitguard_50pct"]["decode_speedup"] == pytest.approx(2.0, abs=1e-9)
    assert roof["naive_early_exit_recompute"]["decode_speedup"] < 1.0
    assert roof["kvsync_early_exit_70b"]["decode_speedup"] > 1.65
    assert roof["circuitguard_plus_kvsync"]["decode_speedup"] > 3.30
    assert roof["unstructured_50"]["decode_speedup"] < 1.0
    assert roof["unstructured_90"]["active_tile_fraction"] > 0.999999999
