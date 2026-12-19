"""Unit and numerical-parity tests for `federated-lora-hetero-client-opt/`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import simulator as sim


def test_exact_zeropad_and_block_qr_parity() -> None:
    parity = sim.verify_exact_zeropad_and_qr_parity(d=64, seed=42)
    assert parity["zeropad_max_abs_diff"] < 1e-13
    assert parity["qr_svd_max_abs_diff"] < 1e-13
    assert parity["f1_naive_rel_frob_err"] > 0.80


def test_flexlora_eliminates_f1_cross_term_drift() -> None:
    res = sim.run_all_policies(n_rounds=10, seed=2026)
    opt = res["flexlora_qr_svd"]
    f1 = res["f1_naive_fedavg"]
    assert opt.agg_rel_frob_err == 0.0
    assert f1.agg_rel_frob_err > 0.80
    assert f1.final_task_loss / opt.final_task_loss > 5.0


def test_flexlora_beats_f2_uniform_min_rank_truncation() -> None:
    res = sim.run_all_policies(n_rounds=10, seed=2026)
    opt = res["flexlora_qr_svd"]
    f2 = res["f2_uniform_min_rank"]
    assert f2.final_task_loss / opt.final_task_loss > 5.0


def test_bandwidth_and_svd_efficiency_vs_baselines() -> None:
    res = sim.run_all_policies(n_rounds=10, seed=2026)
    opt = res["flexlora_qr_svd"]
    f1 = res["f1_naive_fedavg"]
    f3 = res["f3_dense_full"]
    assert f1.total_uplink_mb_per_round / opt.total_uplink_mb_per_round > 2.1
    assert f3.total_uplink_mb_per_round / opt.total_uplink_mb_per_round > 135.0
    assert opt.server_svd_flops_ratio < 0.005


def test_deterministic_reproducibility() -> None:
    r1 = sim.run_all_policies(n_rounds=4, seed=2026)
    r2 = sim.run_all_policies(n_rounds=4, seed=2026)
    for k in r1:
        assert r1[k] == r2[k]
