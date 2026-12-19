"""Unit and numerical-parity tests for `cpu-amx-bf16-fp8-moe-hybrid/`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import simulator as sim


def test_hybrid_token_recombination_exact_parity() -> None:
    parity = sim.verify_hybrid_token_recombination_parity(batch_size=64, hidden_dim=128, seed=42)
    assert parity["total_routes"] == parity["hot_plus_cold"] == 128.0
    assert parity["max_abs_diff"] < 1e-12


def test_single_gpu_hbm_pinning_fits() -> None:
    res = sim.run_all_policies(num_steps=40, seed=2026)
    opt = res["hybrid_amx_async"]
    assert opt.fits_single_gpu is True
    assert opt.gpu_hbm_used_gb <= 80.0
    assert opt.hot_route_frac > 0.65


def test_activation_transfer_dominates_weight_offload() -> None:
    res = sim.run_all_policies(num_steps=80, seed=2026)
    opt = res["hybrid_amx_async"]
    f1 = res["f1_pcie_weight_off"]
    assert f1.pcie_mb_per_layer / opt.pcie_mb_per_layer > 300.0
    assert f1.mean_tpot_ms / opt.mean_tpot_ms > 10.0


def test_async_overlap_and_amx_beat_baselines() -> None:
    res = sim.run_all_policies(num_steps=80, seed=2026)
    opt = res["hybrid_amx_async"]
    f2 = res["f2_sync_no_overlap"]
    f3 = res["f3_cpu_avx512_cold"]
    assert f2.mean_tpot_ms / opt.mean_tpot_ms > 1.4
    assert f3.mean_tpot_ms / opt.mean_tpot_ms > 1.25
    assert opt.tok_per_s > f2.tok_per_s * 1.4


def test_deterministic_reproducibility() -> None:
    r1 = sim.run_all_policies(num_steps=40, seed=2026)
    r2 = sim.run_all_policies(num_steps=40, seed=2026)
    for k in r1:
        assert r1[k] == r2[k]
