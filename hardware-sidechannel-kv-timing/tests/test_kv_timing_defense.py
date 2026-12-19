"""Unit and numerical-parity tests for `hardware-sidechannel-kv-timing/`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("kv_timing_defense_simulator", LAB_DIR / "simulator.py")
assert _SPEC is not None and _SPEC.loader is not None
_SIM = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _SIM
_SPEC.loader.exec_module(_SIM)

PrefixCacheHWConfig = _SIM.PrefixCacheHWConfig
compute_roc_auc = _SIM.compute_roc_auc
discrete_mutual_information_bits = _SIM.discrete_mutual_information_bits
simulate_prefix_cache_defense = _SIM.simulate_prefix_cache_defense
simulate_spec_decode_pacer = _SIM.simulate_spec_decode_pacer


def test_mutual_information_exact_identities() -> None:
    x = np.array([0, 1, 2, 3] * 100)
    assert discrete_mutual_information_bits(x, x) == pytest.approx(2.0, abs=1e-12)
    y_const = np.full_like(x, 42)
    assert discrete_mutual_information_bits(x, y_const) == 0.0


def test_roc_auc_exact_extremes() -> None:
    neg = np.array([1.0, 2.0, 3.0, 4.0])
    pos_sep = np.array([10.0, 11.0, 12.0, 13.0])
    pos_const = np.array([5.0, 5.0, 5.0, 5.0])
    assert compute_roc_auc(neg, pos_sep) == pytest.approx(1.0, abs=1e-12)
    assert compute_roc_auc(pos_const, pos_const) == pytest.approx(0.5, abs=1e-12)


def test_algo1_exact_zero_leakage_and_reclamation() -> None:
    cfg = PrefixCacheHWConfig()
    res = simulate_prefix_cache_defense(cfg, seed=20261218)
    assert res["algo1_prefix_mi_bits"] == 0.0
    assert res["algo1_prefix_auc"] == 0.5
    assert res["unprot_prefix_auc"] == 1.0
    assert res["algo1_gpu_qps_speedup_vs_f1_x"] == pytest.approx(20480.0 / 6656.0, rel=1e-12)


def test_k_bucket_pareto_tradeoff_monotonicity() -> None:
    cfg = PrefixCacheHWConfig()
    res = simulate_prefix_cache_defense(cfg, seed=1234)
    assert res["pareto_k1_mi_bits"] == 0.0
    assert res["pareto_k1_mi_bits"] < res["pareto_k2_mi_bits"] < res["pareto_k4_mi_bits"]
    assert res["pareto_k1_avg_pad_frac"] > res["pareto_k2_avg_pad_frac"] > res["pareto_k4_avg_pad_frac"]


def test_algo2_spec_decode_pacer_zero_leakage_and_speedup() -> None:
    res = simulate_spec_decode_pacer(buffer_W=24, safety_margin_eta=0.15, n_steps=10000, seed=20261218)
    assert res["unprot_spec_mi_bits"] > 2.1
    assert res["algo2_spec_mi_bits"] == 0.0
    assert res["algo2_underflow_prob"] == 0.0
    assert res["algo2_spec_speedup_vs_f1_x"] > 2.15
    assert res["algo2_throughput_retention_pct"] == pytest.approx(85.0, abs=0.1)


def test_algo2_buffer_depth_monotonicity() -> None:
    res = simulate_spec_decode_pacer(n_steps=10000, seed=20261218)
    assert res["pareto_w0_underflow"] > res["pareto_w24_underflow"]
    assert res["pareto_w0_mi_bits"] >= res["pareto_w8_mi_bits"] >= res["pareto_w24_mi_bits"]


def test_f2_and_f3_falsifications() -> None:
    cfg = PrefixCacheHWConfig()
    res = simulate_prefix_cache_defense(cfg, seed=20261218)
    assert res["f2_short_l256_compute_inflation_x"] == 32.0
    assert res["f2_short_l256_wasted_flop_pct"] == 96.875
    assert res["f3_jitter_auc_n64"] > 0.99
