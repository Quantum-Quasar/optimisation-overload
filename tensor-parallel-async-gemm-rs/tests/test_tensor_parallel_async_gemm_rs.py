"""Unit and numerical-parity tests for `tensor-parallel-async-gemm-rs/`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import (
    AsyncTPConfig,
    exact_tp_mlp_parity_fp64,
    simulate_asynctp_full_swizzled,
    simulate_flux_tilepipe_gemm_rs,
    simulate_overtiled_microchunk_tp,
    simulate_sync_tp_bulk,
)


def test_exact_fp64_parity_ag_gemm_and_gemm_rs():
    rel_col, rel_row = exact_tp_mlp_parity_fp64(m=128, k=64, n=128, tp=8, tiles=16, seed=7)
    assert rel_col < 1e-13
    assert rel_row < 1e-13


def test_flux_rs_hides_over_90pct_rs():
    cfg = AsyncTPConfig()
    c1 = simulate_flux_tilepipe_gemm_rs(cfg, num_tiles=16)
    f1 = simulate_sync_tp_bulk(cfg)
    assert c1["rs_overlap_eff"] > 0.92
    assert c1["step_ms"] < f1["step_ms"]


def test_asynctp_full_beats_sync_by_1_5x():
    cfg = AsyncTPConfig()
    c2 = simulate_asynctp_full_swizzled(cfg, num_tiles=16)
    f1 = simulate_sync_tp_bulk(cfg)
    assert c2["ag_rs_overlap_eff"] > 0.96
    assert f1["step_ms"] / c2["step_ms"] > 1.50


def test_overtiling_falsified_worse_than_sync():
    cfg = AsyncTPConfig()
    f1 = simulate_sync_tp_bulk(cfg)
    f2 = simulate_overtiled_microchunk_tp(cfg, num_tiles=256)
    assert f2["tc_utilization"] == pytest.approx(0.35)
    assert f2["step_ms"] > f1["step_ms"]


def test_small_batch_breaks_at_regime():
    # At tiny M=64 (8 rows/tile at S=8), TC utilization drops and comm cannot hide
    cfg_small = AsyncTPConfig(m_tokens=64)
    c2 = simulate_asynctp_full_swizzled(cfg_small, num_tiles=8)
    assert c2["tc_utilization"] < 0.5
    assert c2["exposed_comm_ms"] > 0.0
