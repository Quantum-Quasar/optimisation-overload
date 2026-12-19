"""Unit and parity tests for `multicast-nvls-allgather-opt/`."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import (
    NVLSConfig,
    simulate_fused_rs_ag_bidir,
    simulate_ring_collective,
    simulate_striped_paced_nvls,
    simulate_unpaced_nvls_flood,
    verify_functional_parity,
)


def test_allgather_and_reducescatter_parity():
    p = verify_functional_parity(num_gpus=72, chunk_len=32, seed=7)
    assert p["allgather_max_abs_diff"] == 0.0
    assert p["reducescatter_rel_l2"] < 1e-13


def test_nvls_eliminates_ring_hops_nvl72_and_nvl576():
    c72 = NVLSConfig(num_gpus=72)
    c576 = NVLSConfig(num_gpus=576)
    assert simulate_striped_paced_nvls(c72, 4.0).hops == 2
    assert simulate_ring_collective(c72, 4.0).hops == 71
    assert simulate_striped_paced_nvls(c576, 4.0).hops == 4
    assert simulate_ring_collective(c576, 4.0).hops == 575


def test_credit_pacing_eliminates_hol_stall_vs_f2():
    cfg = NVLSConfig(num_gpus=72)
    f2 = simulate_unpaced_nvls_flood(cfg, 64.0)
    a1 = simulate_striped_paced_nvls(cfg, 64.0)
    assert f2.hol_stall_factor > 2.0
    assert a1.hol_stall_factor == 1.0
    assert a1.p99_ms < f2.p99_ms * 0.5


def test_fused_bidir_rs_ag_beats_sequential():
    cfg = NVLSConfig(num_gpus=72)
    res = simulate_fused_rs_ag_bidir(cfg, 64.0)
    assert res["speedup_a2_vs_seq_a1"] > 1.7
    assert res["fused_a2_bidir_rs_ag_ms"] < res["seq_a1_nvls_rs_ag_ms"]


def test_nvl576_small_tensor_dominance():
    cfg = NVLSConfig(num_gpus=576)
    f1 = simulate_ring_collective(cfg, 4.0)
    a1 = simulate_striped_paced_nvls(cfg, 4.0)
    assert f1.mean_ms / a1.mean_ms > 40.0


def test_deterministic_reproducibility():
    cfg = NVLSConfig(num_gpus=72)
    r1 = simulate_striped_paced_nvls(cfg, 16.0, seed=99)
    r2 = simulate_striped_paced_nvls(cfg, 16.0, seed=99)
    assert r1 == r2
