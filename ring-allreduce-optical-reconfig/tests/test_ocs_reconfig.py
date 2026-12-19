"""Unit, parity, and falsification tests for `ring-allreduce-optical-reconfig`."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys

import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fabric import ClusterFabric, default_100k_cluster
from schedulers import (
    Hierarchical2DClosScheduler,
    NaivePerStepOCSScheduler,
    OCSEpochScheduler,
    StaticClosRingScheduler,
    verify_ring_allreduce_exactness,
)
from workloads import generate_mixed_training_stream, generate_sparse_moe_workload


def test_cluster_fabric_parameters_and_bounds():
    f = default_100k_cluster()
    assert f.total_gpus == 102400
    assert f.num_pods == 1600
    assert f.clos_eff_bw_gbps == pytest.approx(20.0)
    assert f.ocs_eff_bw_gbps == pytest.approx(48.0)
    assert f.hop_inversion_threshold() == 3
    assert f.ocs_multihop_bw_gbps(3) == pytest.approx(16.0)
    assert f.ocs_multihop_bw_gbps(3) < f.clos_eff_bw_gbps
    assert math.isinf(f.breakeven_message_mb(epoch_collectives=20, ocs_hops=3))


def test_ring_volume_conservation_and_exact_fp64_parity():
    for p in (4, 8, 16, 32):
        res = verify_ring_allreduce_exactness(num_ranks=p, elements_per_rank=p * 64, seed=7 + p)
        assert res["exact_parity"] is True
        assert res["byte_mismatches"] == 0
        assert res["max_abs_err"] < 1e-13
        expected_ratio = 2.0 * (p - 1) / float(p)
        actual_ratio = res["actual_per_rank_bytes"] / float(res["tensor_bytes"])
        assert actual_ratio == pytest.approx(expected_ratio, rel=0.0, abs=1e-15)


def test_breakeven_threshold_monotone_in_epoch_and_reconfig_latency():
    f = default_100k_cluster()
    m_e1 = f.breakeven_message_mb(epoch_collectives=1)
    m_e10 = f.breakeven_message_mb(epoch_collectives=10)
    m_e20 = f.breakeven_message_mb(epoch_collectives=20)
    m_e40 = f.breakeven_message_mb(epoch_collectives=40)
    assert m_e1 > m_e10 > m_e20 > m_e40 > 0.0

    m_50us = f.breakeven_message_mb(epoch_collectives=1, reconfig_us=50.0)
    m_2ms = f.breakeven_message_mb(epoch_collectives=1, reconfig_us=2000.0)
    m_10ms = f.breakeven_message_mb(epoch_collectives=1, reconfig_us=10000.0)
    assert m_50us < m_2ms < m_10ms


def test_ocs_epoch_sched_hybrid_crossover_dominance():
    f = default_100k_cluster()
    hier = Hierarchical2DClosScheduler()
    naive = NaivePerStepOCSScheduler()
    epoch_sched = OCSEpochScheduler(epoch_collectives=20)

    # Small latency-bound message -> Clos fallback
    t_small, choice_small = epoch_sched.allreduce_amortized_us(f, 1.0)
    assert choice_small == "clos"
    assert t_small == pytest.approx(hier.allreduce_us(f, 1.0))
    assert t_small < naive.allreduce_us(f, 1.0)

    # Large bandwidth-bound message -> OCS epoch wins
    t_large, choice_large = epoch_sched.allreduce_amortized_us(f, 256.0)
    assert choice_large == "ocs"
    assert t_large < hier.allreduce_us(f, 256.0)
    assert t_large < naive.allreduce_us(f, 256.0)


def test_mixed_stream_four_way_ordering_at_2ms_and_10ms():
    ops = generate_mixed_training_stream(num_epochs=10, steps_per_epoch=20, seed=42)
    assert len(ops) == 1200

    for t_rec in (2000.0, 10000.0):
        f = default_100k_cluster().with_overrides(ocs_reconfig_us=t_rec)
        m_ring = StaticClosRingScheduler(flat_100k=False).run_stream(f, ops)
        m_naive = NaivePerStepOCSScheduler().run_stream(f, ops)
        m_hier = Hierarchical2DClosScheduler().run_stream(f, ops)
        m_epoch = OCSEpochScheduler(epoch_collectives=20).run_stream(f, ops)

        assert m_epoch.total_time_ms < m_naive.total_time_ms
        assert m_epoch.total_time_ms < m_hier.total_time_ms
        assert m_epoch.total_time_ms < m_ring.total_time_ms
        assert m_epoch.reconfig_count == 10
        assert m_epoch.clos_fallback_ops >= 600
        assert m_epoch.ocs_routed_ops > 0
        if t_rec == 10000.0:
            # At 10 ms MEMS, Naive per-step OCS thrashes and loses to electrical Clos
            assert m_naive.total_time_ms > m_hier.total_time_ms


def test_graveyard_g2_sparse_moe_static_ring_and_ocs_epoch():
    f = default_100k_cluster()
    epochs = generate_sparse_moe_workload(
        num_ep_pods=64, num_epochs=4, steps_per_epoch=20, message_mb_per_gpu=64.0, skew_alpha=1.3, seed=101
    )
    r_ring = StaticClosRingScheduler().run_moe_alltoall(f, epochs)
    r_naive = NaivePerStepOCSScheduler().run_moe_alltoall(f, epochs)
    r_hier = Hierarchical2DClosScheduler().run_moe_alltoall(f, epochs)
    r_epoch = OCSEpochScheduler(epoch_collectives=20).run_moe_alltoall(f, epochs)

    assert r_ring["mean_transit_amplification"] > 15.0
    assert r_epoch["total_time_ms"] < r_naive["total_time_ms"]
    assert r_epoch["total_time_ms"] < r_ring["total_time_ms"]
    assert r_epoch["total_time_ms"] < r_hier["total_time_ms"]
    assert r_epoch["reconfig_time_ms"] < r_naive["reconfig_time_ms"] * 0.1


def test_graveyard_g3_radix_overflow_and_g4_flat_100k_ring():
    f = default_100k_cluster()
    # G3: 3-hop O-E-O inversion
    assert f.min_hops_for_radix(active_peers=1600, radix=128) >= 2
    t_clos = Hierarchical2DClosScheduler().allreduce_us(f, 256.0)
    t_ocs_h3 = NaivePerStepOCSScheduler(ocs_hops=3).allreduce_us(f, 256.0)
    assert t_ocs_h3 > t_clos

    # G4: Flat 100K-GPU 1D ring startup-latency wall
    t_flat = StaticClosRingScheduler(flat_100k=True).allreduce_us(f, 128.0)
    t_hier = Hierarchical2DClosScheduler().allreduce_us(f, 128.0)
    assert t_flat > 90.0 * t_hier


def test_claim_json_and_lean_hygiene():
    claim = json.loads((LAB_DIR / "claim.json").read_text())
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "ring-allreduce-optical-reconfig"
    assert len(claim["claims"]) >= 6
    not_promising = [c for c in claim["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3

    lean_raw = (LAB_DIR / "proofs.lean").read_text()
    lean_clean = re.sub(r"/-.*?-/", "", lean_raw, flags=re.S)
    lean_clean = re.sub(r"--.*", "", lean_clean)
    assert "sorry" not in lean_clean
    assert "import Mathlib" not in lean_clean
    assert "axiom " not in lean_clean
    assert len(re.findall(r"\btheorem\s+\w+", lean_clean)) >= 6
