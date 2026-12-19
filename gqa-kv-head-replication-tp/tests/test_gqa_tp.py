"""Unit and numerical parity tests for `gqa-kv-head-replication-tp`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    GQATPConfig,
    compute_crossover_seq_len,
    eval_alg1_subgroup_seqshard_lse,
    eval_alg2_adaptive_dual_regime_router,
    eval_dead_end_d1_full_replication,
    eval_dead_end_d2_kv_allgather,
    eval_dead_end_d3_dup_weight_redundant_comm,
    verify_exact_subgroup_seqshard_lse_parity,
)


def test_exact_fp64_lse_merge_parity_tp16():
    res = verify_exact_subgroup_seqshard_lse_parity(seed=7, h_q=32, h_kv=4, tp_degree=16, seq_len=512, head_dim=64)
    assert res["max_abs_err"] < 1e-13
    assert res["replication_factor"] == 4.0


def test_exact_fp64_lse_merge_parity_tp32():
    res = verify_exact_subgroup_seqshard_lse_parity(seed=99, h_q=64, h_kv=8, tp_degree=32, seq_len=1024, head_dim=32)
    assert res["max_abs_err"] < 1e-13
    assert res["replication_factor"] == 4.0


def test_exact_R_fold_kv_memory_reduction():
    cfg = GQATPConfig("test", h_q=64, h_kv=8, tp_degree=32, head_dim=128, num_layers=80, batch_size=8, seq_len=32768)
    d1 = eval_dead_end_d1_full_replication(cfg)
    a1 = eval_alg1_subgroup_seqshard_lse(cfg)
    assert abs(d1.cluster_kv_mem_gb / a1.cluster_kv_mem_gb - 4.0) < 1e-9
    assert a1.max_batch_size >= 4 * d1.max_batch_size


def test_comm_independence_of_seq_len():
    cfg_short = GQATPConfig("s", h_q=64, h_kv=8, tp_degree=16, head_dim=128, num_layers=80, batch_size=8, seq_len=4096)
    cfg_long = GQATPConfig("l", h_q=64, h_kv=8, tp_degree=16, head_dim=128, num_layers=80, batch_size=8, seq_len=131072)
    a1_s = eval_alg1_subgroup_seqshard_lse(cfg_short)
    a1_l = eval_alg1_subgroup_seqshard_lse(cfg_long)
    d2_s = eval_dead_end_d2_kv_allgather(cfg_short)
    d2_l = eval_dead_end_d2_kv_allgather(cfg_long)
    assert a1_s.comm_bytes_per_layer == a1_l.comm_bytes_per_layer
    assert d2_l.comm_bytes_per_layer == 32 * d2_s.comm_bytes_per_layer


def test_adaptive_router_switches_at_crossover():
    cfg_short = GQATPConfig("short", h_q=64, h_kv=8, tp_degree=16, head_dim=128, num_layers=80, batch_size=1, seq_len=512)
    cfg_long = GQATPConfig("long", h_q=64, h_kv=8, tp_degree=16, head_dim=128, num_layers=80, batch_size=16, seq_len=65536)
    a2_s = eval_alg2_adaptive_dual_regime_router(cfg_short)
    a2_l = eval_alg2_adaptive_dual_regime_router(cfg_long)
    assert "Rep" in a2_s.strategy
    assert "SeqShard" in a2_l.strategy
    assert compute_crossover_seq_len(cfg_short) > 512


def test_d3_strictly_dominated_by_d1_and_alg1():
    cfg = GQATPConfig("dom", h_q=64, h_kv=8, tp_degree=16, head_dim=128, num_layers=80, batch_size=16, seq_len=32768)
    d1 = eval_dead_end_d1_full_replication(cfg)
    d3 = eval_dead_end_d3_dup_weight_redundant_comm(cfg)
    a1 = eval_alg1_subgroup_seqshard_lse(cfg)
    assert d3.step_latency_us > d1.step_latency_us
    assert d3.cluster_kv_mem_gb == d1.cluster_kv_mem_gb
    assert a1.step_latency_us < d3.step_latency_us
    assert a1.cluster_kv_mem_gb < d3.cluster_kv_mem_gb
