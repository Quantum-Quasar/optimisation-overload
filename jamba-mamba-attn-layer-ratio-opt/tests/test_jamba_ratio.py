"""Unit and associative-recall tests for `jamba-mamba-attn-layer-ratio-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    HybridArchConfig,
    clustered_top_indices,
    compute_max_ssm_gap,
    eval_alg1_pareto_ratio_opt,
    eval_alg2_uniform_strided_jamba,
    eval_dead_end_d1_pure_ssm,
    eval_dead_end_d2_pure_transformer,
    eval_dead_end_d3_clustered_top,
    uniform_strided_indices,
)


def test_uniform_strided_gap_minimality_64l():
    idx_u = uniform_strided_indices(64, 8)
    idx_c = clustered_top_indices(64, 8)
    assert len(idx_u) == 8 and len(idx_c) == 8
    assert compute_max_ssm_gap(64, idx_u) == 7
    assert compute_max_ssm_gap(64, idx_c) == 56


def test_pure_ssm_recall_collapse():
    cfg = HybridArchConfig("t", num_layers=32, seq_len=131072, batch_size=4)
    d1 = eval_dead_end_d1_pure_ssm(cfg)
    assert d1.num_attn_layers == 0
    assert d1.mqar_recall_pct < 45.0


def test_pure_transformer_oom_at_64l_128k():
    cfg = HybridArchConfig("t", num_layers=64, seq_len=131072, batch_size=4)
    d2 = eval_dead_end_d2_pure_transformer(cfg)
    a2 = eval_alg2_uniform_strided_jamba(cfg, ratio_denom=8)
    assert d2.oom and not a2.oom
    assert d2.state_mem_gb / a2.state_mem_gb > 7.5


def test_clustered_top_degrades_recall_at_identical_memory():
    cfg = HybridArchConfig("t", num_layers=64, seq_len=131072, batch_size=4)
    a2 = eval_alg2_uniform_strided_jamba(cfg, ratio_denom=8)
    d3 = eval_dead_end_d3_clustered_top(cfg, ratio_denom=8)
    assert abs(a2.state_mem_gb - d3.state_mem_gb) < 1e-9
    assert a2.mqar_recall_pct >= 99.0
    assert a2.mqar_recall_pct - d3.mqar_recall_pct >= 15.0


def test_pareto_ratio_opt_beats_1_7_on_memory_when_possible():
    cfg = HybridArchConfig("t", num_layers=64, seq_len=262144, batch_size=2)
    a1 = eval_alg1_pareto_ratio_opt(cfg, target_recall_pct=99.0)
    a2 = eval_alg2_uniform_strided_jamba(cfg, ratio_denom=8)
    assert a1.mqar_recall_pct >= 99.0
    assert a1.state_mem_gb <= a2.state_mem_gb + 1e-9


def test_ssm_memory_constant_in_seq_len():
    c1 = HybridArchConfig("short", num_layers=32, seq_len=4096, batch_size=2)
    c2 = HybridArchConfig("long", num_layers=32, seq_len=524288, batch_size=2)
    d1_s = eval_dead_end_d1_pure_ssm(c1)
    d1_l = eval_dead_end_d1_pure_ssm(c2)
    assert abs(d1_s.state_mem_gb - d1_l.state_mem_gb) < 1e-12
