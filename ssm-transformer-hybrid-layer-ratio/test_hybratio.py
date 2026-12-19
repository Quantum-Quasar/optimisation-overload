"""Pytest suite (>=6 thorough tests) for `ssm-transformer-hybrid-layer-ratio`."""

from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import run_benchmark_matrix, simulate_config, standard_configs


def _cfg(name: str):
    return {c.name: c for c in standard_configs()}[name]


def test_deterministic_reproducibility():
    m1 = run_benchmark_matrix()
    m2 = run_benchmark_matrix()
    assert m1 == m2
    assert list(m1.keys()) == ["8K", "32K", "128K", "512K"]


def test_exact_kv_reduction_factors():
    for ctx in (8192, 32768, 131072, 524288):
        r7 = simulate_config(_cfg("HybRatio-JambaOpt-7:1"), ctx)
        r3 = simulate_config(_cfg("HybRatio-JambaOpt-3:1"), ctx)
        r1 = simulate_config(_cfg("Hybrid-1:1"), ctx)
        assert r7.kv_reduction_vs_pure_attn == 8.0
        assert r3.kv_reduction_vs_pure_attn == 4.0
        assert r1.kv_reduction_vs_pure_attn == 2.0


def test_pure_transformer_ooms_at_512k_while_hybrids_fit():
    r_tf = simulate_config(_cfg("Pure-Transformer"), 524288)
    r_71 = simulate_config(_cfg("HybRatio-JambaOpt-7:1"), 524288)
    r_31 = simulate_config(_cfg("HybRatio-JambaOpt-3:1"), 524288)
    assert r_tf.oom is True and r_tf.max_batch_size == 0
    assert r_71.oom is False and r_71.max_batch_size >= 7
    assert r_31.oom is False and r_31.max_batch_size >= 3


def test_pure_ssm_recall_collapses_while_hybratio_retains_high_recall():
    r_ssm = simulate_config(_cfg("Pure-SSM"), 524288)
    r_71 = simulate_config(_cfg("HybRatio-JambaOpt-7:1"), 524288)
    r_31 = simulate_config(_cfg("HybRatio-JambaOpt-3:1"), 524288)
    assert r_ssm.mqar_recall_pct < 15.0
    assert r_71.mqar_recall_pct >= 95.0
    assert r_31.mqar_recall_pct >= 97.0


def test_uniform_interleaving_strictly_beats_clustered_placement():
    for ctx in (8192, 32768, 131072, 524288):
        unif = simulate_config(_cfg("HybRatio-JambaOpt-7:1"), ctx)
        clust = simulate_config(_cfg("Clustered-7:1-Graveyard"), ctx)
        assert unif.kv_cache_gb == clust.kv_cache_gb
        assert unif.max_ssm_run == 7 and clust.max_ssm_run == 28
        assert unif.mqar_recall_pct > clust.mqar_recall_pct + 15.0


def test_prefill_and_decode_throughput_speedups_at_128k_and_512k():
    for ctx in (131072, 524288):
        r_tf = simulate_config(_cfg("Pure-Transformer"), ctx)
        r_71 = simulate_config(_cfg("HybRatio-JambaOpt-7:1"), ctx)
        r_31 = simulate_config(_cfg("HybRatio-JambaOpt-3:1"), ctx)
        assert r_71.prefill_tok_per_s > r_31.prefill_tok_per_s > r_tf.prefill_tok_per_s
        assert r_71.decode_tok_per_s > r_31.decode_tok_per_s > r_tf.decode_tok_per_s


def test_kv_and_recall_monotonicity_across_ratios():
    ctx = 131072
    ordered = ["Pure-SSM", "HybRatio-JambaOpt-7:1", "HybRatio-JambaOpt-3:1", "Hybrid-1:1", "Pure-Transformer"]
    res = [simulate_config(_cfg(n), ctx) for n in ordered]
    for a, b in zip(res, res[1:]):
        assert a.kv_cache_gb < b.kv_cache_gb
        assert a.mqar_recall_pct <= b.mqar_recall_pct
        assert a.decode_tok_per_s > b.decode_tok_per_s


def test_pareto_knee_beats_1to1_on_throughput_and_batch_with_minimal_recall_gap():
    r_71 = simulate_config(_cfg("HybRatio-JambaOpt-7:1"), 524288)
    r_11 = simulate_config(_cfg("Hybrid-1:1"), 524288)
    assert r_71.max_batch_size >= 7 * r_11.max_batch_size
    assert r_71.prefill_tok_per_s > 3.0 * r_11.prefill_tok_per_s
    assert r_11.mqar_recall_pct - r_71.mqar_recall_pct < 3.0
