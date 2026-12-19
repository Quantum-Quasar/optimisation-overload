"""Unit and parity tests for disaggregated-pd-kv-quant-wire."""

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    DisaggClusterSpec,
    evaluate_attention_fidelity,
    generate_outlier_kv,
    quantize_asymmetric_uniform,
    quantize_fp4_e2m1,
    quantize_per_token_group,
    simulate_pd_transfer,
)


def test_per_channel_k_absorbs_12sigma_outliers():
    q, k, v = generate_outlier_kv(seq_len=512, head_dim=128, outlier_sigma=12.0, seed=42)
    k_4c = quantize_asymmetric_uniform(k, bits=4, axis=0)
    v_2t = quantize_per_token_group(v, bits=2, group_size=32)
    m = evaluate_attention_fidelity(q, k, v, k_4c, v_2t)
    assert m["mean_tvd"] < 0.05
    assert m["cos_sim"] > 0.92


def test_k4c_v4t_fp4_high_precision_mode():
    q, k, v = generate_outlier_kv(seq_len=512, head_dim=128, outlier_sigma=12.0, seed=42)
    k_4c = quantize_asymmetric_uniform(k, bits=4, axis=0)
    v_4t = quantize_fp4_e2m1(v, axis=1)
    m = evaluate_attention_fidelity(q, k, v, k_4c, v_4t)
    assert m["rel_l2"] < 0.16
    assert m["cos_sim"] > 0.985


def test_sym_pertoken_int2_collapses_under_outliers():
    q, k, v = generate_outlier_kv(seq_len=512, head_dim=128, outlier_sigma=12.0, seed=42)
    k_2t = quantize_asymmetric_uniform(k, bits=2, axis=1)
    v_2t = quantize_asymmetric_uniform(v, bits=2, axis=1)
    m = evaluate_attention_fidelity(q, k, v, k_2t, v_2t)
    assert m["mean_tvd"] > 0.50
    assert m["max_logit_err"] > 20.0


def test_pertensor_int4_worse_than_asymmetric_k4c_v4t():
    q, k, v = generate_outlier_kv(seq_len=512, head_dim=128, outlier_sigma=12.0, seed=42)
    k_4c = quantize_asymmetric_uniform(k, bits=4, axis=0)
    v_4t = quantize_fp4_e2m1(v, axis=1)
    k_4g = quantize_asymmetric_uniform(k, bits=4, axis=None)
    v_4g = quantize_asymmetric_uniform(v, bits=4, axis=None)
    m_asym = evaluate_attention_fidelity(q, k, v, k_4c, v_4t)
    m_global = evaluate_attention_fidelity(q, k, v, k_4g, v_4g)
    assert m_global["mean_tvd"] > m_asym["mean_tvd"] * 3.0
    assert m_global["rel_l2"] > m_asym["rel_l2"] * 3.0


def test_pipelined_rdma_eliminates_network_bottleneck():
    spec = DisaggClusterSpec(name="8xB200-TP8-200Gbps-RoCEv2")
    bulk = simulate_pd_transfer(spec, 32_768, 16, 16, pipelined=False)
    bf16_pipe = simulate_pd_transfer(spec, 32_768, 16, 16, pipelined=True)
    pipe = simulate_pd_transfer(spec, 32_768, 4, 2, pipelined=True, v_group_size=32)
    assert pipe["wire_compression_x"] > 4.5
    assert pipe["net_hidden_pct"] > 98.0
    assert bf16_pipe["exposed_net_ms"] > 150.0
    assert pipe["exposed_net_ms"] < 2.0
    assert pipe["ttft_ms"] < bulk["ttft_ms"]
