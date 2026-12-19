"""Pytest test suite for End-to-End 1M-Context Disaggregated LLM Serving Simulator."""

from __future__ import annotations

import sim


def test_determinism_identical_runs() -> None:
    """Repeated context benchmarks with the same seed must produce bit-identical results."""
    assert sim.run_context_benchmark(seed=42) == sim.run_context_benchmark(seed=42)


def test_gpu_pool_conservation_and_monotonic_1m_ttft() -> None:
    """All disaggregated splits conserve 64 GPUs and increasing N_P monotonically reduces 1M TTFT."""
    _, sweep = sim.optimize_disagg_pool_ratio(1048576, seed=42)
    assert len(sweep) == 7
    for r in sweep:
        assert r.n_prefill_gpus + r.n_decode_gpus == 64
    for i in range(len(sweep) - 1):
        assert sweep[i].ttft_s >= sweep[i + 1].ttft_s


def test_int2_kv_enables_1m_hbm_feasibility_vs_bf16_oom() -> None:
    """BF16 KV OOMs at 1M context while INT2-KV compresses >7.5x and stays HBM-feasible."""
    res_1m = sim.run_context_benchmark(seed=42)[1048576]
    assert not res_1m["colocated_bf16_naive"].hbm_feasible
    assert not res_1m["disagg_bf16_static"].hbm_feasible
    assert res_1m["millionctx_disagg_opt"].hbm_feasible
    ratio = res_1m["disagg_bf16_static"].kv_gb_per_seq / res_1m["millionctx_disagg_opt"].kv_gb_per_seq
    assert ratio > 7.5


def test_millionctx_disagg_opt_dominates_all_contexts() -> None:
    """MillionCtx-DisaggOpt must achieve >=94% SLO and highest goodput across 32K, 128K, 512K, 1M."""
    res = sim.run_context_benchmark(seed=42)
    for L in (32768, 131072, 524288, 1048576):
        opt = res[L]["millionctx_disagg_opt"]
        assert opt.slo_attainment >= 0.94
        assert opt.goodput_rps > res[L]["colocated_bf16_naive"].goodput_rps
        assert opt.goodput_rps > res[L]["disagg_bf16_static"].goodput_rps
        assert opt.goodput_rps > res[L]["colocated_chunked_int2"].goodput_rps


def test_1m_context_targets_and_pool_shift() -> None:
    """Optimal prefill pool share must shift higher from 32K to 1M while keeping 1M TPOT < 10 ms."""
    res = sim.run_context_benchmark(seed=42)
    opt_32k = res[32768]["millionctx_disagg_opt"]
    opt_1m = res[1048576]["millionctx_disagg_opt"]

    assert opt_1m.n_prefill_gpus > opt_32k.n_prefill_gpus
    assert opt_1m.ttft_s < 65.0
    assert opt_1m.tpot_ms < 10.0
    assert opt_1m.slo_attainment >= 0.99


def test_speculative_draft_tree_amortization_formula() -> None:
    """Expected accepted tokens E[tau] must match exact geometric series and exceed 3.2 for (4, 0.78)."""
    assert sim.expected_spec_accepted_tokens(0, 0.78) == 1.0
    e_tau = sim.expected_spec_accepted_tokens(4, 0.78)
    expected = sum(0.78 ** k for k in range(5))
    assert abs(e_tau - expected) < 1e-12
    assert e_tau > 3.2


def test_graveyard_colocated_interference_and_static_bf16_slo_collapse() -> None:
    """Verify quantitative graveyard failures for Colocated BF16, Colocated Chunked INT2, and Static BF16."""
    res = sim.run_context_benchmark(seed=42)
    assert res[131072]["colocated_bf16_naive"].tpot_ms > 4000.0
    assert res[131072]["disagg_bf16_static"].slo_attainment < 0.05
    assert res[1048576]["colocated_chunked_int2"].tpot_ms > 300.0
    assert res[1048576]["colocated_chunked_int2"].slo_attainment == 0.0
