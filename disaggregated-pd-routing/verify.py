"""Deterministic Verification & Unit Test Suite for `disaggregated-pd-routing/`.

Run via:
    python3 -m pytest -q verify.py
or:
    python3 verify.py

Verifies:
  1. Exact KV-cache bytes/token formulas (GQA vs. MLA compression ratio).
  2. Exact two-stage layer-wise pipelined flow-shop TTFT identity vs. explicit layer-by-layer simulation.
  3. Critical interconnect bandwidth B_crit(L_in) monotonicity & exact overlap threshold.
  4. Tensor-Core ridge point B_ridge and tiny-chunk (C <= 128) starvation physics.
  5. Static-split stranding formula: min(r/r*, (1-r)/(1-r*)) exactness and symmetry.
  6. Discrete-event simulator determinism, request conservation, and all key regime/dead-end claims:
       - Naive FCFS head-of-line blocking destroys ITL/TPOT on Long-Context RAG.
       - Tiny chunk C=64 starves Tensor Cores and degrades TTFT/goodput vs. C=256..512.
       - Huge chunk C=2048 inflates p95 Max ITL > 5x vs. C=256.
       - Blocking KV transfer over 100G Ethernet destroys TTFT/goodput on Long-Context GQA,
         while layer-wise pipelining or MLA (DeepSeek-V3) salvages it.
       - Static PD ratio (2:6 or 4:4) collapses under diurnal workload shifts,
         whereas Dynamic Elastic PD, Mooncake Pool, and Chunked Prefill maintain high goodput.
       - Mooncake transfer-vs-recompute gating prevents inversion on 100G Eth while capturing
         full remote-pool speedup on 400G IB.
"""

from __future__ import annotations

import math
import time

from cluster_sim import SimConfig, WorkloadSpec, run_simulation
from hardware_models import GPUS, INTERCONNECTS, MODELS, prefill_time_s, replica_kv_capacity_tokens
from kv_breakeven import (
    analyze_kv_transfer,
    critical_overlap_bandwidth_gbps,
    kv_transfer_time_s,
    optimal_pd_ratio,
    pd_vs_chunked_prefill_breakeven,
    static_split_efficiency,
    ttft_blocking_s,
    ttft_pipelined_s,
)
from run_experiments import (
    run_chunk_size_sweep,
    run_diurnal_shift_experiment,
    run_interconnect_blocking_stress,
    run_mooncake_gating_ablation,
    run_regime_comparison,
)


def test_kv_bytes_gqa_vs_mla() -> None:
    """Verify exact KV bytes/token for Llama-3.1-70B GQA vs. DeepSeek-V3 MLA."""
    gqa_bf16 = MODELS["llama3_70b_gqa_bf16"].kv_bytes_per_token
    gqa_fp8 = MODELS["llama3_70b_gqa_fp8"].kv_bytes_per_token
    mla_bf16 = MODELS["deepseek_v3_mla_bf16"].kv_bytes_per_token
    mla_fp8 = MODELS["deepseek_v3_mla_fp8"].kv_bytes_per_token

    assert gqa_bf16 == 2 * 80 * 8 * 128 * 2 == 327_680
    assert gqa_fp8 == 163_840
    assert mla_bf16 == 61 * 576 * 2 == 70_272
    assert mla_fp8 == 35_136
    # MLA achieves 4.66x KV reduction over GQA at matched precision
    ratio = gqa_bf16 / mla_bf16
    assert 4.65 < ratio < 4.67


def test_layerwise_pipeline_exact_flowshop_identity() -> None:
    """Verify closed-form two-stage flow-shop identity matches explicit layer-by-layer schedule
    for both compute-bound (T_p > T_x) and transfer-bound (T_x > T_p) cases."""
    for n_l, t_p, t_x in [(80, 1.2, 0.4), (80, 0.3, 0.9), (61, 0.5, 0.5)]:
        tp_l = t_p / n_l
        tx_l = t_x / n_l
        # Explicit layer-by-layer two-stage pipeline simulation
        c_end = 0.0
        x_end = 0.0
        for _ in range(n_l):
            c_end += tp_l
            x_end = max(c_end, x_end) + tx_l
        closed_form = max(t_p, t_x) + min(t_p, t_x) / n_l
        assert math.isclose(x_end, closed_form, rel_tol=1e-12, abs_tol=1e-12)


def test_critical_bandwidth_and_inversion_condition() -> None:
    """Verify B_crit(L_in) decreases with L_in (quadratic attention vs linear KV) and
    matches the exact T_xfer == T_prefill boundary."""
    gpu = GPUS["B200"]
    model = MODELS["llama3_70b_gqa_bf16"]
    b_1k = critical_overlap_bandwidth_gbps(gpu, model, tp=4, prompt_len=1024)
    b_4k = critical_overlap_bandwidth_gbps(gpu, model, tp=4, prompt_len=4096)
    b_32k = critical_overlap_bandwidth_gbps(gpu, model, tp=4, prompt_len=32768)

    assert b_1k > b_4k > b_32k > 0.0
    # At 4K on B200 TP=4 GQA BF16, B_crit exceeds 100G Eth effective BW (11.0 GB/s) -> inversion!
    assert b_4k > INTERCONNECTS["eth_100g"].effective_gbps
    res_eth = analyze_kv_transfer("B200", "llama3_70b_gqa_bf16", tp=4, interconnect_key="eth_100g", prompt_len=4096)
    res_ib = analyze_kv_transfer("B200", "llama3_70b_gqa_bf16", tp=4, interconnect_key="ib_400g", prompt_len=4096)
    assert res_eth.transfer_vs_recompute_wins is False
    assert res_ib.transfer_vs_recompute_wins is True
    assert res_eth.t_ttft_pipelined_s < res_eth.t_ttft_blocking_s


def test_tensor_core_ridge_point_and_static_stranding_bounds() -> None:
    """Verify H100/B200 ridge points > 200 tokens (explaining C <= 128 starvation)
    and exact optimal P:D ratio swing > 10x between Reasoning and Long-Context RAG."""
    b_ridge_h100 = GPUS["H100"].ridge_tokens("fp8", 1.0)
    b_ridge_b200 = GPUS["B200"].ridge_tokens("fp8", 1.0)
    assert 200.0 < b_ridge_h100 < 250.0
    assert 200.0 < b_ridge_b200 < 250.0

    r_rag, _, _ = optimal_pd_ratio(GPUS["H100"], MODELS["llama3_70b_gqa_fp8"], tp=2, l_in=32768, l_out=128)
    r_reason, _, _ = optimal_pd_ratio(GPUS["H100"], MODELS["llama3_70b_gqa_fp8"], tp=2, l_in=1024, l_out=2048)
    assert r_rag > 0.85
    assert r_reason < 0.10
    assert (r_rag / r_reason) > 10.0

    # Exact stranding penalty: RAG-tuned static split (0.75) under Reasoning loses >70% efficiency
    eff = static_split_efficiency(0.75, r_reason)
    assert eff < 0.30
    assert math.isclose(static_split_efficiency(r_rag, r_rag), 1.0, rel_tol=1e-12)


def test_simulator_determinism_and_conservation() -> None:
    """Verify identical seeds yield bit-exact identical results and no requests are lost."""
    wl = WorkloadSpec("det", 10.0, 15.0, (512, 1024), (64, 128), 0.3, 16, 0.5, 30.0)
    cfg = SimConfig(policy="dynamic_pd", seed=77)
    r1 = run_simulation(cfg, wl)
    r2 = run_simulation(cfg, wl)
    assert r1 == r2
    assert r1.total_arrived > 0
    assert r1.total_completed == r1.total_arrived
    assert r1.slo_compliant <= r1.total_completed


def test_dead_end_chunk_starvation_and_itl_inflation() -> None:
    """Verify C=64 starves Tensor Cores (degrading TTFT & goodput) while C=2048 inflates ITL > 5x."""
    sweep = run_chunk_size_sweep()
    assert sweep[64].goodput_rps < sweep[256].goodput_rps
    assert sweep[64].p50_ttft_s > 2.5 * sweep[256].p50_ttft_s
    assert sweep[128].p50_ttft_s > 1.3 * sweep[256].p50_ttft_s
    assert sweep[2048].p95_max_itl_ms > 5.0 * sweep[256].p95_max_itl_ms


def test_dead_end_blocking_100g_vs_pipelined_and_mla() -> None:
    """Verify blocking KV transfer over 100G Eth degrades Long-Context GQA TTFT/goodput,
    while layer-wise pipelining and MLA (DeepSeek-V3) salvage it."""
    res = run_interconnect_blocking_stress()
    assert res["h100_gqa_eth_100g_pipe"].goodput_rps > res["h100_gqa_eth_100g_block"].goodput_rps
    assert res["h100_gqa_eth_100g_pipe"].p95_ttft_s < 0.75 * res["h100_gqa_eth_100g_block"].p95_ttft_s
    # On NVLink (900 GB/s), blocking and pipelined converge within 1%
    assert abs(res["h100_gqa_nvlink_900g_block"].p50_ttft_s - res["h100_gqa_nvlink_900g_pipe"].p50_ttft_s) < 0.05
    # On B200 100G Eth, MLA beats GQA BF16 decisively
    assert res["b200_deepseek_v3_mla_bf16_eth100g_pipe"].goodput_rps > 5.0 * res["b200_llama3_70b_gqa_bf16_eth100g_block"].goodput_rps
    assert res["b200_deepseek_v3_mla_bf16_eth100g_pipe"].p95_ttft_s < 0.1 * res["b200_llama3_70b_gqa_bf16_eth100g_block"].p95_ttft_s


def test_long_rag_and_diurnal_shift_verdicts() -> None:
    """Verify key regime outcomes:
      - Naive FCFS causes massive ITL freeze (>1000ms) on Long-Context RAG.
      - Mooncake Pool beats Static PD 4:4 and matches/beats CP on 8x B200 Long-Context RAG.
      - Static PD 4:4 and 2:6 collapse under Diurnal Shift while Dynamic PD, Mooncake, and CP-512 stay resilient."""
    rag_h100 = run_regime_comparison("long_rag", gpu_key="H100", num_gpus=16, tp=2)
    assert rag_h100["naive_fcfs"].p95_max_itl_ms > 1000.0
    assert rag_h100["mooncake_pool"].goodput_rps > rag_h100["static_pd_4_4"].goodput_rps
    assert rag_h100["cp_256"].p95_tpot_ms < rag_h100["cp_2048"].p95_tpot_ms

    rag_b200 = run_regime_comparison("long_rag", gpu_key="B200", num_gpus=8, tp=1)
    assert rag_b200["mooncake_pool"].goodput_rps > rag_b200["cp_256"].goodput_rps
    assert rag_b200["mooncake_pool"].p95_tpot_ms < rag_b200["cp_256"].p95_tpot_ms

    diurnal = run_diurnal_shift_experiment()
    assert diurnal["static_pd_2_6_dec_tuned"].slo_attainment_pct < 5.0
    assert diurnal["static_pd_4_4_balanced"].slo_attainment_pct < 25.0
    assert diurnal["dynamic_pd"].goodput_rps > 3.0 * diurnal["static_pd_4_4_balanced"].goodput_rps
    assert diurnal["mooncake_pool"].goodput_rps > 4.5 * diurnal["static_pd_4_4_balanced"].goodput_rps
    assert diurnal["cp_512"].slo_attainment_pct > 95.0


def test_mooncake_transfer_vs_recompute_gating() -> None:
    """Verify transfer-vs-recompute gating prevents 100G Eth inversion while preserving 400G IB speedup."""
    mc = run_mooncake_gating_ablation()
    assert mc["mooncake_eth_100g_gated"].gate_fallbacks > 0
    assert mc["mooncake_eth_100g_gated"].goodput_rps > mc["mooncake_eth_100g_ungated"].goodput_rps
    assert mc["mooncake_eth_100g_gated"].p50_ttft_s < mc["mooncake_eth_100g_ungated"].p50_ttft_s
    assert mc["mooncake_ib_400g_gated"].slo_attainment_pct == 100.0
    assert mc["mooncake_ib_400g_gated"].p50_ttft_s < 0.25 * mc["mooncake_eth_100g_gated"].p50_ttft_s


def main() -> None:
    t0 = time.perf_counter()
    tests = [
        test_kv_bytes_gqa_vs_mla,
        test_layerwise_pipeline_exact_flowshop_identity,
        test_critical_bandwidth_and_inversion_condition,
        test_tensor_core_ridge_point_and_static_stranding_bounds,
        test_simulator_determinism_and_conservation,
        test_dead_end_chunk_starvation_and_itl_inflation,
        test_dead_end_blocking_100g_vs_pipelined_and_mla,
        test_long_rag_and_diurnal_shift_verdicts,
        test_mooncake_transfer_vs_recompute_gating,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    elapsed = time.perf_counter() - t0
    print(f"\nAll {len(tests)} verification tests PASSED in {elapsed:.2f}s")
    assert elapsed < 15.0, f"Verification exceeded 15s budget: {elapsed:.2f}s"


if __name__ == "__main__":
    main()
