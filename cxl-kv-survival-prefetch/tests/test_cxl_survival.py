"""Unit and invariant tests for `cxl-kv-survival-prefetch`."""

from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from hardware_fabric import default_cxl31_c2c_profile
from policies import (
    LFUPolicy,
    LRUPolicy,
    LookaheadCNBeladyPolicy,
    OracleBeladyOPTPolicy,
    StaticDepthPrefetchPolicy,
    SurvPrefetchCXLPolicy,
)
from simulator import simulate_trace
from survival_model import OnlineSurvivalEstimator
from workloads import WorkloadConfig, generate_trace


def test_fabric_latency_and_bandwidth_dominance():
    fabric = default_cxl31_c2c_profile()
    assert fabric.c2c.read_bw_gbps == 900.0
    assert fabric.cxl.read_bw_gbps == 128.0
    assert fabric.nvme.read_bw_gbps == 28.0

    t_c2c = fabric.fetch_time_us("c2c")
    t_cxl = fabric.fetch_time_us("cxl")
    t_nvme = fabric.fetch_time_us("nvme")
    assert 0.0 < t_c2c < t_cxl < t_nvme

    p_star = fabric.prefetch_break_even_prob("cxl", "c2c")
    p_nvme = fabric.nvme_admission_threshold()
    assert 0.0 < p_star < 1.0
    assert 0.0 < p_nvme < 1.0


def test_survival_estimator_zero_reuse_decays():
    est = OnlineSurvivalEstimator(mode="weibull")
    for step in range(200):
        est.observe(block_id=step, step=step)
    # With 0% repeats globally, newly seen block should have tiny predicted reuse prob
    p = est.conditional_reuse_prob(block_id=199, current_step=200)
    assert est.global_repeat_rate() == 0.0
    assert p < 0.05


def test_survival_estimator_burst_higher_than_cold():
    est = OnlineSurvivalEstimator(mode="weibull")
    # Repeatedly touch block 7 every 4 steps
    for step in range(0, 80, 4):
        est.observe(block_id=7, step=step)
    # Cold block seen only once long ago
    est.observe(block_id=999, step=0)
    p_hot = est.conditional_reuse_prob(block_id=7, current_step=80)
    p_cold = est.conditional_reuse_prob(block_id=999, current_step=80)
    assert p_hot > p_cold


def test_simulator_invariants_and_determinism():
    fabric = default_cxl31_c2c_profile(c2c_cap=16, cxl_cap=64, nvme_cap=512)
    trace = generate_trace(WorkloadConfig(name="zipf", context_tokens=262144, num_events=400, seed=7))
    r1 = simulate_trace(trace, fabric, SurvPrefetchCXLPolicy(), workload_name="zipf", context_tokens=262144)
    r2 = simulate_trace(trace, fabric, SurvPrefetchCXLPolicy(), workload_name="zipf", context_tokens=262144)
    assert r1 == r2
    assert r1.total_events == 400
    assert 0.0 <= r1.c2c_hit_rate <= 1.0
    assert 0.0 <= r1.slo_attainment <= 1.0


def test_zero_reuse_eliminates_nvme_writes():
    fabric = default_cxl31_c2c_profile(c2c_cap=32, cxl_cap=128, nvme_cap=4096)
    trace = generate_trace(WorkloadConfig(name="zero_reuse", context_tokens=1048576, num_events=600, seed=42))
    r_lru = simulate_trace(trace, fabric, LRUPolicy(), workload_name="zero_reuse", context_tokens=1048576)
    r_surv = simulate_trace(trace, fabric, SurvPrefetchCXLPolicy(), workload_name="zero_reuse", context_tokens=1048576)
    assert r_lru.nvme_written_blocks > 0
    assert r_surv.nvme_written_blocks == 0


def test_survprefetch_beats_lru_and_exponential_on_burst():
    fabric = default_cxl31_c2c_profile(c2c_cap=32, cxl_cap=128, nvme_cap=4096)
    trace = generate_trace(WorkloadConfig(name="rag_burst", context_tokens=1048576, num_events=1200, seed=101))
    r_lru = simulate_trace(trace, fabric, LRUPolicy(), workload_name="rag_burst", context_tokens=1048576)
    r_exp = simulate_trace(
        trace, fabric,
        SurvPrefetchCXLPolicy(name="SurvPrefetch-Exp", survival_mode="exponential"),
        workload_name="rag_burst", context_tokens=1048576,
    )
    r_weib = simulate_trace(trace, fabric, SurvPrefetchCXLPolicy(), workload_name="rag_burst", context_tokens=1048576)
    assert r_weib.mean_latency_us < r_lru.mean_latency_us
    assert r_weib.c2c_hit_rate > r_exp.c2c_hit_rate


def test_gating_prevents_adversarial_and_static_blowup():
    fabric = default_cxl31_c2c_profile(c2c_cap=32, cxl_cap=128, nvme_cap=4096)
    adv_trace = generate_trace(
        WorkloadConfig(name="adversarial", context_tokens=1048576, num_events=1200, seed=42, adversarial_noise=0.80)
    )
    r_ungated = simulate_trace(
        adv_trace, fabric,
        SurvPrefetchCXLPolicy(enable_gating=False, adversarial_noise=0.80, max_queue_depth=4),
        workload_name="adversarial", context_tokens=1048576,
    )
    r_gated = simulate_trace(
        adv_trace, fabric,
        SurvPrefetchCXLPolicy(enable_gating=True, adversarial_noise=0.80),
        workload_name="adversarial", context_tokens=1048576,
    )
    assert r_gated.p99_latency_us < r_ungated.p99_latency_us
    assert r_gated.gate_throttled_steps > 0

    rag_trace = generate_trace(WorkloadConfig(name="rag_burst", context_tokens=1048576, num_events=1200, seed=101))
    r_static = simulate_trace(rag_trace, fabric, StaticDepthPrefetchPolicy(depth=8), workload_name="rag_burst", context_tokens=1048576)
    assert r_static.slo_attainment < 0.25


def test_all_core_policies_run_cleanly():
    fabric = default_cxl31_c2c_profile()
    trace = generate_trace(WorkloadConfig(name="zipf", context_tokens=131072, num_events=300, seed=42))
    policies = [
        LRUPolicy(),
        LFUPolicy(),
        LookaheadCNBeladyPolicy(),
        OracleBeladyOPTPolicy(),
        SurvPrefetchCXLPolicy(),
    ]
    for pol in policies:
        res = simulate_trace(trace, fabric, pol, workload_name="zipf", context_tokens=131072)
        assert res.total_events == 300
