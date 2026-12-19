"""Pytest suite (>=6 thorough tests) for `fsdp2-dtensor-comm-overlap-sched`."""

from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    ClusterSpec,
    H100_HBM_GB,
    run_benchmark_matrix,
    select_fsdp2_prefetch_opt,
    simulate_fsdp1_flatparam,
    simulate_fsdp2_depth,
    simulate_naive_full_prefetch,
    standard_models,
)


def _get_model(name: str):
    return {m.name: m for m in standard_models()}[name]


def test_deterministic_reproducibility():
    m1 = run_benchmark_matrix()
    m2 = run_benchmark_matrix()
    assert m1 == m2
    assert len(m1) == 7


def test_sharded_memory_scales_inversely_with_gpu_count():
    m70 = _get_model("70B")
    r64 = simulate_fsdp2_depth(m70, ClusterSpec(num_gpus=64), k=1)
    r256 = simulate_fsdp2_depth(m70, ClusterSpec(num_gpus=256), k=1)
    r1024 = simulate_fsdp2_depth(m70, ClusterSpec(num_gpus=1024), k=1)
    assert abs(r64.static_hbm_gb / r256.static_hbm_gb - 4.0) < 1e-3
    assert abs(r256.static_hbm_gb / r1024.static_hbm_gb - 4.0) < 1e-3
    assert r1024.peak_hbm_gb < r256.peak_hbm_gb < r64.peak_hbm_gb


def test_prefetch_depth_monotone_stall_and_hbm():
    m70 = _get_model("70B")
    c = ClusterSpec(num_gpus=256)
    results = [simulate_fsdp2_depth(m70, c, k) for k in (0, 1, 2, 3, 4)]
    # Exposed comm is monotonically non-increasing in k
    for a, b in zip(results, results[1:]):
        assert b.exposed_comm_ms <= a.exposed_comm_ms
        assert b.step_time_ms <= a.step_time_ms
    # Transient parameter HBM strictly increases for k = 1..4
    for a, b in zip(results[1:], results[2:]):
        assert b.transient_param_hbm_gb > a.transient_param_hbm_gb
        assert b.peak_hbm_gb > a.peak_hbm_gb


def test_fsdp2_prefetch_opt_dominates_fsdp1_and_no_overlap():
    for m_name, n_gpus in [("7B", 64), ("70B", 64), ("70B", 256), ("70B", 1024), ("405B", 256), ("405B", 1024)]:
        m = _get_model(m_name)
        c = ClusterSpec(num_gpus=n_gpus)
        opt = select_fsdp2_prefetch_opt(m, c)
        fsdp1 = simulate_fsdp1_flatparam(m, c)
        no_ov = simulate_fsdp2_depth(m, c, 0)
        assert not opt.oom
        assert opt.step_time_ms < fsdp1.step_time_ms
        assert opt.step_time_ms < no_ov.step_time_ms
        assert opt.peak_hbm_gb < fsdp1.peak_hbm_gb
        assert opt.transient_param_hbm_gb < fsdp1.transient_param_hbm_gb


def test_405b_transient_hbm_savings_exceed_5x_vs_fsdp1():
    m405 = _get_model("405B")
    c = ClusterSpec(num_gpus=256)
    opt = select_fsdp2_prefetch_opt(m405, c)
    fsdp1 = simulate_fsdp1_flatparam(m405, c)
    ratio = fsdp1.transient_param_hbm_gb / opt.transient_param_hbm_gb
    assert ratio > 5.0
    assert fsdp1.peak_hbm_gb - opt.peak_hbm_gb > 15.0


def test_naive_full_prefetch_ooms_on_70b_and_405b():
    for m_name, n_gpus in [("70B", 64), ("70B", 1024), ("405B", 256), ("405B", 1024)]:
        m = _get_model(m_name)
        c = ClusterSpec(num_gpus=n_gpus)
        full = simulate_naive_full_prefetch(m, c)
        assert full.oom is True
        assert full.peak_hbm_gb > H100_HBM_GB


def test_405b_on_64_h100s_exceeds_80gb_static_sharded_state():
    m405 = _get_model("405B")
    c64 = ClusterSpec(num_gpus=64)
    res = select_fsdp2_prefetch_opt(m405, c64)
    assert res.static_hbm_gb > H100_HBM_GB
    assert res.oom is True


def test_optimal_k_stops_early_in_bandwidth_bound_regime():
    m405 = _get_model("405B")
    c = ClusterSpec(num_gpus=256)
    opt = select_fsdp2_prefetch_opt(m405, c)
    k4 = simulate_fsdp2_depth(m405, c, 4)
    assert opt.prefetch_depth < 4
    assert opt.peak_hbm_gb < k4.peak_hbm_gb
    # Marginal latency difference vs k=4 is small while saving HBM
    rel_diff_pct = 100.0 * (opt.step_time_ms - k4.step_time_ms) / opt.step_time_ms
    assert rel_diff_pct < 0.5
