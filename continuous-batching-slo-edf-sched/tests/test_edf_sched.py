"""Unit and parity tests for continuous-batching-slo-edf-sched."""

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    ServerConfig,
    generate_bursty_workload,
    simulate_scheduler,
)


def test_chunked_prefill_protects_tpot_vs_monolithic():
    cfg = ServerConfig()
    wl = generate_bursty_workload(num_requests=100, burst_intensity=1.0, seed=42)
    fcfs = simulate_scheduler(wl, cfg, "fcfs_monolithic")
    edf = simulate_scheduler(wl, cfg, "edf_chunked")
    assert fcfs["p99_max_tpot_ms"] > 100.0
    assert edf["p99_max_tpot_ms"] < 40.0
    assert edf["goodput_pct"] > fcfs["goodput_pct"] + 30.0


def test_edf_beats_fifo_under_mixed_deadlines():
    cfg = ServerConfig()
    wl = generate_bursty_workload(num_requests=160, burst_intensity=1.0, seed=42)
    fifo = simulate_scheduler(wl, cfg, "fifo_chunked")
    edf = simulate_scheduler(wl, cfg, "edf_chunked")
    assert edf["goodput_pct"] > fifo["goodput_pct"]


def test_admission_control_prevents_overload_collapse():
    cfg = ServerConfig()
    wl = generate_bursty_workload(num_requests=180, burst_intensity=2.0, seed=43)
    unbounded = simulate_scheduler(wl, cfg, "edf_chunked")
    admitted = simulate_scheduler(wl, cfg, "edf_admission")
    assert admitted["goodput_pct"] > unbounded["goodput_pct"] + 15.0
    assert admitted["rejected"] > 0


def test_goodput_conservation_invariant():
    cfg = ServerConfig()
    wl = generate_bursty_workload(num_requests=80, burst_intensity=1.5, seed=7)
    for pol in ("fcfs_monolithic", "fifo_chunked", "edf_chunked", "edf_admission"):
        m = simulate_scheduler(wl, cfg, pol)
        assert m["goodput_reqs"] <= m["completed"] <= m["total_requests"]
        assert m["completed"] + m["rejected"] == m["total_requests"]


def test_deterministic_reproducibility():
    cfg = ServerConfig()
    wl1 = generate_bursty_workload(num_requests=60, burst_intensity=1.4, seed=99)
    wl2 = generate_bursty_workload(num_requests=60, burst_intensity=1.4, seed=99)
    r1 = simulate_scheduler(wl1, cfg, "edf_admission")
    r2 = simulate_scheduler(wl2, cfg, "edf_admission")
    assert r1 == r2
