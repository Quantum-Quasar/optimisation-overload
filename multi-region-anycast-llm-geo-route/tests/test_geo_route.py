"""Unit and parity tests for Wave 59 Lab 2: multi-region-anycast-llm-geo-route."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import GeoConfig, generate_workload, run_benchmark, simulate_geo_policy


def test_workload_generation_respects_config() -> None:
    cfg = GeoConfig(n_requests=500)
    reqs = generate_workload(cfg, seed=12)
    assert len(reqs) == 500
    assert all(0 <= r.origin_region < len(cfg.regions) for r in reqs)
    assert all(reqs[i].arrival_ms <= reqs[i + 1].arrival_ms for i in range(len(reqs) - 1))


def test_joint_and_po2_achieve_high_slo_and_low_p99() -> None:
    res = run_benchmark(seed=42)
    joint = res["Joint-RTT-Queue-Prefix-Router"]
    po2 = res["Power-of-Two-CacheAware-Anycast"]
    assert joint.slo_attainment_pct >= 99.5
    assert po2.slo_attainment_pct >= 99.5
    assert joint.p99_ttft_ms < 260.0
    assert po2.p99_ttft_ms < 260.0


def test_geonearest_collapses_under_regional_burst() -> None:
    res = run_benchmark(seed=42)
    geo = res["Geo-Nearest-BGP-Anycast"]
    assert geo.slo_attainment_pct < 55.0
    assert geo.max_region_util_pct > 100.0
    assert geo.p99_ttft_ms > 5000.0


def test_least_queue_destroys_prefix_locality_and_inflates_wan() -> None:
    res = run_benchmark(seed=42)
    joint = res["Joint-RTT-Queue-Prefix-Router"]
    lq = res["Global-Least-Queue-NoRTT"]
    assert lq.mean_wan_rtt_ms > joint.mean_wan_rtt_ms * 2.0
    assert lq.prefix_hit_rate_pct < joint.prefix_hit_rate_pct - 20.0
    assert lq.mean_ttft_ms > joint.mean_ttft_ms * 1.7


def test_hash_sticky_inflates_wan_and_tail_latency() -> None:
    res = run_benchmark(seed=42)
    joint = res["Joint-RTT-Queue-Prefix-Router"]
    sticky = res["Hash-Sticky-Prefix-Only"]
    assert sticky.prefix_hit_rate_pct == 100.0
    assert sticky.mean_wan_rtt_ms > joint.mean_wan_rtt_ms * 2.0
    assert sticky.p99_ttft_ms > joint.p99_ttft_ms * 1.4


def test_determinism_across_repeated_runs() -> None:
    cfg = GeoConfig(n_requests=600)
    reqs = generate_workload(cfg, seed=7)
    m1 = simulate_geo_policy("Joint-RTT-Queue-Prefix-Router", reqs, cfg, seed=7)
    m2 = simulate_geo_policy("Joint-RTT-Queue-Prefix-Router", reqs, cfg, seed=7)
    assert m1 == m2
