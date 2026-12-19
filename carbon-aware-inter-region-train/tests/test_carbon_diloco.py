"""Unit and parity tests for carbon-aware-inter-region-train."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import REGIONS, generate_carbon_trace, simulate_all


def test_deterministic_reproducibility():
    assert simulate_all(168, 20261218) == simulate_all(168, 20261218)


def test_five_continent_trace_bounds():
    trace = generate_carbon_trace(168, 20261218)
    assert len(trace) == 168
    assert all(len(row) == len(REGIONS) == 5 for row in trace)
    assert all(v >= 20.0 for row in trace for v in row)


def test_waterfill_diloco_cuts_carbon_over_55_pct():
    res = simulate_all()
    a1 = res["algo1_waterfill_diloco"]
    ref = res["ref_static_single_region"]
    assert a1.migration_downtime_hours == 0.0
    assert a1.carbon_intensity_g_per_gpu_hr < 0.45 * ref.carbon_intensity_g_per_gpu_hr


def test_bw_adaptive_caps_comm_overhead_under_5_pct():
    res = simulate_all()
    a1 = res["algo1_waterfill_diloco"]
    a2 = res["algo2_bw_adaptive"]
    assert a2.comm_overhead_pct <= 4.6
    assert a2.effective_mfu_pct > a1.effective_mfu_pct
    assert a2.total_wan_tb < a1.total_wan_tb


def test_f1_checkpoint_migration_burns_downtime():
    res = simulate_all()
    f1 = res["f1_ckpt_migrate"]
    a2 = res["algo2_bw_adaptive"]
    assert f1.migration_downtime_hours > 15.0
    assert f1.total_useful_gpu_hours < a2.total_useful_gpu_hours


def test_f2_geo_sync_ddp_collapses_mfu():
    res = simulate_all()
    f2 = res["f2_geo_sync_ddp"]
    assert f2.effective_mfu_pct < 2.0
    assert f2.comm_overhead_pct > 95.0
