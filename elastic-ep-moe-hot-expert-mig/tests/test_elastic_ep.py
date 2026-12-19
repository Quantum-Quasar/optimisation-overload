"""Unit and numerical-parity tests for `elastic-ep-moe-hot-expert-mig/`."""

from pathlib import Path
import sys
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

import simulator as sim


def test_replicated_expert_exact_numerical_parity():
    for n_tokens in [255, 256, 257]:
        res = sim.verify_replicated_expert_numerical_parity(
            n_tokens=n_tokens, d_model=64, d_ffn=32, n_replicas=4, seed=42
        )
        assert res["tokens_in"] == n_tokens
        assert res["tokens_out"] == n_tokens
        assert res["max_abs_diff"] == 0.0


def test_waterfill_routing_conserves_tokens_and_minimizes_peak():
    loads = np.zeros(8, dtype=np.int64)
    loads[0] = 200  # Hot expert
    loads[1:] = 10
    # Expert 0 replicated across GPUs 0, 1, 2, 3
    replicas = [[0, 1, 2, 3], [0], [1], [2], [3], [1], [2], [3]]
    gpu_loads = sim.route_tokens_waterfill(loads, replicas, num_gpus=4)
    assert int(np.sum(gpu_loads)) == int(np.sum(loads))
    # Peak GPU load should be balanced to ceil(270 / 4) = 68
    assert int(np.max(gpu_loads)) == 68
    assert int(np.min(gpu_loads)) == 67


def test_zero_downtime_handoff_beats_stop_the_world():
    timings = sim.compute_handoff_and_copy_times()
    assert timings["elastic_handoff_ms"] == pytest.approx(0.11, abs=1e-9)
    assert timings["stw_total_stall_ms"] > 57.0
    assert timings["handoff_speedup_vs_stw_x"] > 520.0
    assert timings["fg_guaranteed_bw_gbps"] == pytest.approx(78.2, abs=1e-6)


def test_end_to_end_trace_dominates_all_baselines():
    trace = sim.generate_moe_routing_trace(num_steps=120, seed=2026)
    res = sim.run_all_policies(trace)
    el, f1, f2, f3 = res["elastic_pred"], res["f1_static"], res["f2_stw"], res["f3_reactive"]

    assert el.hbm_cap_respected
    assert el.mean_itl_ms < 25.0
    assert el.mean_itl_ms < f1.mean_itl_ms / 2.0
    assert el.p99_itl_ms < f2.p99_itl_ms / 3.5
    assert el.total_migrations < f3.total_migrations / 3.5
    assert el.sla_violations < f1.sla_violations
    assert el.sla_violations < f2.sla_violations
    assert el.sla_violations < f3.sla_violations
