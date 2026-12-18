"""Unit and numerical-parity tests for `sub100us-cpo-moe-pd/`."""

from __future__ import annotations

from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import (
    birkhoff_slot_schedule,
    compute_fabric_energy_and_switches,
    generate_zipf_moe_demand_matrix,
    guard_band_efficiency,
    pad_to_doubly_stochastic,
    run_f1_guard_band_sweep,
    run_f3_zipf_skew_sweep,
    run_moe_scale_sweep,
    run_optipipe_pd_breaks_at_probe,
    run_optipipe_pd_sweep,
    simulate_unsync_obs_drops,
    verify_birkhoff_schedule,
)


def test_birkhoff_exact_decomposition_and_zero_collisions() -> None:
    for n in (8, 16, 32):
        for alpha in (0.0, 1.2, 1.5):
            demand = generate_zipf_moe_demand_matrix(n, alpha, total_pod_volume_mb=128.0)
            padded, r_max = pad_to_doubly_stochastic(demand)
            # Every row and column sum of padded matrix equals r_max
            for i in range(n):
                assert abs(sum(padded[i]) - r_max) < 1e-9
                assert abs(sum(padded[r][i] for r in range(n)) - r_max) < 1e-9

            schedule, r_max_sched = birkhoff_slot_schedule(demand)
            assert abs(r_max_sched - r_max) < 1e-9
            res = verify_birkhoff_schedule(demand, schedule, r_max_sched)
            assert res["valid"] == 1.0
            assert res["collisions"] == 0.0
            assert res["max_demand_deficit_mb"] <= 1e-6
            assert res["weight_sum_err_mb"] <= 1e-6


def test_guard_band_monotonicity_and_f1_collapse() -> None:
    rows = run_f1_guard_band_sweep(t_guard_us=1.0)
    # Strictly increasing goodput with slot duration
    for a, b in zip(rows, rows[1:]):
        assert a["goodput_pct"] < b["goodput_pct"]
        assert a["guard_overhead_pct"] > b["guard_overhead_pct"]
    # Sub-1us slots collapse (<50% goodput, >50% overhead)
    eff_05, oh_05 = guard_band_efficiency(0.5, 1.0)
    assert abs(eff_05 - (1.0 / 3.0)) < 1e-12
    assert abs(oh_05 - (2.0 / 3.0)) < 1e-12
    assert oh_05 > 0.5


def test_f2_unsync_obs_exceeds_30pct_drops() -> None:
    res = simulate_unsync_obs_drops(num_pods=64, alpha=1.2, offered_load=0.70, num_trials=2000, seed=123)
    assert res["mc_drop_pct"] > 30.0
    assert res["analytical_drop_pct"] > 30.0
    assert abs(res["mc_drop_pct"] - res["analytical_drop_pct"]) < 1.5
    assert res["goodput_speedup_x"] > 10.0


def test_f3_uniform_tdma_wastes_over_80pct_under_zipf() -> None:
    rows = run_f3_zipf_skew_sweep(num_pods=64)
    by_alpha = {r["alpha"]: r for r in rows}
    assert by_alpha[0.0]["uniform_tdma_wasted_pct"] < 1e-9
    assert by_alpha[1.2]["uniform_tdma_wasted_pct"] > 90.0
    assert by_alpha[1.5]["uniform_tdma_wasted_pct"] > 95.0
    assert by_alpha[1.2]["speedup_vs_uniform_x"] > 15.0


def test_f4_cpo_energy_and_spine_elimination() -> None:
    spec_1k = compute_fabric_energy_and_switches(1024)
    spec_64k = compute_fabric_energy_and_switches(65536)
    assert spec_1k.clos_tiers == 2
    assert spec_64k.clos_tiers == 3
    assert spec_64k.elec_pj_per_bit == 56.5
    assert spec_64k.cpo_pj_per_bit == 4.0
    assert abs(spec_64k.energy_reduction_x - 14.125) < 1e-12
    assert spec_64k.cpo_elec_spine_switches == 0
    assert spec_64k.elec_switches == 5120


def test_scale_sweep_1k_to_64k() -> None:
    rows = run_moe_scale_sweep()
    assert [int(r["num_gpus"]) for r in rows] == [1024, 4096, 16384, 32768, 65536]
    for r in rows:
        assert r["speedup_vs_clos_x"] > 2.2
        assert r["speedup_vs_mems_x"] > 57.0
        assert r["obs_drop_pct"] > 45.0


def test_optipipe_pd_hiding_and_breaks_at() -> None:
    rows = run_optipipe_pd_sweep()
    assert len(rows) == 4
    for r in rows:
        assert r["fully_hidden_1p6t"] == 1.0
        assert r["optipipe_3p2t_exposed_us"] < r["optipipe_1p6t_exposed_us"]
        assert r["optipipe_1p6t_exposed_us"] < r["bulk_cpo_1p6t_exposed_us"] / 60.0
        assert r["optipipe_1p6t_exposed_us"] < r["clos_ib800_exposed_us"] / 150.0
        assert r["optipipe_1p6t_exposed_us"] < r["mems_10ms_exposed_us"] / 90.0

    brk = run_optipipe_pd_breaks_at_probe()
    assert abs(brk["exposed_at_boundary_us"] - 81.0) < 1e-12
    assert abs(brk["exposed_broken_us"] - 3861.0) < 1e-12
