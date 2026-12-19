"""Unit and parity tests for `uec-ultra-ethernet-packet-spray/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import (
    FabricConfig,
    run_all_benchmarks,
    simulate_ecmp_vs_spray_fabric,
    simulate_incast_congestion_control,
    simulate_ooo_bitmap_assembly,
)


def test_ooo_bitmap_exact_assembly_multiple_seeds() -> None:
    for seed in (1, 7, 42, 99):
        mismatches, bits, ok = simulate_ooo_bitmap_assembly(num_packets=256, seed=seed)
        assert ok is True
        assert bits == 256
        assert mismatches == 0


def test_spray_beats_ecmp_under_degraded_links() -> None:
    cfg = FabricConfig(degraded_path_count=4, degraded_path_factor=0.25, seed=42)
    res = simulate_ecmp_vs_spray_fabric(cfg)
    assert res["UEC-Spray-Bitmap-OoO"].fct_p99_us < res["Static-ECMP-Hash-5Tuple"].fct_p99_us
    assert res["UEC-Spray-Bitmap-OoO"].bisection_util > 0.90
    assert res["Static-ECMP-Hash-5Tuple"].bisection_util < 0.40


def test_nscc_beats_pfc_gobackn_under_incast() -> None:
    cfg = FabricConfig(incast_fanin=64, seed=42)
    res = simulate_incast_congestion_control(cfg)
    assert res["UEC-NSCC-Trim-Pacer"].fct_p99_us < res["RoCEv2-PFC-GoBackN"].fct_p99_us
    assert res["UEC-NSCC-Trim-Pacer"].victim_stall_us == 0.0
    assert res["RoCEv2-PFC-GoBackN"].victim_stall_us > 100.0
    assert res["UEC-NSCC-Trim-Pacer"].retransmit_ratio < res["RoCEv2-PFC-GoBackN"].retransmit_ratio / 10.0


def test_deterministic_reproducibility() -> None:
    r1 = run_all_benchmarks(FabricConfig(seed=123))
    r2 = run_all_benchmarks(FabricConfig(seed=123))
    assert r1["spray"] == r2["spray"]
    assert r1["ecmp"] == r2["ecmp"]
    assert r1["nscc"] == r2["nscc"]
    assert r1["pfc"] == r2["pfc"]


def test_high_drop_rate_amplifies_gobackn_collapse() -> None:
    cfg = FabricConfig(seed=42)
    low_drop = simulate_incast_congestion_control(cfg, drop_rate_under_incast=0.005)
    high_drop = simulate_incast_congestion_control(cfg, drop_rate_under_incast=0.03)
    assert high_drop["RoCEv2-PFC-GoBackN"].fct_p99_us > low_drop["RoCEv2-PFC-GoBackN"].fct_p99_us
    assert high_drop["UEC-NSCC-Trim-Pacer"].fct_p99_us < high_drop["RoCEv2-PFC-GoBackN"].fct_p99_us
