"""Thorough pytest suite for `moe-offload-expert-prefetch-pcie` (Wave 28)."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    INTERCONNECTS,
    MoEModelConfig,
    _generate_predictions,
    _simulate_policy,
    generate_moe_routing_trace,
    run_simulation,
)


def test_interconnect_transfer_time_monotonicity():
    cfg = MoEModelConfig()
    t4 = cfg.xfer_ms_per_expert(INTERCONNECTS["PCIe-Gen4"])
    t5 = cfg.xfer_ms_per_expert(INTERCONNECTS["PCIe-Gen5"])
    tc = cfg.xfer_ms_per_expert(INTERCONNECTS["CXL-3.1"])
    assert t4 == pytest.approx(2.0)
    assert t5 == pytest.approx(1.0)
    assert tc == pytest.approx(0.5)
    assert t4 > cfg.layer_compute_ms > t5 > tc


def test_four_way_policy_ordering_across_all_interconnects():
    res = run_simulation(seed=42)
    for ic in ("PCIe-Gen4", "PCIe-Gen5", "CXL-3.1"):
        by_name = {r["policy_name"]: r for r in res["interconnect_sweep"][ic]}
        assert (
            by_name["SpecPrefetch-MoEOffload"]["throughput_tok_per_s"]
            > by_name["LRU-Only-Cache"]["throughput_tok_per_s"]
            > by_name["Sync-OnDemand-Offload"]["throughput_tok_per_s"]
            > by_name["Naive-FullLayer-Prefetch"]["throughput_tok_per_s"]
        )


def test_lfu_recency_hybrid_beats_pure_lru_hit_rate():
    res = run_simulation(seed=42)
    g3 = res["graveyard_probes"]["G3_lru_only_cache_pollution"]
    assert g3["hyb_hit_rate"] > g3["lru_hit_rate"] + 0.05


def test_spec_prefetch_stall_decreases_monotonically_with_accuracy():
    cfg = MoEModelConfig()
    routed, _ = generate_moe_routing_trace(cfg, num_tokens=100, seed=7)
    stalls = []
    for acc in (0.25, 0.55, 0.85, 0.98):
        preds = _generate_predictions(routed, cfg.experts_per_layer, accuracy=acc, seed=17)
        m = _simulate_policy(cfg, routed, preds, "PCIe-Gen5", 48.0, "SpecPrefetch-MoEOffload")
        stalls.append(m.exposed_stall_ms_per_layer)
    assert stalls == sorted(stalls, reverse=True)


def test_graveyard_g1_naive_full_layer_saturation():
    res = run_simulation(seed=42)
    g1 = res["graveyard_probes"]["G1_naive_full_layer_prefetch"]
    assert g1["naive_pcie_gb_per_tok"] > 60.0
    assert g1["slowdown_vs_spec"] > 20.0


def test_graveyard_g2_low_accuracy_loses_to_plain_lru():
    res = run_simulation(seed=42)
    g2 = res["graveyard_probes"]["G2_low_accuracy_predictor_25pct"]
    gen5_lru = next(
        r for r in res["interconnect_sweep"]["PCIe-Gen5"] if r["policy_name"] == "LRU-Only-Cache"
    )
    assert g2["low_acc_tps"] < gen5_lru["throughput_tok_per_s"]
    assert g2["stall_inflation"] > 4.0


def test_cxl31_recovers_over_95_percent_ideal_hbm():
    res = run_simulation(seed=42)
    cxl_spec = next(
        r for r in res["interconnect_sweep"]["CXL-3.1"] if r["policy_name"] == "SpecPrefetch-MoEOffload"
    )
    assert cxl_spec["efficiency_vs_ideal_hbm"] > 0.95
    assert cxl_spec["exposed_stall_ms_per_layer"] < 0.10


def test_lean_proofs_hygiene_and_theorem_count():
    raw = (LAB_DIR / "proofs.lean").read_text()
    clean = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    clean = re.sub(r"--.*", "", clean)
    assert "sorry" not in clean
    assert "import Mathlib" not in clean
    assert "axiom " not in clean
    theorems = re.findall(r"\btheorem\s+\w+", clean)
    assert len(theorems) >= 8
