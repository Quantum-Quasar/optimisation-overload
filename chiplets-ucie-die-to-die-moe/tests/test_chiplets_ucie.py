"""Unit and numerical-parity tests for chiplets-ucie-die-to-die-moe."""

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    ChipletArchConfig,
    chiplet_degree,
    compute_profile_stats,
    generate_zipf_coact_routing,
    place_experts_corner_zipf,
    place_experts_modulo,
    place_experts_shoreline_coact,
    simulate_chiplet_moe,
    verify_functional_parity_fp64,
)


def test_fp64_exact_parity():
    err = verify_functional_parity_fp64(batch_size=32, num_experts=16, d_model=64, d_ff=32)
    assert err < 1e-12


def test_chiplet_degrees_2x4():
    # Corners: 0, 3, 4, 7 have degree 2; interior: 1, 2, 5, 6 have degree 3
    for cid in [0, 3, 4, 7]:
        assert chiplet_degree(cid, 2, 4) == 2
    for cid in [1, 2, 5, 6]:
        assert chiplet_degree(cid, 2, 4) == 3


def test_shoreline_coact_capacity_and_colocation():
    cfg = ChipletArchConfig()
    routes, _, _ = generate_zipf_coact_routing(128, cfg.num_experts, cfg.top_k, 1.2, seed=42)
    pop, coact = compute_profile_stats(routes, cfg.num_experts)
    mapping = place_experts_shoreline_coact(cfg, pop, coact)
    assert len(mapping) == cfg.num_experts
    counts = np.bincount(mapping, minlength=cfg.num_chiplets)
    assert np.all(counts == cfg.experts_per_chiplet)


def test_dedup_strictly_reduces_traffic():
    cfg = ChipletArchConfig()
    routes, _, src = generate_zipf_coact_routing(128, cfg.num_experts, cfg.top_k, 1.2, seed=42)
    pop, coact = compute_profile_stats(routes, cfg.num_experts)
    mapping = place_experts_shoreline_coact(cfg, pop, coact)
    r_dedup = simulate_chiplet_moe(cfg, routes, src, mapping, dedup_tokens=True, overlap_comm_compute=False)
    r_raw = simulate_chiplet_moe(cfg, routes, src, mapping, dedup_tokens=False, overlap_comm_compute=False)
    assert r_dedup["total_cross_die_bytes"] < r_raw["total_cross_die_bytes"]
    assert r_dedup["max_link_bytes"] < r_raw["max_link_bytes"]


def test_novel_beats_all_falsified_baselines():
    cfg = ChipletArchConfig()
    routes, _, src = generate_zipf_coact_routing(128, cfg.num_experts, cfg.top_k, 1.2, seed=42)
    pop, coact = compute_profile_stats(routes, cfg.num_experts)
    m_coact = place_experts_shoreline_coact(cfg, pop, coact)
    m_corner = place_experts_corner_zipf(cfg)
    m_mod = place_experts_modulo(cfg)

    r_novel = simulate_chiplet_moe(cfg, routes, src, m_coact, True, True, True)
    r_corner = simulate_chiplet_moe(cfg, routes, src, m_corner, False, False, True)
    r_mod = simulate_chiplet_moe(cfg, routes, src, m_mod, False, False, True)
    r_std = simulate_chiplet_moe(cfg, routes, src, m_mod, False, False, False)

    assert r_novel["total_us"] < r_corner["total_us"]
    assert r_novel["total_us"] < r_mod["total_us"]
    assert r_novel["total_us"] < r_std["total_us"]


def test_deterministic_reproducibility():
    cfg = ChipletArchConfig()
    r1, w1, s1 = generate_zipf_coact_routing(64, seed=7)
    r2, w2, s2 = generate_zipf_coact_routing(64, seed=7)
    assert np.array_equal(r1, r2)
    assert np.allclose(w1, w2)
    assert np.array_equal(s1, s2)
