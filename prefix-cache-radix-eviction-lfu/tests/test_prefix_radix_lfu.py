"""Pytest suite for Wave 76 Lab 1: prefix-cache-radix-eviction-lfu."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from simulator import (
    CacheHardwareSpec,
    H100_AGENT_CACHE_SPEC,
    evaluate_all_eviction_policies,
)


def test_exact_kv_fp64_parity_and_capacity_invariant() -> None:
    res = evaluate_all_eviction_policies(H100_AGENT_CACHE_SPEC, seed=7601)
    for m in res.values():
        assert m.max_kv_fp64_err < 1e-13
        assert m.max_used_pages <= m.capacity_pages
        assert m.dangling_children == 0


def test_radix_decayed_lfu_lru_beats_all_dead_ends() -> None:
    res = evaluate_all_eviction_policies(H100_AGENT_CACHE_SPEC, seed=7601)
    h = res["radix_decayed_lfu_lru"]
    assert h.prefix_hit_rate > res["d1_pure_lru"].prefix_hit_rate
    assert h.prefix_hit_rate > res["d2_pure_lfu"].prefix_hit_rate
    assert h.prefix_hit_rate > res["d3_flat_hash_lru"].prefix_hit_rate
    assert h.swiss_cheese_holes == 0


def test_subtree_cost_radix_pin_is_strict_best() -> None:
    res = evaluate_all_eviction_policies(H100_AGENT_CACHE_SPEC, seed=7601)
    pin = res["subtree_cost_radix_pin"]
    h = res["radix_decayed_lfu_lru"]
    assert pin.prefix_hit_rate > h.prefix_hit_rate
    assert pin.total_prefill_ms < h.total_prefill_ms
    assert pin.hot_agent_hit_rate > 0.85
    assert pin.new_active_hit_rate > 0.80


def test_d2_pure_lfu_suffers_frequency_fossilization() -> None:
    res = evaluate_all_eviction_policies(H100_AGENT_CACHE_SPEC, seed=7601)
    d2 = res["d2_pure_lfu"]
    pin = res["subtree_cost_radix_pin"]
    assert d2.new_active_hit_rate < pin.new_active_hit_rate - 0.25


def test_d3_flat_hash_lru_causes_swiss_cheese_holes() -> None:
    res = evaluate_all_eviction_policies(H100_AGENT_CACHE_SPEC, seed=7601)
    d3 = res["d3_flat_hash_lru"]
    assert d3.swiss_cheese_holes >= 100
    assert res["radix_decayed_lfu_lru"].swiss_cheese_holes == 0


def test_tighter_cache_regime_preserves_dominance() -> None:
    tight = CacheHardwareSpec(
        name="Tight-128pg",
        capacity_pages=128,
        tokens_per_page=64,
        prefill_ms_per_page=0.45,
    )
    res = evaluate_all_eviction_policies(tight, seed=7601)
    assert res["subtree_cost_radix_pin"].prefix_hit_rate > res["d1_pure_lru"].prefix_hit_rate
    assert res["subtree_cost_radix_pin"].prefix_hit_rate > res["d2_pure_lfu"].prefix_hit_rate


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run(
        [lean_bin, os.path.join(LAB_DIR, "proofs.lean")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
