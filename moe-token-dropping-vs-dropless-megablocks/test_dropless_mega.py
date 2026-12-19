"""Pytest test suite for Dropless Block-Sparse MegaBlocks vs Token-Dropping Capacity Factor."""

from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path
import numpy as np

from sim import (
    MoEConfig,
    eval_dropless_megablocks,
    eval_fixed_cf,
    eval_naive_dense_max_expert,
    find_crossover_skew,
    generate_zipf_expert_loads,
    run_benchmark_suite,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def test_megablocks_zero_drop_and_tile_padding_upper_bound() -> None:
    """MegaBlocks drops 0 tokens and never exceeds (B_tile - 1) * E padding slots."""
    cfg = MoEConfig()
    for E in (64, 128, 256):
        for s in (0.0, 0.6, 1.2, 1.8):
            loads = generate_zipf_expert_loads(E, cfg.total_assignments, s, cfg.seed)
            res = eval_dropless_megablocks(cfg, loads, s)
            assert res.dropped_tokens == 0
            assert res.drop_rate_pct == 0.0
            assert res.processed_tokens == cfg.total_assignments
            assert res.padding_waste_slots <= (cfg.b_tile - 1) * E
            assert res.padded_slots == cfg.total_assignments + res.padding_waste_slots


def test_cf_token_conservation_and_skew_drop_lower_bound() -> None:
    """Fixed-CF obeys processed + dropped == total and drops at least max(0, n_max - C)."""
    cfg = MoEConfig()
    for E in (64, 128, 256):
        for s in (0.0, 0.8, 1.4, 1.8):
            loads = generate_zipf_expert_loads(E, cfg.total_assignments, s, cfg.seed)
            n_max = int(loads.max())
            for cf in (1.00, 1.25, 1.50):
                C = int(math.ceil(cf * cfg.total_assignments / float(E)))
                res = eval_fixed_cf(cfg, loads, s, cf)
                assert res.processed_tokens + res.dropped_tokens == cfg.total_assignments
                assert res.dropped_tokens >= max(0, n_max - C)
                if n_max <= C:
                    assert res.dropped_tokens == 0
                else:
                    assert res.dropped_tokens > 0


def test_crossover_skew_threshold_and_high_skew_dominance() -> None:
    """DropLess-MegaOpt crosses over at low skew (s* <= 0.15) and dominates for all s >= 0.4."""
    cfg = MoEConfig()
    suite = run_benchmark_suite(cfg)
    for E in (64, 128, 256):
        assert find_crossover_skew(cfg, E, 1.00) <= 0.15
        assert find_crossover_skew(cfg, E, 1.25) <= 0.15
        for s in (0.4, 0.8, 1.2, 1.6, 1.8):
            r_mega = suite[(E, s)]["megablocks"]
            assert r_mega.quality_adjusted_cost < suite[(E, s)]["cf_100"].quality_adjusted_cost
            assert r_mega.quality_adjusted_cost < suite[(E, s)]["cf_125"].quality_adjusted_cost
            assert r_mega.quality_adjusted_cost < suite[(E, s)]["dense_max"].quality_adjusted_cost


def test_megablocks_beats_cf125_in_raw_flops_at_e64() -> None:
    """At E=64, DropLess-MegaOpt uses strictly fewer raw FLOPs than Fixed CF=1.25 at every skew."""
    cfg = MoEConfig()
    suite = run_benchmark_suite(cfg)
    for s in (0.0, 0.4, 0.8, 1.2, 1.6, 1.8):
        r_mega = suite[(64, s)]["megablocks"]
        r_cf125 = suite[(64, s)]["cf_125"]
        assert r_mega.actual_tflops < r_cf125.actual_tflops
        assert r_mega.effective_latency_ms < r_cf125.effective_latency_ms


def test_naive_dense_max_padding_blowup_under_skew() -> None:
    """Naive dense max-expert padding explodes >30x FLOPs at E=64 and >130x at E=256 (s=1.8)."""
    cfg = MoEConfig()
    suite = run_benchmark_suite(cfg)
    assert suite[(64, 1.8)]["dense_max"].compute_overhead_ratio > 30.0
    assert suite[(128, 1.8)]["dense_max"].compute_overhead_ratio > 60.0
    assert suite[(256, 1.8)]["dense_max"].compute_overhead_ratio > 130.0
    # MegaBlocks stays <1.8x even at E=256, s=1.8
    assert suite[(256, 1.8)]["megablocks"].compute_overhead_ratio < 1.80


def test_graveyard_oversized_tile_padding_explosion() -> None:
    """Oversized tile B=512 violates the low-overhead regime at E=256 (>4x FLOP overhead)."""
    cfg = MoEConfig()
    suite = run_benchmark_suite(cfg)
    r_b128 = suite[(256, 1.2)]["megablocks"]
    r_b512 = suite[(256, 1.2)]["mega_b512"]
    assert r_b512.compute_overhead_ratio > 4.0
    assert r_b128.compute_overhead_ratio < 1.8
    assert r_b512.actual_tflops > 2.5 * r_b128.actual_tflops


def test_determinism_across_repeated_runs() -> None:
    """Zipfian routing and policy evaluations are bit-exact deterministic."""
    cfg = MoEConfig()
    l1 = generate_zipf_expert_loads(128, cfg.total_assignments, 1.2, cfg.seed)
    l2 = generate_zipf_expert_loads(128, cfg.total_assignments, 1.2, cfg.seed)
    assert np.array_equal(l1, l2)
    r1 = eval_dropless_megablocks(cfg, l1, 1.2)
    r2 = eval_dropless_megablocks(cfg, l2, 1.2)
    assert r1.actual_tflops == r2.actual_tflops
    assert r1.padded_slots == r2.padded_slots


def test_lean4_proofs_pure_and_passing() -> None:
    """Lean 4 proofs compile cleanly with pure Init, >=8 theorems, 0 sorry, 0 custom axioms."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())
    assert not re.search(r"\bimport\s+Mathlib\b", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\baxiom\b", code_only)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
