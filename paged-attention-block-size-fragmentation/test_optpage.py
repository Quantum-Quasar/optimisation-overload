"""Pytest suite for `paged-attention-block-size-fragmentation`."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    BLOCK_SIZES,
    ModelGPUConfig,
    coalescing_efficiency,
    generate_workload_lengths,
    evaluate_paged_block_size,
    evaluate_contiguous,
    run_sweep,
    probe_graveyard_failures,
)


@pytest.mark.parametrize("b_blk", BLOCK_SIZES)
def test_internal_fragmentation_strict_upper_bound(b_blk: int) -> None:
    cfg = ModelGPUConfig()
    lengths = generate_workload_lengths("bimodal")
    res = evaluate_paged_block_size(lengths, b_blk, cfg)
    assert 0 <= res["max_frag_tokens"] <= b_blk - 1
    assert res["mean_frag_tokens"] < b_blk


def test_zero_frag_on_exact_multiples() -> None:
    cfg = ModelGPUConfig()
    for b_blk in BLOCK_SIZES:
        exact_lens = np.arange(1, 33, dtype=np.int64) * b_blk
        res = evaluate_paged_block_size(exact_lens, b_blk, cfg)
        assert res["max_frag_tokens"] == 0
        assert res["frag_pct"] == 0.0


def test_page_table_metadata_monotonically_decreasing() -> None:
    res = run_sweep("bimodal")
    blocks = [r["mean_blocks_per_seq"] for r in res["paged"]]
    assert blocks == sorted(blocks, reverse=True)
    assert blocks[0] > 3.9 * [r for r in res["paged"] if r["b_blk"] == 16][0]["mean_blocks_per_seq"]


def test_coalescing_efficiency_monotone_and_b4_cliff() -> None:
    cfg = ModelGPUConfig()
    effs = [coalescing_efficiency(b, cfg) for b in BLOCK_SIZES]
    assert effs[0] == pytest.approx(0.5)
    assert all(effs[i] < effs[i + 1] for i in range(len(effs) - 1))


@pytest.mark.parametrize("dist,expected_opt", [("bimodal", 32), ("lognormal", 32), ("short_chat", 8)])
def test_interior_optimum_beats_all_baselines(dist: str, expected_opt: int) -> None:
    res = run_sweep(dist)
    assert res["optimal_b_blk"] == expected_opt
    assert res["speedup_vs_contiguous"] > 3.6
    assert res["speedup_vs_tiny_b4"] > 1.4
    assert res["speedup_vs_huge_b128"] > 1.02


def test_graveyard_failure_modes_quantified() -> None:
    gv = probe_graveyard_failures()
    assert gv["G1_contiguous_prealloc_waste"]["frag_pct"] > 85.0
    assert gv["G2_tiny_pages_b4_coalescing_cliff"]["throughput_loss_pct"] > 33.0
    assert gv["G3_huge_pages_b128_short_chat_frag"]["b128_frag_pct"] > 58.0
    assert gv["G3_huge_pages_b128_short_chat_frag"]["throughput_loss_pct"] > 34.0
    assert gv["G4_huge_pages_b128_bimodal_regression"]["throughput_loss_pct"] > 2.3


def test_determinism_fixed_seed() -> None:
    assert run_sweep("bimodal", seed=20261218) == run_sweep("bimodal", seed=20261218)
