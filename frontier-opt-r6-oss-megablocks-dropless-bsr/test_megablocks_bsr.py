"""Pytest suite for `frontier-opt-r6-oss-megablocks-dropless-bsr/` (MegaBlocks BSR dMoE)."""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    dense_undropped_moe_fp64,
    fixed_capacity_moe_fp64,
    generate_skewed_routing,
    megablocks_bsr_dmoe_fp64,
    naive_expert_loop_moe_fp64,
    run_fp64_parity_benchmark,
    simulate_scaling_sweep,
)

ROOT = pathlib.Path(__file__).resolve().parent


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
def test_megablocks_bsr_exact_fp64_parity_and_pad_bound(block_size: int) -> None:
    rng = np.random.default_rng(300 + block_size)
    n, e_cnt, k, d, h = 256, 8, 2, 16, 32
    x = rng.standard_normal((n, d), dtype=np.float64)
    w1 = rng.standard_normal((e_cnt, d, h), dtype=np.float64) * 0.2
    w2 = rng.standard_normal((e_cnt, h, d), dtype=np.float64) * 0.2
    e_ids, gates = generate_skewed_routing(n, e_cnt, k, zipf_alpha=1.2, seed=42)

    ref = dense_undropped_moe_fp64(x, w1, w2, e_ids, gates)
    bsr = megablocks_bsr_dmoe_fp64(x, w1, w2, e_ids, gates, ref, block_size=block_size)

    assert bsr.max_abs_err_vs_ref < 1e-12
    assert bsr.dropped_tokens == 0
    assert bsr.padded_tokens <= e_cnt * (block_size - 1)
    assert bsr.kernel_launches == 2


def test_extreme_hot_expert_skew_zero_drops_and_bounded_padding() -> None:
    """Even when 100% of tokens route to a single expert, BSR drops 0 and pads <= B - 1."""
    rng = np.random.default_rng(99)
    n, e_cnt, k, d, h, b = 300, 16, 1, 16, 32, 64
    x = rng.standard_normal((n, d), dtype=np.float64)
    w1 = rng.standard_normal((e_cnt, d, h), dtype=np.float64) * 0.2
    w2 = rng.standard_normal((e_cnt, h, d), dtype=np.float64) * 0.2
    e_ids = np.zeros((n, k), dtype=np.int64)  # 100% routed to expert 0!
    gates = np.ones((n, k), dtype=np.float64)

    ref = dense_undropped_moe_fp64(x, w1, w2, e_ids, gates)
    bsr = megablocks_bsr_dmoe_fp64(x, w1, w2, e_ids, gates, ref, block_size=b)
    cf1 = fixed_capacity_moe_fp64(x, w1, w2, e_ids, gates, 1.0, ref, block_size=b)

    assert bsr.max_abs_err_vs_ref < 1e-12
    assert bsr.dropped_tokens == 0
    # 300 rounded up to multiple of 64 is 320 -> only 20 padded rows!
    assert bsr.padded_tokens == 20
    assert bsr.padded_tokens <= e_cnt * (b - 1)
    # Meanwhile CF=1.0 drops >90% of tokens!
    assert cf1.drop_rate_pct > 90.0


def test_fixed_capacity_fails_conservation_while_bsr_and_naive_pass() -> None:
    res = run_fp64_parity_benchmark()
    assert res["fixed_cap_1.0"].dropped_tokens > 0
    assert res["fixed_cap_1.0"].max_abs_err_vs_ref > 1.0
    assert res["fixed_cap_2.0"].dropped_tokens > 0
    assert res["naive_expert_loop"].dropped_tokens == 0
    assert res["naive_expert_loop"].max_abs_err_vs_ref < 1e-12
    assert res["megablocks_bsr_dmoe"].dropped_tokens == 0
    assert res["megablocks_bsr_dmoe"].max_abs_err_vs_ref < 1e-12


def test_asymptotic_waste_decreases_monotonically_toward_zero() -> None:
    sweep = simulate_scaling_sweep()
    assert len(sweep) == 5
    for i in range(len(sweep) - 1):
        assert sweep[i].bsr_waste_pct > sweep[i + 1].bsr_waste_pct
    for r in sweep:
        assert r.bsr_padded_tokens <= r.bsr_pad_upper_bound
    assert sweep[-1].bsr_waste_pct < 1.5
    assert sweep[-1].speedup_vs_cf20 > 1.95
    assert sweep[-1].speedup_vs_naive > 1.35


def test_naive_loop_launches_scale_with_experts() -> None:
    res = run_fp64_parity_benchmark()
    assert res["megablocks_bsr_dmoe"].kernel_launches == 2
    assert res["naive_expert_loop"].kernel_launches == 16  # 2 * 8 active experts


def test_lean4_proofs_compile_zero_warnings() -> None:
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert proc.stderr.strip() == ""
