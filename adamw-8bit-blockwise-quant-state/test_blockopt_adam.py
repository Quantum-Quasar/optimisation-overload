"""Pytest test suite for `adamw-8bit-blockwise-quant-state`."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from sim import (  # noqa: E402
    build_dynamic_exponent_codebook_unsigned,
    hbm_bytes_per_param,
    quantize_linear_tensorwise,
    quantize_to_codebook,
    run_adamw_trajectory,
    run_benchmark_sweep,
)


@pytest.mark.parametrize("block_size,min_8bit_x,min_4bit_x", [(256, 3.93, 7.75), (512, 3.96, 7.87), (2048, 3.99, 7.96)])
def test_exact_hbm_reduction_factors(block_size: int, min_8bit_x: float, min_4bit_x: float):
    """Exact HBM reduction must match 8B/(2B+8) for 8-bit and 8B/(B+8) for 4-bit."""
    bpp8, x8 = hbm_bytes_per_param("blockopt_8bit", block_size)
    bpp4, x4 = hbm_bytes_per_param("blockopt_4bit", block_size)
    assert np.isclose(bpp8, 2.0 + 8.0 / block_size)
    assert np.isclose(bpp4, 1.0 + 8.0 / block_size)
    assert x8 >= min_8bit_x
    assert x4 >= min_4bit_x


def test_second_moment_strict_nonnegativity_and_zero_underflow():
    """Dynamic-exponent unsigned quantization with floor guard must produce 0 underflows across 8 decades."""
    cb = build_dynamic_exponent_codebook_unsigned(8, min_exp=1e-7)
    # 1 outlier at 1e4 + 4095 small positive entries down to 1e-6
    v = np.full(4096, 1e-6, dtype=np.float64)
    v[0] = 1e4
    v_deq, uf = quantize_to_codebook(v, cb, block_size=256, enforce_pos_floor=True)
    assert uf == 0
    assert np.all(v_deq > 0.0)

    # Compare against naive linear INT8: all 4095 small entries underflow to 0.0!
    v_lin, uf_lin = quantize_linear_tensorwise(v, bits=8, unsigned=True)
    assert uf_lin == 4095
    assert np.sum(v_lin == 0.0) == 4095


def test_blockwise_outlier_isolation_preserves_clean_blocks():
    """A single +1e5 outlier in block 0 must not corrupt relative accuracy in clean blocks 1..15."""
    cb = build_dynamic_exponent_codebook_unsigned(8, min_exp=1e-7)
    rng = np.random.default_rng(123)
    v = rng.uniform(0.5, 2.0, size=4096)
    v[0] = 1e5  # Single extreme outlier in block 0

    v_blk, uf = quantize_to_codebook(v, cb, block_size=256, enforce_pos_floor=True)
    assert uf == 0
    # Clean blocks (indices 256..4095) should have <5% max relative error
    clean_rel_err = np.max(np.abs(v_blk[256:] - v[256:]) / v[256:])
    assert clean_rel_err < 0.05


def test_blockopt_8bit_near_fp32_parity_dense():
    """BlockOpt-8BitAdam (B=256) matches FP32 AdamW within <1% final loss on dense heavy-tailed gradients."""
    fp32 = run_adamw_trajectory("fp32_adamw", regime="dense_heavy_tail")
    b8_256 = run_adamw_trajectory("blockopt_8bit", regime="dense_heavy_tail", block_size=256)
    b8_2048 = run_adamw_trajectory("blockopt_8bit", regime="dense_heavy_tail", block_size=2048)

    assert not b8_256.diverged and not b8_2048.diverged
    assert b8_256.v_underflow_events == 0 and b8_2048.v_underflow_events == 0
    assert b8_256.final_loss / fp32.final_loss < 1.01
    assert b8_2048.final_loss / fp32.final_loss < 1.08


def test_blockopt_8bit_stability_sparse_heavy_tail():
    """BlockOpt-8BitAdam converges with 0 underflows on 85%-sparse heavy-tailed gradients."""
    fp32 = run_adamw_trajectory("fp32_adamw", regime="sparse_heavy_tail")
    b8_256 = run_adamw_trajectory("blockopt_8bit", regime="sparse_heavy_tail", block_size=256)
    assert not b8_256.diverged
    assert b8_256.v_underflow_events == 0
    assert b8_256.final_loss / fp32.final_loss < 1.20


def test_naive_linear_int8_and_4bit_diverge_via_underflow():
    """Naive tensor-wise linear INT8 and 4-bit both suffer massive v_t underflow and diverge."""
    for regime in ("dense_heavy_tail", "sparse_heavy_tail"):
        lin8 = run_adamw_trajectory("naive_linear_int8", regime=regime)
        lin4 = run_adamw_trajectory("naive_linear_4bit", regime=regime)
        assert lin8.diverged and lin8.v_underflow_events > 1000
        assert lin4.diverged and lin4.v_underflow_events > 1000


def test_blockopt_4bit_finer_block_dominates_coarse_block():
    """For 4-bit dynamic-exponent AdamW, finer block B=256 strictly beats coarse B=2048 on loss."""
    b4_256 = run_adamw_trajectory("blockopt_4bit", regime="dense_heavy_tail", block_size=256)
    b4_2048 = run_adamw_trajectory("blockopt_4bit", regime="dense_heavy_tail", block_size=2048)
    assert not b4_256.diverged and not b4_2048.diverged
    assert b4_256.v_underflow_events == 0
    assert b4_256.final_loss < b4_2048.final_loss * 0.5


def test_benchmark_sweep_determinism():
    """Repeated benchmark sweeps must return bit-identical results."""
    s1 = run_benchmark_sweep()
    s2 = run_benchmark_sweep()
    assert s1 == s2
