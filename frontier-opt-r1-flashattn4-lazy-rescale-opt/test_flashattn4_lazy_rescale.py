"""Unit and numerical-parity pytest suite for `frontier-opt-r1-flashattn4-lazy-rescale-opt`."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from sim import (
    check_fp16_tau_overflow_wall,
    generate_attention_workload,
    reference_causal_softmax,
    run_benchmark_suite,
    run_tiled_flash_attention,
)


def test_exact_lazy_tau0_fp64_parity_all_distributions() -> None:
    """Exact lazy rescaling (tau=0) + fused exp2 + causal skip matches reference to <1e-13."""
    suite = run_benchmark_suite(L=1024, D=64, B_c=64)
    for dist, rows in suite.items():
        rmap = {r.method: r for r in rows}
        assert rmap["fa4_exact_tau0"].max_abs_err_fp64 < 1e-13, f"{dist} tau=0 parity failed"
        assert rmap["fa4_lazy_tau2"].max_abs_err_fp64 < 1e-13, f"{dist} tau=2 parity failed"


def test_attention_sink_eliminates_near_100pct_rescales() -> None:
    """Under BOS attention sinks (+5.5), exact tau=0 eliminates >=99% of active O rescales."""
    Q, K, V, bias = generate_attention_workload("attention_sink", L=2048, D=64)
    ref = reference_causal_softmax(Q, K, V, bias)
    _, st = run_tiled_flash_attention(
        Q, K, V, bias, "attention_sink", B_c=64,
        causal_skip=True, fused_exp2=True, lazy_rescale=True, tau=0.0,
        method_name="fa4_exact_tau0", ref_out=ref,
    )
    assert st.rescale_eliminated_pct >= 99.0
    assert st.max_abs_err_fp64 < 1e-13


def test_thresholded_tau2_boosts_local_recency_skip_rate() -> None:
    """On monotonically rising local_recency logits, tau=2.0 skips >90% vs ~64% for tau=0."""
    Q, K, V, bias = generate_attention_workload("local_recency", L=2048, D=64)
    ref = reference_causal_softmax(Q, K, V, bias)
    _, st0 = run_tiled_flash_attention(
        Q, K, V, bias, "local_recency", B_c=64,
        causal_skip=True, fused_exp2=True, lazy_rescale=True, tau=0.0, ref_out=ref,
    )
    _, st2 = run_tiled_flash_attention(
        Q, K, V, bias, "local_recency", B_c=64,
        causal_skip=True, fused_exp2=True, lazy_rescale=True, tau=2.0, ref_out=ref,
    )
    assert st0.rescale_eliminated_pct > 55.0
    assert st2.rescale_eliminated_pct > 92.0
    assert st2.rescale_eliminated_pct > st0.rescale_eliminated_pct + 25.0
    assert st2.max_abs_err_fp64 < 1e-13


def test_causal_upper_triangle_exact_tile_count() -> None:
    """Matches Theorems 7 & 8: skipped tiles = T*(T-1)/2, executed = T*(T+1)/2."""
    Q, K, V, bias = generate_attention_workload("iid_gaussian", L=1024, D=64)
    ref = reference_causal_softmax(Q, K, V, bias)
    B_c = 64
    T = 1024 // B_c
    _, st = run_tiled_flash_attention(
        Q, K, V, bias, "iid_gaussian", B_c=B_c,
        causal_skip=True, fused_exp2=True, lazy_rescale=True, tau=0.0, ref_out=ref,
    )
    assert st.total_grid_tiles == T * T
    assert st.skipped_causal_tiles == T * (T - 1) // 2
    assert st.executed_tiles == T * (T + 1) // 2
    assert st.skipped_causal_tiles + st.executed_tiles == st.total_grid_tiles


def test_fused_exp2_halves_logit_scaling_fmuls() -> None:
    """Matches Theorem 6: Fused exp2 cuts logit scaling FMULs by exact 2x on active tiles."""
    Q, K, V, bias = generate_attention_workload("iid_gaussian", L=1024, D=64)
    ref = reference_causal_softmax(Q, K, V, bias)
    _, st_unfused = run_tiled_flash_attention(
        Q, K, V, bias, "iid_gaussian", B_c=64,
        causal_skip=True, fused_exp2=False, lazy_rescale=False, ref_out=ref,
    )
    _, st_fused = run_tiled_flash_attention(
        Q, K, V, bias, "iid_gaussian", B_c=64,
        causal_skip=True, fused_exp2=True, lazy_rescale=True, tau=0.0, ref_out=ref,
    )
    assert st_unfused.logit_fmuls_executed == 2 * st_fused.logit_fmuls_executed
    assert st_fused.max_abs_err_fp64 < 1e-13


def test_fp16_tau_overflow_wall() -> None:
    """Deferred threshold tau <= 8.0 is safe in FP16; tau >= 12.0 overflows exp(tau) > 65504."""
    wall = check_fp16_tau_overflow_wall((0.0, 2.0, 4.0, 8.0, 12.0, 16.0))
    assert wall[0.0] is False
    assert wall[2.0] is False
    assert wall[8.0] is False
    assert wall[12.0] is True
    assert wall[16.0] is True
