"""Pytest suite for zero3-prefetch-bucket-sizing."""

from __future__ import annotations
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    BENCHMARK_CONFIGS,
    eval_dead_end_oversized_bucket,
    eval_dead_end_sync_noprefetch,
    eval_dead_end_unbucketed_pertensor,
    eval_roofline_optimal_bucket,
    eval_slab_aligned_ring_pool,
    verify_zero3_numerical_parity,
)


def test_fp64_forward_and_backward_parity() -> None:
    fwd_err, grad_err = verify_zero3_numerical_parity(seed=123, num_ranks=8, num_layers=4, d_model=48)
    assert fwd_err < 1e-13
    assert grad_err < 1e-13


def test_slab_ring_pool_zero_fragmentation_and_no_oom() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a1 = eval_roofline_optimal_bucket(cfg)
        a2 = eval_slab_aligned_ring_pool(cfg)
        assert a2["frag_pct"] == 0.0
        assert a2["oom"] == 0.0
        assert a2["peak_hbm_gb"] < a1["peak_hbm_gb"]
        assert a2["step_ms"] <= a1["step_ms"]


def test_dead_end_d1_oversized_bucket_ooms_large_models() -> None:
    cfg_70b = BENCHMARK_CONFIGS[1]
    cfg_175b = BENCHMARK_CONFIGS[2]
    d1_70b = eval_dead_end_oversized_bucket(cfg_70b)
    d1_175b = eval_dead_end_oversized_bucket(cfg_175b)
    assert d1_70b["oom"] == 1.0
    assert d1_175b["oom"] == 1.0
    assert d1_70b["frag_pct"] >= 30.0


def test_dead_end_d2_unbucketed_alpha_storm() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_slab_aligned_ring_pool(cfg)
        d2 = eval_dead_end_unbucketed_pertensor(cfg)
        assert d2["step_ms"] >= 1.40 * a2["step_ms"]


def test_dead_end_d3_sync_noprefetch_slowdown() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_slab_aligned_ring_pool(cfg)
        d3 = eval_dead_end_sync_noprefetch(cfg)
        assert d3["step_ms"] >= 1.24 * a2["step_ms"]


def test_lean4_proofs_compile_clean() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    res = subprocess.run(["/usr/bin/lean", str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
