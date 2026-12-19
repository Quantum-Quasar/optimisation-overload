"""Pytest suite for megatron-tp-sequence-parallel."""

from __future__ import annotations
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    BENCHMARK_CONFIGS,
    eval_async_chunked_rs_overlap,
    eval_dead_end_blocking_sp,
    eval_dead_end_full_recompute,
    eval_dead_end_standard_tp,
    eval_megatron_sp_sharded,
    verify_tp_sp_numerical_parity,
)


def test_exact_fp64_tp_sp_forward_and_backward_parity() -> None:
    fwd_err, grad_err = verify_tp_sp_numerical_parity(seed=101, tp_size=4, seq_len=32, hidden=32, mlp_dim=64)
    assert fwd_err < 1e-13
    assert grad_err < 1e-13


def test_exact_t_times_non_tp_activation_reduction() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a1 = eval_megatron_sp_sharded(cfg)
        d1 = eval_dead_end_standard_tp(cfg)
        assert abs((d1["non_tp_act_gb"] / a1["non_tp_act_gb"]) - cfg.tp_size) < 0.02
        assert d1["total_act_gb"] / a1["total_act_gb"] >= 1.85


def test_zero_extra_comm_volume_and_zero_extra_flops() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_async_chunked_rs_overlap(cfg)
        assert a2["comm_vol_ratio"] == 1.0
        assert a2["flop_multiplier"] == 1.0


def test_chunked_rs_overlap_hides_over_70pct_exposed_comm() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_async_chunked_rs_overlap(cfg)
        d2 = eval_dead_end_blocking_sp(cfg)
        assert d2["exposed_comm_ms"] / a2["exposed_comm_ms"] >= 3.80
        assert a2["step_ms"] < d2["step_ms"]


def test_dead_end_d3_full_recompute_penalizes_step_time() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_async_chunked_rs_overlap(cfg)
        d3 = eval_dead_end_full_recompute(cfg)
        assert d3["flop_multiplier"] >= 1.33
        assert d3["step_ms"] >= 1.50 * a2["step_ms"]


def test_lean4_proofs_compile_clean() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    res = subprocess.run(["/usr/bin/lean", str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
