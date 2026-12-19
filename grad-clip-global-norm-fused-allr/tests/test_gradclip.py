"""Pytest suite for grad-clip-global-norm-fused-allr."""

from __future__ import annotations
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    BENCHMARK_CONFIGS,
    eval_async_overlap_twostage,
    eval_dead_end_local_perrank_clip,
    eval_dead_end_perlayer_allreduce,
    eval_dead_end_unfused_hostsync,
    eval_fused_single_allreduce,
    verify_global_clip_parity_and_local_distortion,
)


def test_exact_fp64_fused_single_allreduce_parity() -> None:
    parity = verify_global_clip_parity_and_local_distortion(seed=77, num_ranks=8, num_tensors=32)
    assert parity["fused_max_abs_err"] < 1e-13
    assert parity["fused_cosine_sim"] > 0.999999999999


def test_dead_end_d3_local_clip_distorts_direction() -> None:
    parity = verify_global_clip_parity_and_local_distortion(seed=42, num_ranks=8, num_tensors=32)
    assert parity["local_d3_cosine_sim"] < 0.50
    assert parity["local_d3_rel_l2_err"] > 0.80


def test_fused_and_async_eliminate_host_syncs_and_extra_allreduces() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a1 = eval_fused_single_allreduce(cfg)
        a2 = eval_async_overlap_twostage(cfg)
        assert a1["allreduce_count"] == 1.0 and a1["host_sync_count"] == 0.0
        assert a2["allreduce_count"] == 1.0 and a2["host_sync_count"] == 0.0
        assert a2["clip_ms"] < a1["clip_ms"]


def test_dead_end_d1_perlayer_allreduce_overhead_storm() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_async_overlap_twostage(cfg)
        d1 = eval_dead_end_perlayer_allreduce(cfg)
        assert d1["allreduce_count"] == float(cfg.num_tensors)
        assert d1["clip_ms"] >= 8.0 * a2["clip_ms"]
        assert d1["step_overhead_pct"] >= 20.0


def test_dead_end_d2_unfused_hostsync_slowdown() -> None:
    for cfg in BENCHMARK_CONFIGS:
        a2 = eval_async_overlap_twostage(cfg)
        d2 = eval_dead_end_unfused_hostsync(cfg)
        d3 = eval_dead_end_local_perrank_clip(cfg)
        assert d2["host_sync_count"] == float(cfg.num_tensors)
        assert d2["clip_ms"] >= 5.0 * a2["clip_ms"]
        assert d3["exact_global_norm"] == 0.0


def test_lean4_proofs_compile_clean() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    res = subprocess.run(["/usr/bin/lean", str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
