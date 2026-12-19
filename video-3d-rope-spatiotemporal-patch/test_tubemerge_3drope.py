"""Pytest suite for video-3d-rope-spatiotemporal-patch."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    DEFAULT_HW,
    run_benchmark_suite,
    verify_rope3d_shift_invariance,
    verify_static_weighted_attention_parity,
)


def test_rope3d_exact_relative_shift_invariance() -> None:
    err = verify_rope3d_shift_invariance(seed=42)
    assert err < 1e-12


@pytest.mark.parametrize("window", [2, 8, 16, 32])
def test_static_weighted_attention_exact_parity(window: int) -> None:
    err = verify_static_weighted_attention_parity(window=window, seed=42)
    assert err < 1e-12


def test_tubemerge_quadratic_attention_and_kv_compression() -> None:
    res = run_benchmark_suite(seed=42)
    dense = res["dense_video"]
    tm = res["tubemerge_3drope"]
    assert tm.compression_ratio > 15.0
    assert tm.attn_speedup_vs_dense == pytest.approx(tm.compression_ratio ** 2, rel=1e-9)
    assert dense.kv_footprint_gb / tm.kv_footprint_gb == pytest.approx(tm.compression_ratio, rel=1e-9)
    assert tm.prefill_speedup_vs_dense > 30.0
    assert tm.static_recon_mse < 1e-24


def test_uniform_1fps_misses_rapid_events() -> None:
    res = run_benchmark_suite(seed=42)
    u1 = res["uniform_1fps"]
    tm = res["tubemerge_3drope"]
    assert tm.event_recall_pct == 100.0
    assert u1.event_recall_pct <= 30.0
    assert u1.prefill_latency_ms > tm.prefill_latency_ms * 4.5


def test_spatial_pooling_blurs_localized_motion() -> None:
    res = run_benchmark_suite(seed=42)
    sp = res["spatial_only_pool"]
    tm = res["tubemerge_3drope"]
    assert sp.spatial_motion_snr == pytest.approx(0.25)
    assert tm.spatial_motion_snr == pytest.approx(1.0)
    assert sp.num_tokens > tm.num_tokens * 3.9


def test_naive_reindex_corrupts_temporal_phase() -> None:
    res = run_benchmark_suite(seed=42)
    nv = res["naive_reindex_rope"]
    tm = res["tubemerge_3drope"]
    assert nv.num_tokens == tm.num_tokens
    assert nv.mean_temporal_phase_err_frames > 1000.0
    assert tm.mean_temporal_phase_err_frames < 1.0


def test_determinism_and_hardware_kv_math() -> None:
    r1 = run_benchmark_suite(seed=42)["tubemerge_3drope"]
    r2 = run_benchmark_suite(seed=42)["tubemerge_3drope"]
    assert r1 == r2
    assert DEFAULT_HW.kv_bytes_per_token == 131072


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = Path("/home/spark/.elan/bin/lean")
    lean_cmd = str(lean_bin) if lean_bin.exists() else shutil.which("lean")
    assert lean_cmd is not None
    proofs_path = LAB_DIR / "proofs.lean"
    raw = proofs_path.read_text()
    txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    txt = re.sub(r"--.*", "", txt)
    assert not re.search(r"\bsorry\b", txt)
    assert not re.search(r"\bimport\s+Mathlib\b", txt)
    assert not re.search(r"\baxiom\b", txt)
    assert len(re.findall(r"\btheorem\s+", txt)) >= 8
    proc = subprocess.run([lean_cmd, str(proofs_path)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr + proc.stdout
