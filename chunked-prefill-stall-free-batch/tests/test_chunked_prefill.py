"""Pytest suite for Wave 76 Lab 2: chunked-prefill-stall-free-batch."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from simulator import (
    H100_SXM5_70B_SPEC,
    evaluate_all_chunk_policies,
    solve_max_chunk_for_slo,
    verify_chunked_causal_attention_parity,
)


def test_chunked_causal_attention_exact_fp64_parity() -> None:
    for chunk_size in (32, 64, 96):
        err = verify_chunked_causal_attention_parity(seq_len=192, chunk_size=chunk_size)
        assert err < 1e-13, f"Causal parity failed for C={chunk_size}: {err}"


def test_slo_roofline_chunker_zero_violations() -> None:
    res = evaluate_all_chunk_policies(H100_SXM5_70B_SPEC)
    roof = res["slo_roofline_chunker"]
    assert roof.slo_violations == 0
    assert roof.max_itl_ms <= H100_SXM5_70B_SPEC.itl_slo_ms + 1e-9


def test_adaptive_piggyback_srpt_beats_fifo_ttft_with_headroom() -> None:
    res = evaluate_all_chunk_policies(H100_SXM5_70B_SPEC)
    roof = res["slo_roofline_chunker"]
    srpt = res["adaptive_piggyback_srpt"]
    assert srpt.slo_violations == 0
    assert srpt.max_itl_ms <= H100_SXM5_70B_SPEC.itl_slo_ms - H100_SXM5_70B_SPEC.jitter_headroom_ms + 1e-9
    assert srpt.mean_ttft_ms < roof.mean_ttft_ms * 0.60


def test_chunk_budget_monotone_in_decode_concurrency() -> None:
    c_low = solve_max_chunk_for_slo(H100_SXM5_70B_SPEC, active_decode_reqs=16, prefix_offset=0, target_slo_ms=40.0)
    c_high = solve_max_chunk_for_slo(H100_SXM5_70B_SPEC, active_decode_reqs=52, prefix_offset=0, target_slo_ms=40.0)
    assert c_high < c_low


def test_dead_ends_d1_d2_d3_falsified() -> None:
    res = evaluate_all_chunk_policies(H100_SXM5_70B_SPEC)
    assert res["d1_unchunked_prefill"].p99_itl_ms > 140.0
    assert res["d2_tiny_chunk_64"].mean_ttft_ms > 15000.0
    assert res["d3_static_chunk_2048"].slo_violation_rate > 0.50


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run(
        [lean_bin, os.path.join(LAB_DIR, "proofs.lean")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
