"""Pytest suite for Wave 76 Lab 5: lora-punica-sgmv-batch-sorting."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from simulator import (
    H100_LORA_SGMV_SPEC,
    evaluate_all_sgmv_methods,
    generate_heterogeneous_lora_batch,
    verify_sorted_bucketed_sgmv_fp64_parity,
)


def test_sorted_and_bucketed_sgmv_exact_fp64_parity() -> None:
    toks, a2r = generate_heterogeneous_lora_batch(batch_size=256, seed=7605)
    for buckets in (
        ((4,), (8,), (16,), (32,), (64,)),
        ((4,), (8, 16), (32, 64)),
        ((4, 8, 16, 32, 64),),
    ):
        err = verify_sorted_bucketed_sgmv_fp64_parity(toks, a2r, buckets)
        assert err < 1e-13, f"LoRA parity failed for {buckets}: {err}"


def test_adapter_sorting_coalesces_segments_to_unique_adapters() -> None:
    res = evaluate_all_sgmv_methods(H100_LORA_SGMV_SPEC, batch_size=512, seed=7605)
    assert res["adapter_sorted_sgmv"].segments == 64
    assert res["d1_unsorted_sgmv"].segments > 450
    assert res["adapter_sorted_sgmv"].hbm_weight_mb < res["d1_unsorted_sgmv"].hbm_weight_mb * 0.15


def test_dp_rank_bucket_strictly_beats_per_rank_and_global_pad() -> None:
    res = evaluate_all_sgmv_methods(H100_LORA_SGMV_SPEC, batch_size=512, seed=7605)
    dp = res["dp_rank_bucket_sgmv"]
    assert dp.total_latency_us < res["adapter_sorted_sgmv"].total_latency_us
    assert dp.total_latency_us < res["d2_global_maxrank_pad"].total_latency_us * 0.45
    assert 1 < len(dp.buckets) < 5


def test_dead_end_d2_global_pad_and_d3_seq_gemm_falsified() -> None:
    res = evaluate_all_sgmv_methods(H100_LORA_SGMV_SPEC, batch_size=512, seed=7605)
    assert res["d2_global_maxrank_pad"].padding_overhead_pct > 400.0
    assert res["d3_seq_per_adapter_gemm"].total_latency_us > 1200.0


def test_dp_buckets_cover_all_distinct_ranks_exactly_once() -> None:
    res = evaluate_all_sgmv_methods(H100_LORA_SGMV_SPEC, batch_size=512, seed=7605)
    flat = [r for grp in res["dp_rank_bucket_sgmv"].buckets for r in grp]
    assert flat == [4, 8, 16, 32, 64]


def test_lean4_proofs_compile_cleanly() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run(
        [lean_bin, os.path.join(LAB_DIR, "proofs.lean")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
