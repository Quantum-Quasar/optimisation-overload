"""Pytest suite for chunked-prefill-stall-free-scheduler."""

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
    generate_workload,
    run_benchmark_suite,
    run_chunk_budget_sweep,
    run_scheduler,
)


def test_hardware_ridge_and_piggyback_free_ride() -> None:
    hw = DEFAULT_HW
    assert hw.ridge_tokens == 267
    # Below ridge point (D + C <= 267), linear projection is weight-read bound:
    # piggybacking D=32 decode tokens onto C=200 prefill chunk adds zero linear latency
    lat_c, _, _ = hw.step_latency_ms(0, 0, [(200, 0)])
    lat_dc, _, _ = hw.step_latency_ms(32, 0, [(200, 0)])
    assert lat_dc == pytest.approx(lat_c, abs=1e-12)
    # Co-scheduling saves nearly an entire weight-read latency vs two separate steps
    lat_d, _, _ = hw.step_latency_ms(32, 0, [])
    assert lat_dc + hw.weight_read_ms <= lat_d + lat_c + 1e-9


def test_kv_reread_closed_form_matches_simulator() -> None:
    # Single prompt of length P = 4096 split into m = 8 chunks of C = 512:
    # Exact KV reread tokens = m * (m - 1) / 2 * C = 8 * 7 / 2 * 512 = 14336
    reqs = [generate_workload(num_requests=1, seed=42)[0]]
    from sim import RequestSpec
    single = [RequestSpec(req_id=0, arrival_ms=0.0, prompt_len=4096, output_len=2)]
    res_512 = run_scheduler("token_budget_chunk_pf", single, DEFAULT_HW, token_budget=512)
    res_32 = run_scheduler("tiny_chunk_c32", single, DEFAULT_HW, token_budget=32)
    assert res_512.total_kv_reread_tokens == 8 * 7 // 2 * 512
    assert res_32.total_kv_reread_tokens == 128 * 127 // 2 * 32
    assert res_32.total_kv_reread_tokens > 18 * res_512.total_kv_reread_tokens


def test_token_budget_strictly_bounds_itl_vs_prefill_first() -> None:
    res = run_benchmark_suite(seed=42)
    pf = res["prefill_first"]
    cb = res["token_budget_chunk_pf"]
    assert cb.p99_itl_ms < 20.0
    assert cb.max_itl_ms < 20.0
    assert pf.p99_itl_ms > 500.0
    assert pf.p99_itl_ms / cb.p99_itl_ms > 40.0


def test_token_budget_beats_decode_first_on_ttft_and_mfu() -> None:
    res = run_benchmark_suite(seed=42)
    df = res["decode_first"]
    cb = res["token_budget_chunk_pf"]
    assert df.mean_ttft_ms / cb.mean_ttft_ms > 35.0
    assert cb.throughput_tok_s / df.throughput_tok_s > 4.5
    assert cb.mean_mfu_pct > 65.0
    assert df.mean_mfu_pct < 20.0


def test_token_budget_beats_tiny_chunk_on_reread_and_throughput() -> None:
    res = run_benchmark_suite(seed=42)
    tc = res["tiny_chunk_c32"]
    cb = res["token_budget_chunk_pf"]
    assert tc.total_kv_reread_tokens / cb.total_kv_reread_tokens > 14.0
    assert cb.throughput_tok_s / tc.throughput_tok_s > 6.0
    assert tc.mean_ttft_ms / cb.mean_ttft_ms > 50.0


def test_budget_sweep_pareto_tradeoff() -> None:
    sweep = run_chunk_budget_sweep(seed=42)
    assert len(sweep) == 6
    # Increasing B_max strictly reduces KV rereads and increases P99 ITL
    for i in range(len(sweep) - 1):
        assert sweep[i + 1].total_kv_reread_tokens < sweep[i].total_kv_reread_tokens
        assert sweep[i + 1].p99_itl_ms >= sweep[i].p99_itl_ms
    # Oversized B_max=2048 inflates P99 ITL > 3.5x over B_max=512 for <1.5% throughput gain
    by_b = {r.token_budget: r for r in sweep}
    assert by_b[2048].p99_itl_ms / by_b[512].p99_itl_ms > 3.5
    assert (by_b[2048].throughput_tok_s - by_b[512].throughput_tok_s) / by_b[512].throughput_tok_s < 0.015


def test_determinism_and_conservation() -> None:
    r1 = run_benchmark_suite(seed=42)["token_budget_chunk_pf"]
    r2 = run_benchmark_suite(seed=42)["token_budget_chunk_pf"]
    assert r1 == r2
    reqs = generate_workload(num_requests=48, seed=42)
    assert r1.total_prompt_tokens == sum(r.prompt_len for r in reqs)
    assert r1.total_output_tokens == sum(r.output_len for r in reqs)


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
