"""Unit and numerical-parity tests for `wasm-webgpu-browser-llm-opt/`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import simulator as sim


def test_chunked_shard_exact_parity() -> None:
    parity = sim.verify_chunked_shard_exact_parity(n_elems=65536, shard_elems=8192, seed=42)
    assert parity["num_shards"] == 8.0
    assert parity["max_abs_diff"] < 1e-12


def test_flat_buffer_oom_and_chunked_safety() -> None:
    res = sim.run_all_policies(n_tokens=64)
    assert res["f1_single_flat_buf"].oom_crash is True
    assert res["chunked_subgroup_batch"].oom_crash is False
    assert res["chunked_subgroup_batch"].num_shards == 9
    assert res["chunked_subgroup_batch"].max_shard_mb <= 512.0


def test_cmd_batching_beats_per_op_submit() -> None:
    res = sim.run_all_policies(n_tokens=128)
    opt = res["chunked_subgroup_batch"]
    f2 = res["f2_per_op_submit"]
    assert opt.submits_per_token == 1
    assert f2.submits_per_token == 224
    assert f2.mean_tpot_ms / opt.mean_tpot_ms > 2.0
    assert f2.p99_tpot_ms / opt.p99_tpot_ms > 2.1


def test_fused_subgroup_beats_scalar_unfused() -> None:
    res = sim.run_all_policies(n_tokens=128)
    opt = res["chunked_subgroup_batch"]
    f3 = res["f3_scalar_unfused"]
    assert f3.vram_traffic_mb_per_tok / opt.vram_traffic_mb_per_tok > 7.5
    assert f3.mean_tpot_ms / opt.mean_tpot_ms > 7.5
    assert opt.tok_per_s > f3.tok_per_s * 7.5


def test_deterministic_reproducibility() -> None:
    r1 = sim.run_all_policies(n_tokens=64)
    r2 = sim.run_all_policies(n_tokens=64)
    for k in r1:
        assert r1[k] == r2[k]
