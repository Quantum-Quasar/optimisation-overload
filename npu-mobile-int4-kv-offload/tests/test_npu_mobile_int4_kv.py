"""Unit and numerical-parity tests for `npu-mobile-int4-kv-offload/`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import simulator as sim


def test_int4_kv_compression_ratio() -> None:
    cfg = sim.MobileSoCConfig()
    fp16_bpt = sim.kv_bytes_per_token_fp16(cfg)
    int4_bpt = sim.kv_bytes_per_token_int4(cfg)
    assert fp16_bpt == 131072
    assert int4_bpt == 36864
    assert fp16_bpt / int4_bpt > 3.55


def test_int4_kv_numerical_parity() -> None:
    parity = sim.verify_int4_kv_numerical_parity(n_tokens=128, head_dim=128, seed=42)
    assert parity["k_cos_sim"] > 0.995
    assert parity["v_cos_sim"] > 0.995
    assert parity["attn_l1_err"] < 0.05
    assert parity["attn_out_cos_sim"] > 0.995


def test_sram_double_buffer_fits_budget() -> None:
    cfg = sim.MobileSoCConfig()
    sram = sim.compute_sram_tile_budget(cfg)
    assert sram["fits_sram"] == 1.0
    assert sram["double_buf_sram_mb"] <= cfg.npu_sram_mb


def test_hetero_mpc_zero_thermal_violations() -> None:
    res = sim.run_all_policies(prefill_len=2048, decode_steps=240)
    opt = res["hetero_mpc"]
    f2 = res["f2_reactive"]
    assert opt.thermal_violations == 0
    assert opt.fits_unified_ram
    assert f2.thermal_violations > 0
    assert f2.p99_tpot_ms > opt.p99_tpot_ms * 1.3


def test_hetero_mpc_dominates_cpu_and_sync_offload() -> None:
    res = sim.run_all_policies(prefill_len=2048, decode_steps=240)
    opt = res["hetero_mpc"]
    f1 = res["f1_cpu_fp16"]
    f3 = res["f3_sync_fp16"]
    assert f1.prefill_ttft_ms / opt.prefill_ttft_ms > 40.0
    assert opt.sustained_tok_per_s > f1.sustained_tok_per_s * 2.0
    assert f3.mean_tpot_ms > opt.mean_tpot_ms * 1.25
    assert opt.sustained_tok_per_s > f3.sustained_tok_per_s


def test_deterministic_reproducibility() -> None:
    r1 = sim.run_all_policies(prefill_len=1024, decode_steps=120)
    r2 = sim.run_all_policies(prefill_len=1024, decode_steps=120)
    for k in r1:
        assert r1[k] == r2[k]
