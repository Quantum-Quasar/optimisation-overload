"""Unit and parity tests for fpga-lut-ultra-low-latency-decode."""

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    FPGADecodeConfig,
    simulate_fpga_decode_pipeline,
    verify_lut_da_exact_parity,
)


def test_lut_da_exact_bit_parity_2_3_4_bit():
    for b in (2, 3, 4):
        mismatches, err = verify_lut_da_exact_parity(m=64, k=128, weight_bits=b, seed=10 + b)
        assert mismatches == 0
        assert err == 0.0


def test_pingpong_zero_hbm_stall_guarantee():
    cfg = FPGADecodeConfig()
    res = simulate_fpga_decode_pipeline(cfg, 256, 1024, True, True, True, True)
    assert res["stall_cycles"] == 0.0
    assert res["c_fetch_tile"] <= res["c_comp_tile"]
    assert res["pe_utilization"] > 0.98


def test_zero_dsp48_and_zero_offchip_act_bytes():
    cfg = FPGADecodeConfig()
    res = simulate_fpga_decode_pipeline(cfg, 256, 1024, True, True, True, True)
    assert res["dsp48_used"] == 0.0
    assert res["offchip_act_bytes"] == 0.0


def test_beats_dsp_unbuffered_baseline():
    cfg = FPGADecodeConfig()
    r_nov = simulate_fpga_decode_pipeline(cfg, 256, 1024, True, True, True, True)
    r_dsp = simulate_fpga_decode_pipeline(cfg, 256, 1024, False, True, False, False)
    assert r_nov["latency_us"] < r_dsp["latency_us"]
    assert r_dsp["stall_cycles"] > 0.0


def test_unaligned_small_tile_violates_zero_stall():
    cfg = FPGADecodeConfig()
    r_nov = simulate_fpga_decode_pipeline(cfg, 256, 1024, True, True, True, True)
    r_un = simulate_fpga_decode_pipeline(cfg, 256, 64, True, False, True, False)
    assert r_un["stall_cycles"] > 0.0
    assert r_nov["latency_us"] < r_un["latency_us"]


def test_bitwidth_linear_scaling():
    cfg2 = FPGADecodeConfig(weight_bits=2)
    cfg4 = FPGADecodeConfig(weight_bits=4)
    r2 = simulate_fpga_decode_pipeline(cfg2, 256, 1024, True, True, True, True)
    r4 = simulate_fpga_decode_pipeline(cfg4, 256, 1024, True, True, True, True)
    assert r2["c_comp_tile"] * 2 == r4["c_comp_tile"]
