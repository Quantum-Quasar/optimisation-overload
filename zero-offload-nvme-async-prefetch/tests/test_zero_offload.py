"""Unit and parity tests for zero-offload-nvme-async-prefetch."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import HardwareSpec, compute_roofline_crossover_batch, simulate_zero3_offload


def test_hbm_only_ooms_while_offload_fits_80gb():
    res = simulate_zero3_offload(HardwareSpec(), microbatch=2)
    assert res["HBM-Only-ZeRO3"]["fits_80gb_hbm"] == 0.0
    assert res["DoubleBuf-PCIe6-NVMe-Prefetch"]["fits_80gb_hbm"] == 1.0
    assert res["Tiered-8bit-Opt-HotCold-Offload"]["fits_80gb_hbm"] == 1.0


def test_exact_3x_opt_traffic_reduction():
    res = simulate_zero3_offload(HardwareSpec(), microbatch=2)
    assert abs(res["roofline"]["opt_traffic_reduction_x"] - 3.0) < 1e-12


def test_tiered_hotcold_beats_doublebuf_and_sync_baselines():
    res = simulate_zero3_offload(HardwareSpec(), microbatch=2)
    tiered = res["Tiered-8bit-Opt-HotCold-Offload"]
    dbuf = res["DoubleBuf-PCIe6-NVMe-Prefetch"]
    sync_nvme = res["SingleBuf-Sync-NVMe-Offload"]
    sync_host = res["Sync-HostRAM-ZeRO3"]
    assert tiered["step_ms"] < dbuf["step_ms"] < sync_host["step_ms"] < sync_nvme["step_ms"]
    assert tiered["overlap_efficiency"] > 0.99


def test_small_batch_below_roofline_hits_hardware_wall():
    hw = HardwareSpec()
    b_star = compute_roofline_crossover_batch(hw, bytes_per_param_xfer=2.0)
    assert b_star > 1.0
    res = simulate_zero3_offload(hw, microbatch=2)
    sb = res["SmallBatch-Below-Roofline-Offload"]
    assert sb["exposed_stall_ms"] > 1000.0
    assert sb["stall_fraction"] > 0.55


def test_tiered_preserves_high_mfu_vs_singlebuf_dead_end():
    res = simulate_zero3_offload(HardwareSpec(), microbatch=2)
    assert res["Tiered-8bit-Opt-HotCold-Offload"]["achieved_mfu"] > 0.49
    assert res["SingleBuf-Sync-NVMe-Offload"]["achieved_mfu"] < 0.15
