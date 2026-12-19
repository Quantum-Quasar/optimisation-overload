"""Unit and parity tests for `sram-onchip-double-buffer-dma`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_WORKLOADS,
    SRAMAcceleratorSpec,
    evaluate_policy,
    measure_transpose_bank_conflicts,
    run_all_benchmarks,
    verify_exact_tiled_gemm_parity,
    xor_bank_index,
)


def test_xor_bank_swizzle_bijection_32banks() -> None:
    # Column-read injectivity
    for c in range(32):
        banks = [xor_bank_index(r, c, 32) for r in range(32)]
        assert set(banks) == set(range(32))
    # Row-write injectivity
    for r in range(32):
        banks = [xor_bank_index(r, c, 32) for c in range(32)]
        assert set(banks) == set(range(32))


def test_bank_conflict_measurement() -> None:
    assert measure_transpose_bank_conflicts(128, 256, swizzled=True, num_banks=32) == 1.0
    assert measure_transpose_bank_conflicts(128, 256, swizzled=False, num_banks=32) == 32.0


def test_exact_tiled_gemm_parity() -> None:
    res = verify_exact_tiled_gemm_parity(m=32, n=32, k=64, seed=77)
    assert res["alg1_max_err"] < 1e-12
    assert res["alg2_max_err"] < 1e-12


def test_alg2_beats_alg1_and_dead_ends() -> None:
    wl = DEFAULT_WORKLOADS[0]
    a1 = evaluate_policy(wl, "XOR-Swizzled-DoubleBuf-DMA")
    a2 = evaluate_policy(wl, "Padded-Skewed-2D-Tile-Preload-DMA")
    d1 = evaluate_policy(wl, "SingleBuffer-SyncDMA-NoOverlap")
    d2 = evaluate_policy(wl, "Unswizzled-Pow2-Stride-BankStorm")
    d3 = evaluate_policy(wl, "Oversized-Tile-SRAM-Spill")
    assert a2.total_cycles < a1.total_cycles
    assert a2.total_cycles * 1.45 <= d1.total_cycles
    assert a2.total_cycles * 7.5 <= d2.total_cycles
    assert a2.total_cycles * 2.2 <= d3.total_cycles


def test_double_buffer_fits_sram_cap() -> None:
    spec = SRAMAcceleratorSpec()
    for r in run_all_benchmarks():
        assert r["alg1"].sram_bytes_used <= spec.sram_cap_bytes
        assert r["alg2"].sram_bytes_used == spec.sram_cap_bytes
        assert r["alg2"].mac_utilization >= 0.96


def test_square_tile_4x_arithmetic_intensity() -> None:
    wl = DEFAULT_WORKLOADS[1]
    a1 = evaluate_policy(wl, "XOR-Swizzled-DoubleBuf-DMA")
    a2 = evaluate_policy(wl, "Padded-Skewed-2D-Tile-Preload-DMA")
    assert a2.arithmetic_intensity == 128.0
    assert a1.arithmetic_intensity == 32.0
