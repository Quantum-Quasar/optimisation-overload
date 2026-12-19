"""Unit and parity tests for Wave 59 Lab 4: lora-hot-swap-zero-stall-pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import LoraSwapConfig, generate_step_adapters, run_benchmark, simulate_lora_policy


def test_double_buffered_hides_100_pct_dma_latency() -> None:
    res = run_benchmark(seed=42)
    dbuf = res["DoubleBuffered-AsyncDMA-LoRA-Pipeline"]
    assert dbuf.exposed_stall_ms == 0.0
    assert dbuf.latency_hidden_pct >= 99.9
    assert dbuf.efficiency_vs_oracle_pct >= 99.5
    assert dbuf.race_hazards == 0


def test_slru_lookahead_achieves_near_oracle_efficiency() -> None:
    res = run_benchmark(seed=42)
    slru = res["SLRU-Pinned-Lookahead-Prefetch"]
    assert slru.latency_hidden_pct >= 99.0
    assert slru.efficiency_vs_oracle_pct >= 99.0
    assert slru.race_hazards == 0


def test_sync_and_single_buffer_expose_full_dma_stall() -> None:
    res = run_benchmark(seed=42)
    sync = res["Sync-Blocking-Swap-PerStep"]
    sbuf = res["SingleBuffer-Async-RaceHazard"]
    dbuf = res["DoubleBuffered-AsyncDMA-LoRA-Pipeline"]
    assert sync.latency_hidden_pct == 0.0
    assert sync.exposed_stall_ms > 1.5
    assert sbuf.race_hazards > 0
    assert dbuf.throughput_tok_per_s > sync.throughput_tok_per_s * 1.12


def test_zero_cache_cold_reload_blows_up_pcie_traffic() -> None:
    res = run_benchmark(seed=42)
    cold = res["ZeroCache-ColdReload-AllRequests"]
    dbuf = res["DoubleBuffered-AsyncDMA-LoRA-Pipeline"]
    assert cold.hbm_cache_hit_pct == 0.0
    assert cold.pcie_gb_transferred > dbuf.pcie_gb_transferred * 8.0
    assert cold.efficiency_vs_oracle_pct < 50.0


def test_breaks_at_low_pcie_bandwidth_saturation() -> None:
    # At very low PCIe bandwidth (4 GB/s), DMA exceeds compute and stalls emerge
    cfg = LoraSwapConfig(n_steps=400, pcie_bw_gb_s=4.0, hbm_cache_slots=4)
    trace = generate_step_adapters(cfg, seed=42)
    m = simulate_lora_policy("DoubleBuffered-AsyncDMA-LoRA-Pipeline", trace, cfg)
    assert m.exposed_stall_ms > 0.0
    assert m.latency_hidden_pct < 100.0


def test_determinism_across_repeated_runs() -> None:
    r1 = run_benchmark(seed=13)
    r2 = run_benchmark(seed=13)
    assert r1["DoubleBuffered-AsyncDMA-LoRA-Pipeline"] == r2["DoubleBuffered-AsyncDMA-LoRA-Pipeline"]
