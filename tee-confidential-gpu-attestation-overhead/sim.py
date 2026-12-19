"""Deterministic Confidential GPU (H100 CC + Intel TDX) PCIe Bounce-Buffer & Batch Amortization Simulator.

Models an H100 Confidential Computing (CC-On) + Intel TDX serving pipeline comparing:
  1. Unencrypted Baseline (native PCIe Gen5 x16 async DMA + zero-overhead HBM3 compute)
  2. Naive Synchronous Bounce-Buffer CC (serialized SWIOTLB copy + AES-256-GCM + sync H2D/D2H)
  3. Frequent Re-Attestation CC (SPDM/TDX quote verification every N_att batches + sync bounce buffer)
  4. ConfGPU-BounceOpt (double-buffered async ping-pong DMA streams + pinned AES-GCM ring + session attestation)
  5. Single-Buffer Async CC (ablation: single bounce buffer cannot overlap H2D(i+1) with D2H(i))
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class HardwareProfile:
    """Calibrated H100 CC + Intel TDX hardware parameters exhibiting PCIe-to-HBM crossover."""

    # Interior HBM3 compute (invariant between CC-On and Unencrypted)
    hbm_weight_load_ms: float = 0.45       # Fixed per-step HBM3 weight read floor (ms)
    compute_per_sample_ms: float = 0.24    # Tensor-core compute per batch element (ms)

    # PCIe Gen5 x16 boundary transfer (bytes per sample: H2D activations/tokens + D2H logits/KV)
    payload_mb_per_sample: float = 2.0     # MB transferred across PCIe per sample (H2D + D2H)
    pcie_plain_gbps: float = 52.0          # Effective unencrypted PCIe Gen5 x16 DMA (GB/s)
    pcie_cc_gbps: float = 24.0             # Effective encrypted PCIe + SWIOTLB bounce-buffer copy (GB/s)

    # Fixed per-transfer / crypto / attestation latencies
    dma_launch_plain_ms: float = 0.04      # Unencrypted DMA descriptor + kernel launch (ms)
    aes_gcm_fixed_ms: float = 0.95         # Fixed AES-256-GCM IV/tag setup + SWIOTLB bounce-buffer sync (ms)
    stream_sync_ms: float = 0.035          # Residual async stream event sync overhead in double-buffering (ms)
    attestation_ms: float = 28.0           # Full SPDM + H100 CC + TDX quote verification handshake (ms)


@dataclass(frozen=True)
class ModeResult:
    mode: str
    batch_size: int
    mean_step_ms: float
    p99_step_ms: float
    throughput_sps: float
    overhead_pct: float
    hbm_compute_ms: float
    pcie_comm_ms: float
    attest_amort_ms: float


def _hbm_compute_ms(batch_size: int, hw: HardwareProfile) -> float:
    """Interior HBM3 compute time (zero CC overhead inside H100 HBM)."""
    return hw.hbm_weight_load_ms + hw.compute_per_sample_ms * batch_size


def _pcie_plain_ms(batch_size: int, hw: HardwareProfile) -> float:
    payload_gb = (hw.payload_mb_per_sample * batch_size) / 1000.0
    return hw.dma_launch_plain_ms + (payload_gb / hw.pcie_plain_gbps) * 1000.0


def _pcie_cc_ms(batch_size: int, hw: HardwareProfile) -> float:
    payload_gb = (hw.payload_mb_per_sample * batch_size) / 1000.0
    return hw.aes_gcm_fixed_ms + (payload_gb / hw.pcie_cc_gbps) * 1000.0


def simulate_serving_trace(
    mode: str,
    batch_size: int,
    n_batches: int = 200,
    hw: HardwareProfile | None = None,
    seed: int = 42,
    reattest_interval: int = 5,
    session_batches: int = 10_000,
    unencrypted_ref_ms: float | None = None,
) -> ModeResult:
    """Run deterministic multi-batch serving trace with small realistic micro-jitter."""
    hw = hw or HardwareProfile()
    rng = np.random.default_rng(seed)

    comp_base = _hbm_compute_ms(batch_size, hw)
    comp_trace = comp_base * np.clip(1.0 + rng.normal(0.0, 0.015, size=n_batches), 0.95, 1.05)

    plain_io_base = _pcie_plain_ms(batch_size, hw)
    cc_io_base = _pcie_cc_ms(batch_size, hw)
    plain_io = plain_io_base * np.clip(1.0 + rng.normal(0.0, 0.015, size=n_batches), 0.95, 1.05)
    cc_io = cc_io_base * np.clip(1.0 + rng.normal(0.0, 0.015, size=n_batches), 0.95, 1.05)

    if mode == "unencrypted":
        steps = np.maximum(comp_trace, plain_io) + 0.01
        comm_reported = plain_io_base
        att_amort = 0.0
    elif mode == "naive_sync_cc":
        att_amort = hw.attestation_ms / float(session_batches)
        steps = comp_trace + cc_io + att_amort
        comm_reported = cc_io_base
    elif mode == "frequent_reattest_cc":
        steps = comp_trace + cc_io
        att_mask = (np.arange(n_batches) % reattest_interval) == 0
        steps = steps + np.where(att_mask, hw.attestation_ms, 0.0)
        comm_reported = cc_io_base
        att_amort = hw.attestation_ms / float(reattest_interval)
    elif mode == "confgpu_bounceopt":
        att_amort = hw.attestation_ms / float(session_batches)
        steps = np.empty(n_batches, dtype=np.float64)
        steps[0] = comp_trace[0] + cc_io[0] + hw.stream_sync_ms + att_amort
        if n_batches > 1:
            steps[1:] = np.maximum(comp_trace[1:], cc_io[1:]) + hw.stream_sync_ms + att_amort
        comm_reported = cc_io_base
    elif mode == "single_buffer_async_cc":
        att_amort = hw.attestation_ms / float(session_batches)
        steps = comp_trace + 0.65 * cc_io + hw.stream_sync_ms + att_amort
        comm_reported = cc_io_base
    else:
        raise ValueError(f"Unknown mode: {mode}")

    mean_ms = float(np.mean(steps))
    p99_ms = float(np.percentile(steps, 99))
    throughput_sps = (batch_size / mean_ms) * 1000.0
    ref_ms = mean_ms if unencrypted_ref_ms is None else unencrypted_ref_ms
    overhead_pct = ((mean_ms - ref_ms) / ref_ms) * 100.0

    return ModeResult(
        mode=mode,
        batch_size=batch_size,
        mean_step_ms=mean_ms,
        p99_step_ms=p99_ms,
        throughput_sps=throughput_sps,
        overhead_pct=overhead_pct,
        hbm_compute_ms=comp_base,
        pcie_comm_ms=comm_reported,
        attest_amort_ms=att_amort,
    )


def run_batch_amortization_sweep(
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
    n_batches: int = 200,
    hw: HardwareProfile | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Sweep batch sizes 1..128 to find exact B* where ConfGPU-BounceOpt overhead drops below 5%."""
    hw = hw or HardwareProfile()
    modes = ("unencrypted", "confgpu_bounceopt", "naive_sync_cc", "frequent_reattest_cc", "single_buffer_async_cc")
    table: dict[int, dict[str, ModeResult]] = {}

    for B in batch_sizes:
        base_res = simulate_serving_trace("unencrypted", B, n_batches=n_batches, hw=hw, seed=seed)
        row: dict[str, ModeResult] = {"unencrypted": base_res}
        for m in modes[1:]:
            row[m] = simulate_serving_trace(
                m, B, n_batches=n_batches, hw=hw, seed=seed, unencrypted_ref_ms=base_res.mean_step_ms
            )
        table[B] = row

    b_star_5pct = next((B for B in batch_sizes if table[B]["confgpu_bounceopt"].overhead_pct < 5.0), None)
    b_star_2pct = next((B for B in batch_sizes if table[B]["confgpu_bounceopt"].overhead_pct < 2.0), None)
    naive_b_star_5pct = next((B for B in batch_sizes if table[B]["naive_sync_cc"].overhead_pct < 5.0), None)

    return {
        "batch_sizes": list(batch_sizes),
        "table": table,
        "b_star_5pct": b_star_5pct,
        "b_star_2pct": b_star_2pct,
        "naive_b_star_5pct": naive_b_star_5pct,
    }


def theoretical_hiding_crossover_b_star(hw: HardwareProfile | None = None) -> int:
    """Analytical batch size B* where interior HBM compute hides encrypted PCIe bounce-buffer DMA."""
    hw = hw or HardwareProfile()
    c_io_ms = hw.payload_mb_per_sample / hw.pcie_cc_gbps  # ms per sample
    b_hide = max(
        1,
        math.ceil((hw.aes_gcm_fixed_ms - hw.hbm_weight_load_ms) / max(hw.compute_per_sample_ms - c_io_ms, 1e-9)),
    )
    b_sync = max(1, math.ceil((20.0 * hw.stream_sync_ms - hw.hbm_weight_load_ms) / hw.compute_per_sample_ms))
    return max(b_hide, b_sync)


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    res = run_batch_amortization_sweep()
    b_theo = theoretical_hiding_crossover_b_star()
    elapsed = time.perf_counter() - t0
    print(f"ConfGPU-BounceOpt simulation completed in {elapsed:.3f}s")
    print(
        f"Analytical hiding crossover B*_theo={b_theo} | "
        f"Empirical <5% crossover: ConfGPU-BounceOpt B*={res['b_star_5pct']} "
        f"(<2% at B={res['b_star_2pct']}) | Naive Sync CC B*={res['naive_b_star_5pct']}"
    )
    print("\nBatch | Unenc (ms) | BounceOpt (ms / ovh%) | NaiveSync (ms / ovh%) | FreqReAtt (ms / ovh%) | SingleBuf (ovh%)")
    print("-" * 112)
    for B in res["batch_sizes"]:
        row = res["table"][B]
        u = row["unencrypted"]
        opt = row["confgpu_bounceopt"]
        ns = row["naive_sync_cc"]
        fr = row["frequent_reattest_cc"]
        sb = row["single_buffer_async_cc"]
        print(
            f"{B:5d} | {u.mean_step_ms:10.3f} | "
            f"{opt.mean_step_ms:7.3f} ({opt.overhead_pct:+6.2f}%)   | "
            f"{ns.mean_step_ms:7.3f} ({ns.overhead_pct:+6.2f}%)   | "
            f"{fr.mean_step_ms:7.3f} ({fr.overhead_pct:+7.1f}%)  | "
            f"{sb.overhead_pct:+6.2f}%"
        )
