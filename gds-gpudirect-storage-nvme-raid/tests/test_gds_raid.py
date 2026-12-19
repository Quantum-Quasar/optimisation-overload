"""Unit and parity tests for `gds-gpudirect-storage-nvme-raid/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import (
    StorageConfig,
    run_all_benchmarks,
    simulate_dataloaders,
    verify_raid5_gpu_xor_recovery,
)


def test_raid5_xor_exact_recovery_all_drives() -> None:
    for failed in range(7):
        mismatches, words = verify_raid5_gpu_xor_recovery(
            num_drives=8, stripe_words=128, failed_drive=failed, seed=42 + failed
        )
        assert mismatches == 0
        assert words == 128


def test_gds_eliminates_cpu_bounce_buffer() -> None:
    res = simulate_dataloaders(StorageConfig())
    assert res["GDS-StripeAligned-ZeroCopy"].cpu_bounce_mb == 0.0
    assert res["GDS-RAID5-Degraded-GPUXor"].cpu_bounce_mb == 0.0
    assert res["POSIX-PageCache-Bounce"].cpu_bounce_mb > 1000.0
    assert res["GDS-StripeAligned-ZeroCopy"].pcie_traffic_mb * 2.0 == res["POSIX-PageCache-Bounce"].pcie_traffic_mb


def test_gds_hides_io_behind_compute() -> None:
    cfg = StorageConfig(gpu_compute_ms=9.5)
    res = simulate_dataloaders(cfg)
    assert res["GDS-StripeAligned-ZeroCopy"].step_time_ms == cfg.gpu_compute_ms
    assert res["GDS-RAID5-Degraded-GPUXor"].step_time_ms == cfg.gpu_compute_ms
    assert res["POSIX-PageCache-Bounce"].step_time_ms > 4.0 * cfg.gpu_compute_ms


def test_unaligned_4kb_gds_hits_iops_wall() -> None:
    res = simulate_dataloaders(StorageConfig())
    assert res["Unaligned-Random-4KB-GDS"].effective_bw_gbs < 10.0
    assert res["Unaligned-Random-4KB-GDS"].read_amplification > 3.0
    assert res["GDS-StripeAligned-ZeroCopy"].effective_bw_gbs > 60.0


def test_deterministic_benchmarks() -> None:
    r1 = run_all_benchmarks(StorageConfig(seed=99))
    r2 = run_all_benchmarks(StorageConfig(seed=99))
    assert r1 == r2
