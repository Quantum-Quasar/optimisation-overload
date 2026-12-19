"""Pytest suite (>=6 thorough tests) for `async-inmemory-rdma-checkpoint-zero-stall`."""

from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import ClusterCkptConfig, run_benchmark_matrix, simulate_strategy


def test_deterministic_reproducibility():
    m1 = run_benchmark_matrix()
    m2 = run_benchmark_matrix()
    assert m1 == m2
    assert len(m1) == 5


def test_zerostall_dominates_all_baselines_across_1k_to_100k_gpus():
    for n in (1024, 8192, 32768, 100000):
        cfg = ClusterCkptConfig(num_gpus=n)
        zs = simulate_strategy(cfg, "ZeroStall-RDMACkpt")
        pfs = simulate_strategy(cfg, "Sync-ParallelFS")
        nvme = simulate_strategy(cfg, "Async-LocalNVMe")
        unbuf = simulate_strategy(cfg, "Unbuffered-HostCopy")
        assert zs.effective_goodput_pct > pfs.effective_goodput_pct
        assert zs.effective_goodput_pct > nvme.effective_goodput_pct
        assert zs.effective_goodput_pct > unbuf.effective_goodput_pct
        assert zs.survives_node_failure is True
        assert zs.replicas == 3


def test_zerostall_o1_drain_hidden_inside_checkpoint_window():
    for n in (1024, 8192, 32768, 100000):
        cfg = ClusterCkptConfig(num_gpus=n)
        zs = simulate_strategy(cfg, "ZeroStall-RDMACkpt")
        # Async PCIe D2H + RDMA peer push is O(1) in N and completely hidden inside window
        assert abs(zs.async_drain_s - 2.098) < 1e-2
        assert zs.async_drain_s < zs.ckpt_window_s
        assert zs.stall_per_ckpt_s == 0.03
        assert zs.pinned_host_gb_per_gpu == 2.0 * cfg.shard_size_gb
        assert zs.pinned_host_gb_per_gpu <= cfg.pinned_host_budget_gb


def test_sync_pfs_collapses_at_100k_gpus():
    cfg = ClusterCkptConfig(num_gpus=100000)
    pfs = simulate_strategy(cfg, "Sync-ParallelFS")
    pfs_10 = simulate_strategy(cfg, "Sync-ParallelFS", forced_interval_steps=10)
    zs = simulate_strategy(cfg, "ZeroStall-RDMACkpt")
    assert pfs.stall_per_ckpt_s > 1000.0
    assert pfs.effective_goodput_pct < 15.0
    assert pfs_10.effective_goodput_pct < 2.0
    assert zs.effective_goodput_pct > 98.0


def test_async_local_nvme_fails_node_durability_and_loses_goodput_at_100k():
    cfg = ClusterCkptConfig(num_gpus=100000)
    nvme = simulate_strategy(cfg, "Async-LocalNVMe")
    zs = simulate_strategy(cfg, "ZeroStall-RDMACkpt")
    assert nvme.replicas == 1
    assert nvme.survives_node_failure is False
    assert nvme.rollback_waste_pct > 10.0
    assert zs.effective_goodput_pct - nvme.effective_goodput_pct > 20.0


def test_unbuffered_host_copy_incurs_high_stall_at_10_step_cadence():
    cfg = ClusterCkptConfig(num_gpus=100000)
    unbuf = simulate_strategy(cfg, "Unbuffered-HostCopy", forced_interval_steps=10)
    zs = simulate_strategy(cfg, "ZeroStall-RDMACkpt", forced_interval_steps=10)
    assert unbuf.stall_per_ckpt_s > 2.0
    assert unbuf.ckpt_stall_overhead_pct > 9.0
    assert zs.ckpt_stall_overhead_pct < 0.2
    assert zs.effective_goodput_pct - unbuf.effective_goodput_pct > 9.0


def test_cluster_mtbf_scales_inversely_with_gpu_count():
    c1k = ClusterCkptConfig(num_gpus=1000)
    c100k = ClusterCkptConfig(num_gpus=100000)
    assert abs(c1k.cluster_mtbf_s / c100k.cluster_mtbf_s - 100.0) < 1e-6
    assert abs(c100k.cluster_mtbf_s - 1800.0) < 1e-6


def test_async_drain_overflow_exposes_stall_when_window_too_short():
    # If checkpoint window is 1 step = 1.0s < 2.098s drain, excess drain is exposed as stall
    cfg = ClusterCkptConfig(num_gpus=8192, step_time_s=1.0)
    zs_tight = simulate_strategy(cfg, "ZeroStall-RDMACkpt", forced_interval_steps=1)
    assert zs_tight.stall_per_ckpt_s > 1.0
