"""Deterministic cluster checkpointing simulator across 1K–100K GPUs.

Compares `ZeroStall-RDMACkpt` (double-buffered pinned host staging + 3-way cross-rack
RDMA peer replication) against:
- `Sync-ParallelFS`: synchronous Lustre / object-store checkpointing (shared PFS BW wall).
- `Async-LocalNVMe`: async flush to local NVMe SSDs (R=1 durability -> loses state on node
  failure, forcing rollback to infrequent PFS archival snapshots).
- `Unbuffered-HostCopy`: single-buffer GPU->Host copy blocking training until drain completes.

Calibrated to production H100/B200 scale reliability (MTTF_gpu = 50,000 GPU-hours ->
30.0 min cluster MTBF at 100,000 GPUs).
"""

from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class ClusterCkptConfig:
    num_gpus: int
    shard_size_gb: float = 16.0          # Sharded model+optimizer state per GPU (GB)
    step_time_s: float = 2.0             # Training step time (seconds)
    pcie_d2h_bw_gbps: float = 50.0       # PCIe Gen5 x16 effective D2H BW per GPU (GB/s)
    rdma_bg_bw_gbps: float = 18.0        # Throttled background NDR IB RDMA BW per GPU (GB/s)
    local_nvme_bw_gbps: float = 2.75     # Per-GPU share of local Gen5 NVMe write BW (GB/s)
    pfs_agg_bw_gbps: float = 1500.0      # Shared cluster Lustre/object-store aggregate BW (1.5 TB/s)
    mttf_gpu_hours: float = 50000.0      # Production per-GPU MTTF (~Llama-3 16K H100 telemetry)
    pinned_host_budget_gb: float = 64.0  # Pinned host staging budget per GPU (512 GB/node)
    rdma_replicas: int = 3               # 3-way cross-rack peer memory replication (local + 2 peers)
    pfs_archival_interval_steps: int = 250  # Infrequent background PFS archival for Async-LocalNVMe

    @property
    def cluster_mtbf_s(self) -> float:
        return (self.mttf_gpu_hours * 3600.0) / self.num_gpus

    @property
    def total_ckpt_volume_gb(self) -> float:
        return self.num_gpus * self.shard_size_gb


@dataclass(frozen=True)
class CkptMetrics:
    strategy: str
    num_gpus: int
    cluster_mtbf_min: float
    ckpt_interval_steps: int
    ckpt_window_s: float
    stall_per_ckpt_s: float
    async_drain_s: float
    pinned_host_gb_per_gpu: float
    replicas: int
    survives_node_failure: bool
    ckpt_stall_overhead_pct: float
    rollback_waste_pct: float
    restart_overhead_pct: float
    effective_goodput_pct: float


def _young_daly_steps(stall_s: float, mtbf_s: float, step_s: float, min_steps: int = 10, max_steps: int = 500) -> int:
    """Clamped discrete Young-Daly optimal checkpoint interval in steps."""
    if stall_s <= 0.0:
        return min_steps
    opt_s = math.sqrt(2.0 * stall_s * mtbf_s)
    steps = int(round(opt_s / step_s))
    return max(min_steps, min(max_steps, steps))


def simulate_strategy(
    cfg: ClusterCkptConfig,
    strategy: str,
    forced_interval_steps: int | None = None,
) -> CkptMetrics:
    """Evaluate steady-state training goodput, stall overhead, and rollback loss."""
    mtbf_s = cfg.cluster_mtbf_s
    t_pcie = cfg.shard_size_gb / cfg.pcie_d2h_bw_gbps
    t_rdma = ((cfg.rdma_replicas - 1) * cfg.shard_size_gb) / cfg.rdma_bg_bw_gbps
    t_nvme = cfg.shard_size_gb / cfg.local_nvme_bw_gbps
    t_pfs = cfg.total_ckpt_volume_gb / cfg.pfs_agg_bw_gbps

    if strategy == "Sync-ParallelFS":
        # Full training stall while all GPUs flush synchronously to shared PFS
        stall_s = t_pfs
        async_drain_s = 0.0
        pinned_gb = 0.0
        replicas = 3  # PFS erasure-coded/replicated
        survives = True
        interval_steps = (
            forced_interval_steps
            if forced_interval_steps is not None
            else _young_daly_steps(stall_s, mtbf_s, cfg.step_time_s, min_steps=10, max_steps=1000)
        )
        restart_s = min(300.0, 45.0 + 0.25 * t_pfs)
        rollback_window_s = interval_steps * cfg.step_time_s

    elif strategy == "Async-LocalNVMe":
        # Fast async write to local NVMe (small D2H staging pause), but R=1 local durability:
        # single node failure destroys local NVMe -> must roll back to archival PFS snapshot!
        stall_s = 0.08 + t_pcie * 0.25  # Handoff + partial PCIe contention
        async_drain_s = t_pcie + t_nvme
        pinned_gb = cfg.shard_size_gb
        replicas = 1
        survives = False
        interval_steps = (
            forced_interval_steps
            if forced_interval_steps is not None
            else 25
        )
        # If drain exceeds window, expose excess stall
        window_s = interval_steps * cfg.step_time_s
        if async_drain_s > window_s:
            stall_s += async_drain_s - window_s
        # On node failure, cluster rolls back to archival PFS snapshot (every 250 steps)
        restart_s = min(240.0, 45.0 + 0.18 * t_pfs)
        rollback_window_s = cfg.pfs_archival_interval_steps * cfg.step_time_s

    elif strategy == "Unbuffered-HostCopy":
        # Single host buffer without double-buffering: blocks GPU during D2H + RDMA drain
        stall_s = t_pcie + t_rdma
        async_drain_s = 0.0
        pinned_gb = cfg.shard_size_gb
        replicas = cfg.rdma_replicas
        survives = True
        interval_steps = (
            forced_interval_steps
            if forced_interval_steps is not None
            else _young_daly_steps(stall_s, mtbf_s, cfg.step_time_s, min_steps=10, max_steps=50)
        )
        restart_s = 18.0  # Fast peer-RAM recovery
        rollback_window_s = interval_steps * cfg.step_time_s

    elif strategy == "ZeroStall-RDMACkpt":
        # Double-buffered pinned host staging + throttled 3-way cross-rack RDMA peer push
        handoff_s = 0.03  # 30 ms copy-on-write / stream event handoff
        async_drain_s = t_pcie + t_rdma
        pinned_gb = 2.0 * cfg.shard_size_gb
        replicas = cfg.rdma_replicas
        survives = replicas >= 2
        interval_steps = (
            forced_interval_steps
            if forced_interval_steps is not None
            else _young_daly_steps(handoff_s, mtbf_s, cfg.step_time_s, min_steps=10, max_steps=50)
        )
        window_s = interval_steps * cfg.step_time_s
        # Zero steady-state stall when async_drain_s <= window_s
        stall_s = handoff_s + max(0.0, async_drain_s - window_s)
        restart_s = 18.0  # Sub-20s in-memory RDMA peer recovery
        rollback_window_s = interval_steps * cfg.step_time_s

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    window_s = interval_steps * cfg.step_time_s
    # Expected time fractions per MTBF cycle:
    # - Checkpoint stall fraction: stall_s / (window_s + stall_s)
    # - Expected lost work per failure: 0.5 * rollback_window_s (capped by MTBF)
    # - Restart time per failure: restart_s
    # Goodput = useful_work / total_wall_time
    # In one MTBF of running time:
    #   ckpt_stall_time = (mtbf_s / (window_s + stall_s)) * stall_s
    #   useful_before_fail = mtbf_s - ckpt_stall_time
    #   rollback_lost = min(useful_before_fail, 0.5 * rollback_window_s)
    #   net_useful = max(0.0, useful_before_fail - rollback_lost)
    #   total_cycle = mtbf_s + restart_s
    ckpt_stall_time = mtbf_s * (stall_s / (window_s + stall_s))
    useful_before_fail = max(0.0, mtbf_s - ckpt_stall_time)
    rollback_lost = min(useful_before_fail, 0.5 * rollback_window_s)
    net_useful = max(0.0, useful_before_fail - rollback_lost)
    total_cycle = mtbf_s + restart_s

    goodput_pct = 100.0 * net_useful / total_cycle
    stall_pct = 100.0 * ckpt_stall_time / total_cycle
    rollback_pct = 100.0 * rollback_lost / total_cycle
    restart_pct = 100.0 * restart_s / total_cycle

    return CkptMetrics(
        strategy=strategy,
        num_gpus=cfg.num_gpus,
        cluster_mtbf_min=round(mtbf_s / 60.0, 2),
        ckpt_interval_steps=interval_steps,
        ckpt_window_s=round(window_s, 2),
        stall_per_ckpt_s=round(stall_s, 3),
        async_drain_s=round(async_drain_s, 3),
        pinned_host_gb_per_gpu=round(pinned_gb, 1),
        replicas=replicas,
        survives_node_failure=survives,
        ckpt_stall_overhead_pct=round(stall_pct, 2),
        rollback_waste_pct=round(rollback_pct, 2),
        restart_overhead_pct=round(restart_pct, 2),
        effective_goodput_pct=round(goodput_pct, 2),
    )


def run_benchmark_matrix() -> dict:
    gpu_scales = [1024, 8192, 32768, 100000]
    strategies = ["Sync-ParallelFS", "Async-LocalNVMe", "Unbuffered-HostCopy", "ZeroStall-RDMACkpt"]
    out = {}
    for n in gpu_scales:
        cfg = ClusterCkptConfig(num_gpus=n)
        out[f"{n}_GPUs"] = [asdict(simulate_strategy(cfg, st)) for st in strategies]
    # Also evaluate forced frequent checkpointing (every 10 steps) at 100K GPUs
    cfg_100k = ClusterCkptConfig(num_gpus=100000)
    out["100000_GPUs_fixed10steps"] = [
        asdict(simulate_strategy(cfg_100k, st, forced_interval_steps=10)) for st in strategies
    ]
    return out


def _print_matrix(mat: dict) -> None:
    for key, rows in mat.items():
        print(f"\n=== {key} (MTBF={rows[0]['cluster_mtbf_min']:.1f} min) ===")
        print(f"{'Strategy':<22} {'Intv':>5} {'Stall(s)':>9} {'Drain(s)':>8} {'R':>2} {'Stall%':>7} {'Rollb%':>7} {'Rest%':>6} {'Goodput%':>9}")
        for r in rows:
            print(
                f"{r['strategy']:<22} "
                f"{r['ckpt_interval_steps']:5d} "
                f"{r['stall_per_ckpt_s']:9.3f} "
                f"{r['async_drain_s']:8.3f} "
                f"{r['replicas']:2d} "
                f"{r['ckpt_stall_overhead_pct']:7.2f} "
                f"{r['rollback_waste_pct']:7.2f} "
                f"{r['restart_overhead_pct']:6.2f} "
                f"{r['effective_goodput_pct']:9.2f}"
            )


if __name__ == "__main__":
    _print_matrix(run_benchmark_matrix())
