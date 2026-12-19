"""Topology-Aware Collective Scheduling for 100K-GPU Hybrid NVLink/Clos + OCS Clusters.

Research lab `ring-allreduce-optical-reconfig` (Wave 17).
Keep this file free of relative imports so pytest discovery works cleanly from any CWD.
"""

__version__ = "1.0.0"
__all__ = [
    "fabric",
    "workloads",
    "schedulers",
    "run_benchmarks",
]
