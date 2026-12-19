"""Multi-Tenant GPU Spatial/Temporal Sharing (MIG, CUDA MPS, Time-Slicing) Under Strict p99 SLOs.

Research lab `multi-tenant-slo-gpu-mig-mps` (Wave 21).
Keep this file free of relative imports so pytest discovery works cleanly from any CWD.
"""

__version__ = "1.0.0"
__all__ = [
    "gpu_fabric",
    "workloads",
    "schedulers",
    "run_benchmarks",
]
