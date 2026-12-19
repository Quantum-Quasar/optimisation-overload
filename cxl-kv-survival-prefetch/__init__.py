"""Hardware-Coherent CXL 3.1 / NVLink-C2C KV Fabrics with Learned Survival Prefetch.

Research lab `cxl-kv-survival-prefetch` (Audit v2 Frontier #6).
Keep this file free of relative imports so pytest discovery works cleanly from any CWD.
"""

__version__ = "1.0.0"
__all__ = [
    "hardware_fabric",
    "survival_model",
    "policies",
    "workloads",
    "simulator",
]
