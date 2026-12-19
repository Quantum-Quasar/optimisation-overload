"""On-policy asynchronous RLVR beyond tau=2 with importance-weight variance reduction.

Compares Sync GRPO, Unbounded Async RLVR, StaleGuard-StreamRL (Loop 9 baseline),
Unclipped IS Async RLVR, and novel ClipIS-AsyncRLVR (dual-clipped IS ratio +
adaptive KL-penalty trust region + ESS-adaptive staleness gate + periodic
speculative draft-model weight sync).

No relative imports are used in this package initializer.
"""

__version__ = "1.0.0"
__all__ = [
    "theory",
    "simulator",
    "benchmarks",
]
