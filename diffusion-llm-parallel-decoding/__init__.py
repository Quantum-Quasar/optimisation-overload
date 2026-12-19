"""Masked Diffusion LLM Parallel Decoding vs Autoregressive + Speculative Decoding.

Research lab `diffusion-llm-parallel-decoding` (Wave 19).
Keep this file free of relative imports so pytest discovery works cleanly from any CWD.
"""

__version__ = "1.0.0"
__all__ = [
    "model_fabric",
    "coherence_sim",
    "decoders",
    "run_benchmarks",
]
