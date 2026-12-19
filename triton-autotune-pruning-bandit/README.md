# Triton Kernel Autotuning Search-Space Pruning via Successive-Halving Bandits

## Problem Statement
Triton GEMM and attention kernels expose combinatorial tile, warp, and pipeline-stage spaces (360+ configs across `BLOCK_M`, `BLOCK_N`, `BLOCK_K`, `num_warps`, `num_stages`). Exhaustive autotuning pays severe JIT compile + warmup latency, while uniform random sampling and single-axis coordinate ascent suffer 29%–59% throughput regret on non-convex shared-memory and register cliffs.

## Tested Pathways
- **Novel Algorithm 1 (`Roofline-Anchored-SHA-Bandit`)**: Static SMEM/register feasibility pruning + zero-cost roofline pre-ranking + 5-rung Successive Halving ($\eta = 2$, reps $1 \to 2 \to 4 \to 8 \to 16$).
- **Novel Algorithm 2 (`Hyperband-Surrogate-Contextual-Pruner`)**: Diverse 16-arm low-fidelity probe + quadratic ridge-regression surrogate + tight 3-rung Hyperband bracket ($\eta = 3$, reps $2 \to 6 \to 16$).
- **Dead End D1 (`DeadEnd-D1-Exhaustive-Grid-Autotune`)**: Compiles and evaluates all 360 configs at full fidelity.
- **Dead End D2 (`DeadEnd-D2-Uniform-Random-Small-Sample`)**: Samples 8 random configs at full fidelity without pruning.
- **Dead End D3 (`DeadEnd-D3-Greedy-Coordinate-Ascent`)**: Tunes one knob at a time from a conservative default.

## Headline Results (H100 FP16, 360-Config Space, Seed=42)
| Method | Square-4096 | Decode-Tall | LongK-8192 | Prefill-8192 | Budget Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Roofline-Anchored-SHA-Bandit` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **11.78x** |
| `Hyperband-Surrogate-Contextual-Pruner` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **22.83x–24.25x** |
| `DeadEnd-D1-Exhaustive-Grid-Autotune` | 100.0% | 100.0% | 100.0% | 100.0% | 1.00x |
| `DeadEnd-D2-Uniform-Random-Small-Sample` | 100.0% | 56.9% | 40.2% | 93.8% | 40.31x |
| `DeadEnd-D3-Greedy-Coordinate-Ascent` | 70.8% | 70.8% | 65.3% | 70.8% | 24.81x |

## Reproduction
```bash
/usr/bin/lean triton-autotune-pruning-bandit/proofs.lean
python3 triton-autotune-pruning-bandit/verify.py
pytest -q triton-autotune-pruning-bandit/
```
