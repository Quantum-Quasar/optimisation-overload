# Dynamic & Ragged LLM Compiler Lowering (`dynamic-shape-ragged-compiler/`)

**Wave 19 (7-Loop Extension 2/7 — Compiler & Codegen Frontiers)**

## Problem Statement

Continuous-batching LLM serving executes batches with wildly varying ragged sequence lengths ($L_i \in [128, 32768]$) and fluctuating batch sizes ($B \in [1, 256]$). Every naive compiler lowering strategy hits a distinct cliff:

1. **Eager ungraphed dispatch (`Eager-Ungraphed`)** suffers severe CPU kernel-launch stalls ($728\text{ kernels} \times 18\,\mu\text{s} \approx 13.1\,\text{ms/step}$), losing **49.4%–68.8%** of total time on small-batch and mixed decode.
2. **Static 2D padding (`Static-2D-Padded`)** and **naive power-of-2 1D bucketing (`Static-Pow2-1D`)** waste **88.1%–99.3%** FLOPs (2D) or **30.9%–34.8%** tokens on average and up to **50%** ($2\times$) worst-case at $2^k + 1$ (1D Pow2).
3. **Unguarded shape-specialized JIT (`Unguarded-ShapeSpec-JIT`, e.g., `torch.compile(dynamic=False)`)** triggers **16–999** recompilations on heavy-tailed traffic, losing **67.1%–98.3%** of total wall-clock time to compile storms.
4. **Unbounded CUDA Graph pools (`Unbounded-CUDAGraph-Pool`)** capture **437–990** unaliased graphs, exploding HBM footprint to **93.9–270.7 GB** and triggering immediate HBM OOM.

## Novel Algorithms

### 1. `SymGraph-RaggedDP` (Hybrid Ragged Varlen + Roofline-Cutoff $O(K N \log N)$ D&C DP Bucket Synthesis)
- **CSR-Packed Ragged Varlen Attention (`cu_seqlens`)**: Eliminates 100% of intra-batch sequence-length padding with **exact FP64 parity** (`max_abs_err = 0.0` vs per-sequence reference, eliminating `4.49x` 2D attention waste).
- **Roofline Launch-Sensitive Cutoff ($T_{\text{cutoff}}^*$)**: Computes the exact hardware token threshold above which GPU compute completely hides symbolic kernel dispatch. Batches with $T > T_{\text{cutoff}}^*$ (compute-bound prefills) route directly to a 1-time compiled symbolic-shape varlen kernel (**0% padding**, **0 unhidden launch stall**).
- **Exact $O(K N \log N)$ D&C DP Bucketizer + Shared-Pool HBM Cap**: Exploits the **Monge / Quadrangle Inequality** of 1D bucket padding cost (formally proved in `proofs.lean`) to synthesize globally optimal $K \le K_{\max} = \lfloor (M_{\max} - M_{\text{pool}}) / m_{\text{meta}} \rfloor$ CUDA Graph buckets over the launch-sensitive mass, matching $O(K N^2)$ reference DP to `<1e-10` while invariantly guaranteeing zero HBM OOM.

### 2. `GuardBudget-SymJIT` (Online Bounded-Recompile Hybrid Controller)
- Requires **zero offline workload histogram**. Warms up using the 1-time symbolic varlen kernel, synthesizes HBM-capped DP buckets online within a hard recompile budget $R_{\max}$ (`total_recompiles <= 1 + R_max = 3`), and promotes any out-of-range tail shape directly to the symbolic kernel.

## Headline Quantitative Results (Llama-3-70B FP8)

### H100-SXM5-TP4 (4.0 GB Graph HBM Budget)
| Policy | Pareto-HeavyTail (s / Pad% / HBM) | Zipfian-Skew (s / Pad% / HBM) | SmallBatch-Decode (s / Launch%) | Ragged-PrefillMix (s / Pad%) |
| :--- | :--- | :--- | :--- | :--- |
| `Eager-Ungraphed` `[NOT PROMISING]` | 32.24s / 0.0% / 0.00 GB (**49.4% launch**) | 341.92s / 0.0% / 0.00 GB | 26.83s / **64.4% launch** | 612.31s / 0.0% |
| `Static-2D-Padded` `[NOT PROMISING]` | 465.54s / **97.8%** / 4.54 GB (**OOM**) | 49560.04s / **99.3%** / 3.38 GB | 11.46s / 0.4% | 5128.02s / **88.1%** |
| `Static-Pow2-1D` `[NOT PROMISING]` | 20.36s / **30.9%** / 1.83 GB | 447.48s / **34.8%** / 1.85 GB | 9.61s / 0.4% (20.1% pad) | 874.88s / **31.5%** |
| `Unguarded-ShapeSpec-JIT` `[NOT PROMISING]` | 790.15s (**97.9% JIT**, 619 recomp) | 1113.24s (**70.3% JIT**, 626 recomp) | 29.64s (**67.5% JIT**, 16 recomp) | 1860.95s (**67.1% JIT**, 999 recomp) |
| `Unbounded-CUDAGraph-Pool` `[NOT PROMISING]` | 16.36s / 0.0% / **93.89 GB (OOM)** | 330.69s / 0.0% / **132.56 GB (OOM)** | 9.60s / 0.4% (3.44 GB) | 612.17s / **212.70 GB (OOM)** |
| `Symbolic-Varlen-Only` (Baseline) | 22.72s / 0.0% / 0.00 GB (18.9% launch) | 335.70s / 0.0% / 0.00 GB | 16.72s / 30.3% launch | 614.25s / 0.0% |
| **`SymGraph-RaggedDP`** `[PROMISING]` | **18.58s / 2.1% / 1.85 GB** | **332.81s / 0.0% / 1.85 GB** | **9.60s / 0.4% (0.0% pad)** | **614.24s / 0.0%** |
| **`GuardBudget-SymJIT`** `[PROMISING]` | **19.64s / 2.5% / 1.85 GB (3 recomp)** | **333.85s / 0.1% / 1.85 GB (3 recomp)** | **12.48s / 3.7% (2 recomp)** | **614.95s / 0.0% (3 recomp)** |

### B200-SXM-TP2 (6.0 GB Graph HBM Budget)
- **`SymGraph-RaggedDP`**: **15.80s** on `Pareto-HeavyTail` (1.90x vs Eager, 1.29x vs Symbolic, 49.85x vs Unguarded JIT, 2.71 GB HBM), **8.05s** on `SmallBatch-Decode` (3.19x vs Eager where launch hits 68.8%, 1.93x vs Symbolic), **273.93s** on `Zipfian-Skew` (1.34x vs Pow2), **504.93s** on `Ragged-PrefillMix` (1.42x vs Pow2).

## Formal Verification & Reproduction

```bash
# 1. Machine-checked Lean 4.36.0 core proofs (9 theorems, Init only, 0 sorry, 0 custom axioms)
/usr/bin/lean dynamic-shape-ragged-compiler/proofs.lean

# 2. Full verification contract
python3 dynamic-shape-ragged-compiler/verify.py

# 3. Unit, FP64 parity, DP exactness, and falsification tests
pytest -q dynamic-shape-ragged-compiler/

# 4. Print full benchmark tables
python3 dynamic-shape-ragged-compiler/benchmarks.py
```
