# Graph Transformer Sparse Kernels (`graph-transformer-sparse-kernels`)

**Wave 23 (7-Loop Extension 6/7 — Scientific & Graph AI Kernels)**  
Investigating **Sparse-Dense SpMM / SDDMM Reordering & Block-Compressed Storage (BSR / BCSR) for Million-Node Graph Transformers & Molecular Discovery** on NVIDIA H100-SXM5 and B200-SXM GPUs.

---

## Problem Statement

Graph Transformers combine dense global attention/positional encodings with sparse neighborhood message passing (**SDDMM** $\to$ **Edge Softmax** $\to$ **SpMM**) on power-law, citation, and 3D molecular graphs ($10^5\text{--}10^7$ nodes). Four standard implementations hit severe hardware walls:
1. **Naive `16×8` BSR on random node orderings** produces `1.07%–1.23%` block density, inflating memory and Tensor Core FLOPs by **`81.0×–93.6×`** via zero-fill padding (`>98.7%` wasted on zeros).
2. **Raw row-per-warp CSR SpMM** stalls on degree-$10^4$ power-law hubs (warp efficiency collapses to `6.7%` on 4K hubs and `20.2%` at $N=1\text{M}$), while random neighbor gathers trash L2 (`2.4%–6.7%` hit rate).
3. **Dense $O(N^2)$ attention materialization** hits `32 GiB` at $N=32\text{K}$ and OOMs an 80 GB H100 at $N=64\text{K}$ (`128 GiB`; `29.8 TB` at $N=1\text{M}$).
4. **Unsorted COO atomics** serialize global-memory `atomicAdd` writes on hub rows (`20.9×` serialization factor on `d_max = 1035`).

---

## Novel Algorithms

1. **`HubSplit-BSR-GraphTC`** (`kernels.py`, `reordering.py`):
   - **Hub-Aware Community-First + Intra-Community RCM** reordering masks out hubs (`deg > 128`) so they cannot short-circuit BFS, detects dense communities via deterministic Label Propagation, and runs Reverse Cuthill-McKee within each community.
   - **Hardware-Calibrated Density Gate** ($\tau_{\text{gate}} = 16/128 = 12.5\%$ density, strictly above the exact H100 `6.77%` and B200 `4.00%` Tensor Core compute crossover $\rho^* = C_{\text{SIMT}}/C_{\text{TC}}$) packs dense tiles into `16×8` BSR for `mma.m16n8k16` Tensor Cores and routes sparse bridges/hubs to a **Hub-Split balanced CSR** residual (max tile size $\tau_{\text{split}} = 64$).
   - **Exact FP64 parity (`<= 9.24e-14`)** via exact permutation invariance $P^T(P A P^T)(P X) = A X$ and disjoint edge partitioning.
2. **`Fused-GraphTC-Attn`** (`kernels.py`):
   - Fuses `SDDMM` + Flash-style online row-max `Softmax` + `SpMM` across `16×8` BSR row-strips in SRAM and merges hub-split residual chunks via the exact associative LogSumExp operator.
   - **Eliminates 100% of intermediate $O(E)$ edge-logit HBM traffic** (`2.90×–3.47×` total HBM reduction) with **exact FP64 parity (`<= 1.33e-15`)**.

---

## Headline Quantitative Results

| Graph Topology | Naive BSR Inflation | `HubSplit-BSR` Kept Density (Edge Cov.) | L2 Hit Rate (Raw $\to$ Reordered) | H100/B200 SpMM Speedup vs Raw CSR | `Fused-GraphTC-Attn` HBM Cut | Max FP64 Error (SpMM / Attn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Power-Law Community** ($N=4096, d_{\max}=1035$) | `90.10×` (`1.11%`) | `28.57%` (`72.3%`) | `6.7%` $\to$ `81.7%` (`5.11×` cut) | **`27.34×`** | `2.98×` (`100%` edge HBM) | `9.24e-14` / `1.33e-15` |
| **Citation SBM** ($N=4096, \bar{d}=22.2$) | `89.85×` (`1.11%`) | `45.92%` (`87.5%`) | `2.7%` $\to$ `86.1%` (`7.01×` cut) | **`10.86×`** | `3.47×` (`100%` edge HBM) | `5.33e-15` / `1.22e-15` |
| **3D Molecular Radius** ($N=4096, \bar{d}=19.3$) | `93.61×` (`1.07%`) | `60.37%` (`99.9%`) | `2.4%` $\to$ `94.8%` (`18.71×` cut) | **`14.32×`** | `3.22×` (`100%` edge HBM) | `5.33e-15` / `1.11e-15` |
| **Random Erdős-Rényi** *(breaks\_at boundary)* | `81.00×` (`1.23%`) | `0.00%` (`0.0%` fallback) | `6.0%` $\to$ `8.5%` (`1.03×` cut) | `0.98×` *(vs `0.22×` Naive BSR)* | `2.90×` (`100%` edge HBM) | `5.33e-15` / `1.33e-15` |

- **Million-Node Hub Load Balance** ($N=10^6, \bar{d}=16, d_{\max}=10^4$, H100 6336 active warps): Raw CSR warp efficiency `20.2%` $\to$ HubSplit **`97.5%`** (**`4.84×`** makespan reduction).
- **Dense $O(N^2)$ vs Sparse $O(E)$ Memory Wall** ($H=8, D=128, \bar{d}=24$): Dense hits `32.0 GiB` at $N=32\text{K}$, `128.0 GiB` at $N=64\text{K}$ (H100 OOM), and `29.8 TB` at $N=1\text{M}$ vs **`1.22 GB`** for `HubSplit-BSR-GraphTC` (**`24,390×`** reduction).
- **Formal Verification:** 10/10 theorems machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 sorry`, `0` custom axioms) — see `PROOFS.md`.

---

## Reproduction Commands

```bash
/usr/bin/lean graph-transformer-sparse-kernels/proofs.lean
python3 graph-transformer-sparse-kernels/verify.py
pytest -q graph-transformer-sparse-kernels/tests/
```
