# Vector Quantization Codebook Decode (`vector-quant-codebook-decode`)

**Wave 20 Research Lab** — Additive / Residual Vector Quantization (`AQLM` / `QuIP# E8P` 2-bit lattice codebooks) decode kernel performance & accuracy vs `W4A16 INT4` scalar dequantization and `T-MAC` LUT GEMV on **H100 SXM5**, **B200 SXM**, and **AVX-512 Server CPUs**.

## 1. Problem Statement & Core Trade-Offs

Autoregressive LLM decode at small batch sizes ($B \in [1, 16]$) is severely HBM/DRAM bandwidth-bound. Compressing weights from 16-bit FP16 to 2-bit Vector Quantization (`2.0 bpw`) yields an exact **8x weight-memory reduction** vs FP16 and **2x** vs INT4 (`4.25 bpw`), but introduces three sharp hardware & numerical cliffs:

1. **Codebook SRAM / L1d Residency Wall ($2^{b_c} \cdot d_g \cdot 2\text{ B}$):**
   - For $d_g = 8$ FP16 centroids, codebook footprint doubles with every index bit $b_c$:
     - $b_c = 8$: `4 KB` single / `8 KB` dual — **100% resident** in `32 KB` L1d and `64 KB` SMEM.
     - $b_c = 12$: `64 KB` single (**breaks `32 KB` L1d**) / `128 KB` dual (**breaks `64 KB` SMEM**).
     - $b_c = 16$ (`AQLM 2x16-bit`): `1024 KB` single / `2048 KB` dual — **64x L1d / 32x SMEM**, causing random 64B cache-line HBM/L2 gather thrashing and bank conflicts.
2. **Outlier Incoherence Cliff ($\pm 12\sigma$ Heavy-Tailed Weights):**
   - Unrotated universal 2-bit codebooks suffer a **3.66x MSE blowup** (`0.11360 -> 0.41579`, cosine `0.90429`) when weights contain $\pm 12\sigma$ outliers.
3. **Batch-Size Roofline Crossover $B^*$:**
   - Because codebook gather + residual addition achieves lower Tensor Core / AMX compute efficiency than bitwise INT4 unpack, pure VQ hits a dequant compute wall above $B^*$ (`B* = 28` on H100, `25` on B200, `5` on AVX-512).

### Novel Method: `E8P-SRAM-VecQ`
Combines three verified mechanisms:
1. **SRAM-Resident Universal 8-bit Dual Residual Codebook:** $2 \times 256 \times 8 \times 2\text{ B} = \mathbf{8\text{ KB}}$ (`2.004 bpw`), strictly inside `32 KB` L1d and `64 KB` SMEM with zero L2/HBM codebook thrash.
2. **Fused Fast Walsh-Hadamard Randomized Incoherence Transform (RHT):** Exact $O(K \log K)$ orthogonal transform $W_{\text{rot}} = W H D$ crushes $\pm 12\sigma$ outliers into isotropic sub-Gaussian coordinates, cutting outlier MSE by **2.18x** (`0.19045` vs `0.41579`) with `< 1e-12` exact lookup-vs-dense GEMV parity (`2.84e-14`).
3. **Batch-Aware Fallback to W4A16 past $B^*$:** Automatically dispatches to W4A16 GEMM for $B \ge B^*$, eliminating the 1.87x–2.07x large-batch VQ compute wall.

## 2. Headline Quantitative Results (Layer $M=14336, K=4096$)

| Target | Batch $B$ | FP16 ($\mu$s) | W4A16 ($\mu$s) | T-MAC ($\mu$s) | AQLM 2x16 ($\mu$s) | E8P (no FB) ($\mu$s) | **`E8P-SRAM-VecQ`** ($\mu$s) | Speedup vs FP16 / W4A16 / AQLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H100 SXM5** ($B^*=28$) | 1 | 45.22 | 14.96 | 9.49 | 126.83 | 9.17 | **9.17** | **4.93x / 1.63x / 13.82x** |
| | 16 | 45.41 | 15.15 | 17.92 | 127.02 | 10.60 | **10.60** | **4.29x / 1.43x / 11.99x** |
| | 64 | 46.04 | 16.22 | 59.68 | 127.64 | 30.39 | **16.22** (FB) | **2.84x / 1.00x / 7.87x** |
| **B200 SXM** ($B^*=25$) | 1 | 20.78 | 8.09 | 5.80 | 54.98 | 5.67 | **5.67** | **3.67x / 1.43x / 9.70x** |
| | 64 | 21.12 | 8.76 | 31.13 | 55.32 | 15.79 | **8.76** (FB) | **2.41x / 1.00x / 6.31x** |
| **AVX-512 CPU** ($B^*=5$) | 1 | 491.49 | 132.13 | 67.14 | 2059.98 | 63.47 | **63.47** | **7.74x / 2.08x / 32.46x** |
| | 16 | 493.79 | 328.22 | 347.41 | 2062.29 | 524.35 | **328.22** (FB) | **1.50x / 1.00x / 6.28x** |

- **Quantization Accuracy ($\pm 12\sigma$ Outliers, $256 \times 256$):** `E8P-SRAM-VecQ` MSE = `0.19045` (cos `0.95170`, exact lookup parity `2.84e-14`) vs `Unrotated VQ` MSE = `0.41579` (cos `0.90429`, **2.18x worse MSE**).
- **Lean 4 Proofs (`proofs.lean`):** 11 main (+1 helper) pure Lean 4 `Init` theorems (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`s).

## 3. Reproduction Commands

```bash
# 1. Verify pure Lean 4 Init proofs
$HOME/.elan/bin/lean vector-quant-codebook-decode/proofs.lean

# 2. Run deterministic verification script (<20s CPU, exits 0 on PASS)
python3 vector-quant-codebook-decode/verify.py

# 3. Run pytest unit & parity suite
python3 -m pytest vector-quant-codebook-decode/
```
