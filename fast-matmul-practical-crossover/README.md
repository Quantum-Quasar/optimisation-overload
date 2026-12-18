# Fast Matrix Multiplication Practical Crossover (`fast-matmul-practical-crossover`)

**Audit Section:** Sec 3, 5.4 (Wave 12 / Loop 8, 2026-12-18)  
**Focus:** Exact bilinear matrix multiplication (Strassen, Winograd-Strassen, AlphaTensor, Laderman $3\times 3$, galactic $\omega < 2.372$ & $9/4$-exponent) vs cuBLAS/WGMMA/BLAS3 GEMM across numerical stability, cache hierarchy, and Tensor Core rooflines.

## Problem Statement & Baselines

Sub-cubic matrix multiplication algorithms reduce asymptotic FLOPs from $O(N^3)$ to $O(N^\omega)$ ($\omega = \log_2 7 \approx 2.8074$ for Strassen, $\omega \approx 2.3716$ for Alman-Williams/Duan-Wu-Zhou), yet modern AI accelerators (H100, B200, Sapphire Rapids AMX) rarely deploy them in production. This lab quantifies the exact **practical crossover dimension $N^*(k)$**, **numerical stability wall**, and **memory-bandwidth wall** against strong baselines:

- **Strong Baselines:** Exact FP64 BLAS3 GEMM (`A @ B`), IEEE-accurate BF16/FP16 Tensor Core GEMM (low-precision inputs with FP32 accumulation), and calibrated cuBLAS/WGMMA rooflines for **NVIDIA H100-SXM5** (FP16/BF16 & FP8), **NVIDIA B200-SXM** (FP16/BF16 & FP8), and **Intel Xeon Sapphire Rapids 8480+** (AVX-512 FP32 & AMX-BF16).
- **Novel Algorithms Introduced:**
  1. **`SS-Strassen-TC`** (*Scale-Stabilized Hybrid-Precision Winograd-Strassen*): $O(N^2)$ exact diagonal equilibration ($D_A^{-1} A$, $B D_B^{-1}$) + FP32 addition trees + per-leaf absmax normalization that unlocks IEEE **FP16 Tensor Core leaves** ($8\times$ smaller unit roundoff than BF16 at **identical** H100/B200 TFLOPS, with overflow mathematically eliminated) + adaptive depth gate $k^*(N, M, K, \rho_{\text{eq}})$.
  2. **`LW-Winograd-TC`** (*In-Place 2-Buffer Epilogue-Fused Winograd-Strassen*): Reuses output quadrants $C_{11..22}$ as live accumulators, bounding workspace strictly below $\frac{2}{3} N^2$ (exact $3.50\times$ reduction vs naive 7-buffer Strassen) and cutting HBM addition traffic $52.6\%$ ($\alpha_{\text{mem}}: 38 \to 18$).

## Headline Quantitative Results

### 1. Exactness & Workspace Verification
- **FP64 Exact Parity:** All real bilinear algorithms (`strassen_k2`, `winograd_k2`, `lw_winograd_k3`, `ss_strassen_k2`, `alphatensor_4x4_49`, `laderman_3x3`) match FP64 BLAS3 to $\le 2.31 \times 10^{-15}$ Frobenius relative error.
- **Mod-2 ($\mathbb{Z}_2$) Exactness vs Real Failure:** `strassen_mod2_f2` has `0` mismatches over $\mathbb{F}_2$, but misapplying $\mathbb{Z}_2$ sign-collapsed tensors (as in AlphaTensor $\langle 4,4,4; 47 \rangle_{\mathbb{Z}_2}$) to real/FP matrices causes **`240.5%`** Frobenius relative error.
- **`LW-Winograd-TC` Workspace:** Exact match to $W_{\text{LW}}(N, k) = \frac{2}{3} N^2 (1 - 4^{-k}) < \frac{2}{3} N^2$ across $k \in \{1,2,3,4\}$ (`0.6641 N^2` at $k=4$, exact **`3.50x`** reduction vs naive).

### 2. Numerical Stability (BF16 Tensor Core Workload, $N=128$, relative to BF16 TC-GEMM)

| Matrix Regime | Naive BF16 Winograd $k=2$ (p99) | Naive BF16 Winograd $k=3$ (p99) | `SS-Strassen-TC` FP32-in $k=2$ (Frob / p99) | `SS-Strassen-TC` BF16-in $k=1$ (Frob / p99) |
| :--- | :---: | :---: | :---: | :---: |
| `well_conditioned` | `7.2x` | `18.6x` | **`0.92x` / `0.73x`** | **`1.048x` / `0.995x`** |
| `ill_conditioned` ($\kappa=10^4$) | `8.3x` | `22.3x` | **`0.91x` / `0.85x`** | **`1.051x` / `1.035x`** |
| `llm_outlier_12sigma` ($\pm 12\sigma$) | `59.1x` | **`207.4x`** | **`1.03x` / `0.76x`** | **`1.031x` / `0.979x`** |
| `block_scale_imbalance` ($10^4\times$) | `1,808.0x` | **`7,062.4x`** | **`0.33x` / `0.79x`** | **`1.012x` / `1.042x`** |

### 3. Hardware Roofline Crossover $N^*(k)$ & Speedup vs cuBLAS/GEMM

| Hardware (Ridge FLOP/B) | Unfused Strassen $N^*(1)$ | `SS-Strassen-TC` $N^*(1)$ | `LW-Winograd-TC` $N^*(1)$ | `SS-Strassen-TC` 16K ($k=1$) | `SS-Strassen-TC` 32K ($k=2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **H100 FP16/BF16** (`248.1`) | `20,544` | **`13,312`** | **`11,712`** | **`1.027x`** (vs `0.967x` unfused) | **`1.130x`** |
| **H100 FP8** (`472.6`) | `37,504` | `21,312` | `19,648` | `0.960x` (slower) | `1.024x` |
| **B200 FP16/BF16** (`241.9`) | `20,992` | **`14,272`** | **`12,864`** | **`1.020x`** (vs `0.963x` unfused) | **`1.121x`** |
| **B200 FP8** (`461.2`) | `37,312` | `21,952` | `20,416` | `0.952x` (slower) | `1.014x` |
| **Sapphire Rapids AVX-512** (`9.6`) | `1,472` | `1,280` | `1,280` | `1.136x` | `1.296x` |
| **Sapphire Rapids AMX-BF16** (`289.5`) | `21,440` | `11,584` | `4,160` | `1.032x` | `1.133x` |

### 4. Falsified Regimes (Graveyard Highlights)
- **Rectangular LLM Decode ($M \in \{1..256\}, N=K=8192$ on H100 FP16):** Strassen is **`0.217x–0.265x`** (**3.8x–4.6x slower** than cuBLAS GEMV/tall-skinny GEMM).
- **Galactic Algorithms ($\omega < 2.372$ & $\omega = 9/4$):** Even hypothetical $\omega = 2.25$ with $C=10^{10}$ requires $N^* = 10^{12.93} > 10^{12}$ ($>4.3\times 10^8$ Exabytes DRAM).
- **CPU Unfused Python/NumPy FP64 Wall-Clock:** $N=512$ (`0.325x`), $N=1024$ (`0.294x`), $N=2048$ (`0.491x`) — strided quadrant copies keep unfused Python Strassen below BLAS3 crossover until $N > 4096$.

## Exact Reproduction Commands

```bash
# 1. Run full self-contained verifier (<15s, includes Lean 4 proof check)
python3 fast-matmul-practical-crossover/verify.py

# 2. Run pytest unit & numerical-parity tests
pytest -q fast-matmul-practical-crossover/tests

# 3. Verify machine-checked Lean 4.36.0 core proofs directly (7 theorems, 0 sorry)
/usr/bin/lean fast-matmul-practical-crossover/proofs.lean

# 4. Regenerate full JSON benchmark artifacts
python3 fast-matmul-practical-crossover/benchmarks.py
```

## Directory Structure
- `algorithms.py`: Exact Strassen, Winograd, `LW-Winograd-TC`, `SS-Strassen-TC`, `4x4` rank-49, Laderman `3x3` rank-23, mod-2 $\mathbb{F}_2$, IEEE BF16/FP16 TC simulator, and adversarial LLM matrix generators.
- `roofline.py`: Calibrated H100, B200, and Sapphire Rapids roofline + cache-hierarchy crossover model, rectangular decode analysis, and galactic crossover bounds.
- `PROOFS.md`: Formal closed-form derivations and stability/crossover theorems.
- `proofs.lean`: 7 machine-checked theorems in pure Lean 4.36.0 core (`Init` only).
- `benchmarks.py` / `benchmark_results.json`: Deterministic benchmark runner and saved outputs.
- `verify.py` / `claim.json` / `tests/test_fast_matmul.py`: Verification contract and test suite.
