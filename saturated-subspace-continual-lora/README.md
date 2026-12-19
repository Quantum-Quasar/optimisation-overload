# Saturated-Subspace Continual LoRA Merging (`saturated-subspace-continual-lora/`)

**Wave 26 (Loop 2/15, 2028+ Frontier #6)** — Breaking the subspace saturation wall ($K \cdot r \gg d$, $K \ge 100$) of orthogonal continual LoRA merging (`OrthoSubspace-LoRA-Merge`) by composing mechanistic circuit localization (`CircuitGuard`), sparse circuit-routed orthogonal LoRA banks, and SVD spectral null-space reclamation.

---

## Problem Statement

Prior work (`continual-lora-merging-catastrophe/`) established that `OrthoSubspace-LoRA-Merge` achieves exact zero forgetting while $K \cdot r + r_0 \le d$, but hits an unavoidable pigeonhole wall once $K \cdot r + r_0 > d$. Its dense MoE fallback (`OrthoMoE-LoRA`) scales past saturation, but allocates dense $d_{\text{out}} \times d$ banks and pays full $2 d_{\text{out}} d$ active FLOPs per token without exploiting mechanistic circuit sparsity (`CircuitGuard`) or decaying adapter singular spectra.

This lab benchmarks **$K \in \{28, 100, 128\}$** sequential rank-$8$ LoRA merges on a $d=128, d_{\text{out}}=64$ multi-circuit Transformer layer ($C=8$ circuits of width $d_c=16$, $s=2$ active circuits per task, protected base circuit subspace $r_0=12$, realistic full-rank base weights + $10\%$ aligned base bleed + $4\%$ off-circuit leakage; at $K=128$, $K \cdot r = 1024 = 8.0\times d$).

---

## Novel Algorithms & Falsified Baselines

1. **Novel Algorithm 1 (`CircuitRouted-SparseLoRA-Bank`)**: Applies `CircuitGuard` base-subspace projection (`P_base_perp = I - Q_base Q_base^T`) + circuit-energy localization to slice each adapter to its active support ($d_{\text{act}} = 32 = d/4$), then packs tasks orthogonally inside circuit-scoped sparse banks with task-ID-free circuit-subspace routing.
2. **Novel Algorithm 2 (`NullSpace-SpectralReclaim-Merge`)**: Applies energy-certified SVD tail reclamation ($\varepsilon_{\text{spec}} = 0.02$, retaining $\ge 98\%$ Frobenius energy) before committing right-singular basis vectors to $Q$, doubling single-matrix capacity (`14 -> 29` tasks) and cutting composed sparse-bank memory nearly in half while automatically falling back to $r_{\text{eff}} = r$ on isotropic flat-spectrum adapters.
3. **Strong Baseline (`Dense-OrthoMoE-LoRA`, Wave 18)**: Unlocalized dense orthogonal MoE banks.
4. **Falsified Dead Ends**:
   - **Dead End 1 (`Dense-OrthoGS-Saturated`)**: Single-matrix dense Gram-Schmidt past $K \cdot r + r_0 > d$.
   - **Dead End 2 (`Naive-Linear-TaskArith`)**: Uniform $1/K$ linear averaging ($\frac{1}{K}\sum_t \Delta W_t$).
   - **Dead End 3 (`Blind-FixedRank1`)**: Aggressive fixed rank-1 single-matrix truncation without energy gating.
   - **Dead End 4 (`Unprotected-Circuit-Sum`)**: Circuit-routed merging without `CircuitGuard` base projection.

---

## Headline Quantitative Results (Deterministic `seed=42`, FP64)

### $K = 100$ Saturated Regime ($K \cdot r = 800 = 6.25\times d$)

| Method | AvgAcc | BaseAcc | BWT | MaxForget | BaseDrift | PriorDrift | Banks | Param Floats | Active FLOPs | Router | $r_{\text{eff}}$ | Sat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Alg 1+2: `CircuitRouted+SpecReclaim`** | **100.00%** | **100.00%** | **+0.00%** | **0.00%** | `3.61e-16` | `4.44e-16` | 29 | **59,392** (`1.93×` less) | **4,096** (`4.00×` less) | **100.0%** | 4.00 | 0 |
| **Alg 1: `CircuitRouted-Sparse`** | **99.94%** | **100.00%** | **+0.00%** | **0.00%** | `1.16e-16` | `7.77e-16` | 50 | 102,400 | **4,096** (`4.00×` less) | **100.0%** | 8.00 | 0 |
| Alg 2 (`NullSpace-SpecReclaim`, $M=1$) | 41.81% | 100.00% | +0.00% | 0.00% | `6.80e-16` | `5.55e-16` | 1 | 8,192 | 16,384 | 100.0% | 1.16 | 71 |
| Strong Baseline: `Dense-OrthoMoE-LoRA` | 100.00% | 100.00% | +0.00% | 0.00% | `3.33e-16` | `0.00e+00` | 14 | 114,688 | 16,384 | 100.0% | 8.00 | 0 |
| Dead End 1: `Dense-OrthoGS-Saturated` | **34.34%** | 100.00% | -0.03% | 3.12% | `3.33e-16` | `0.00e+00` | 1 | 8,192 | 16,384 | 100.0% | 8.00 | **85** |
| Dead End 2: `Naive-Linear-TaskArith` | **40.59%** | 100.00% | **-20.61%** | **93.75%** | `9.90e-02` | `9.90e-02` | 1 | 8,192 | 16,384 | 100.0% | 8.00 | 0 |
| Dead End 3: `Blind-FixedRank1` ($M=1$) | **48.72%** | 100.00% | +2.84% | 28.12% | `7.01e-16` | `0.00e+00` | 1 | 8,192 | 16,384 | 100.0% | 1.00 | 0 |
| Dead End 4: `Unprotected-Circuit-Sum` | 98.47% | **0.00%** | -1.29% | 25.00% | **`2.47e+00`** | `2.47e+00` | 4 | 8,192 | 4,096 | 100.0% | 8.00 | 0 |

### $K = 128$ Extreme Saturation ($K \cdot r = 1024 = 8.00\times d$) & $K = 28$ Single-Matrix Crossover
- At **$K = 128$**: `CircuitRouted+SpecReclaim` achieves **99.56%** AvgAcc (`99.80%` for `CircuitRouted-Sparse`), **100.00%** BaseAcc, **+0.00%** BWT, **`3.12e-16`** base drift, **`75,776`** param floats (**`1.84×`** less memory than `Dense-OrthoMoE-LoRA`'s `139,264` and **`13.84×`** compression vs `1,048,576` unmerged dense floats), and **`4,096`** active FLOPs/token (**`4.00×`** reduction). Meanwhile, `Dense-OrthoGS-Saturated` collapses to **34.50%** (`113` saturated), `Naive-Linear-TaskArith` collapses to **40.38%** (`93.75%` max forgetting), `Blind-FixedRank1` collapses to **42.65%** (`12` saturated past $K > 116$), and `Unprotected-Circuit-Sum` destroys BaseAcc to **0.00%** (`3.17` base drift).
- At **$K = 28$** ($K \cdot r = 224 = 1.75\times d$): standalone `NullSpace-SpectralReclaim (M=1)` achieves **89.84%** AvgAcc with **0** saturated tasks vs `Dense-OrthoGS-Saturated`'s **57.14%** (`13` saturated tasks, **`+32.70 pp`** single-matrix gain).
- **Isotropic Flat-Spectrum Stress Test ($K = 100$)**: `CircuitRouted+SpecReclaim` automatically sets $r_{\text{eff}} = 8.00$ (zero unsafe truncation) and sustains **99.72%** AvgAcc, **100.00%** BaseAcc, and **100.0%** router accuracy.

---

## Reproduction

```bash
/usr/bin/lean saturated-subspace-continual-lora/proofs.lean
python3 saturated-subspace-continual-lora/verify.py
pytest -q saturated-subspace-continual-lora/
```
