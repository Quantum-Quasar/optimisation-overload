# `subquadratic-kernel-attn`: Subquadratic Kernelized Attention vs Exact Softmax & FlashAttention-3 Crossover

**Audit Sections:** Sec 3, 4.1, 5.4 — *Subquadratic Kernelized Attention: Fast Multipole Method (FMM) / HyperAttention / Hedgehog vs Exact Softmax Approximation Error & Hardware Crossover*

## Problem Statement

Subquadratic attention approximations promise $O(L r)$ or $O(L \log L)$ scaling to break the $O(L^2 d)$ wall of exact Softmax attention, yet frequently fail in practice along three axes:
1. **Sharp Needle-in-a-Haystack (NIAH) Collapse:** High-logit ($\beta = \|q\|\|k\|/\sqrt{d} \in \{4, 8, 12\}$) 1-token spikes cause exponential variance explosion in FAVOR+ ($\mathrm{RelVar} = (e^{4\beta}-1)/m$), rank-$2r$ spike dilution in Hedgehog, and distant-needle averaging in 1D positional FMM.
2. **Causal Streaming Overflow:** Unstabilized causal prefix sums $\sum_{j \le t} \phi(k_j) v_j^\top$ overflow FP16 at $\beta \ge 12$.
3. **Tensor-Core Roofline Inversion:** FlashAttention-3 executes exact attention at $\sim 742\text{ TFLOP/s}$ (H100) / $\sim 1620\text{ TFLOP/s}$ (B200), whereas gather-heavy LSH/Tree methods suffer $5\text{--}8.5\times$ lower effective utilization, pushing true wall-clock crossover $L^*$ far beyond the raw FLOP crossover.

This lab benchmarks exact FP64 Softmax against Performer FAVOR+, Hedgehog, HyperAttention, 1D FMM Tree-Attention, and two novel hybrid algorithms — **Spectral-Anchored Hybrid FMM-Softmax (`SA-FMM-Attn`)** and **Residual-Certified LSH-Hedgehog (`RC-HyperHedgehog`)** — paired with formal proofs ([`PROOFS.md`](./PROOFS.md)) and 7 machine-checked pure Lean 4 core theorems ([`proofs.lean`](./proofs.lean)).

## Headline Quantitative Results

### 1. Sharp 1-Token NIAH Stress Test ($L=512, d=64$, 16 Distant Needles)

| Method | $\beta=1$ Rel $L_2$ | $\beta=4$ Rel $L_2$ | $\beta=8$ Rel $L_2$ | $\beta=12$ Rel $L_2$ | $\beta=12$ Needle Recall | Exact Keys Eval % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Performer FAVOR+** ($m=256$) | 7.29% | 20.13% | 82.76% | 84.59% | 31.25% | — |
| **Hedgehog** (SVD $r=64$) | 15.92% | 30.89% | 93.00% | 94.76% | 0.00% | — |
| **HyperAttention** (SortLSH $B=64$) | 235.53% | 226.55% | 89.00% | 78.08% | 93.75% | 25.0% |
| **1D Positional FMM** ($B=32$) | 2.17% | 24.27% | 90.71% | 91.61% | 0.00% | 18.8% |
| **RC-HyperHedgehog (Novel)** | 2.26% | 10.12% | 22.28% | **0.78%** | **100.0%** | 12.5% |
| **SA-FMM-Attn (Novel)** | **0.30%** | **0.11%** | **0.10%** | **0.09%** | **100.0%** | **3.12%** |

### 2. `SA-FMM-Attn` Subquadratic Scaling ($\beta=12, d=64$)

| Sequence Length $L$ | Exact Keys / Query | Exact Fraction | Avg Multipole Nodes | Rel $L_2$ Error | Needle Recall |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 256 | 20.12 | 7.86% | 18.24 | 0.140% | 100.0% |
| 512 | 15.97 | 3.12% | 24.64 | 0.088% | 100.0% |
| 1024 | 19.09 | 1.86% | 22.78 | 0.095% | 100.0% |

### 3. Calibrated H100 SXM5 & B200 SXM Wall-Clock Crossover $L^*$ (Causal, $d=128, H=32$)

| Method | H100 $L^*$ | B200 $L^*$ | H100 Speedup @ 1K | H100 Speedup @ 4K | H100 Speedup @ 16K | H100 Speedup @ 64K | H100 Speedup @ 256K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FAVOR+ / Hedgehog** | 3,100 | 2,836 | 0.33× | 1.32× | 5.29× | 21.14× | 84.57× |
| **SA-FMM-Attn (Novel)** | **3,859** | **3,747** | 0.27× | 1.06× | **4.25×** | **16.98×** | **67.93×** |
| **HyperAttention** | 7,927 | 8,952 | 0.13× | 0.52× | 2.07× | 8.27× | 33.06× |

## Reproduction Commands

```bash
# 1. Full deterministic verification (<25s, includes Lean 4 proof check)
python3 subquadratic-kernel-attn/verify.py

# 2. Unit & numerical-parity test suite
pytest subquadratic-kernel-attn/tests

# 3. Standalone machine-checked Lean 4 proof check (pure Init, 0 sorry, 0 axioms)
/usr/bin/lean subquadratic-kernel-attn/proofs.lean

# 4. Full verbose benchmark tables
python3 -m src.benchmarks   # run from inside subquadratic-kernel-attn/
```
