# Discrete Diffusion LLMs (`KVBlock-ConfDiff` & `Hybrid-DiffAR`) vs Autoregressive EAGLE-3 Speculative Decoding

**Wave 18 (7-Loop Extension 1/7 — Algorithmic & Reasoning Frontiers)**  
**Audit Sections:** Section 4.4 (Speculative Decoding) + Section 4.10 (Diffusion Inference)

## Problem Statement

Discrete diffusion LLMs (MDLM, LLaDA, Block-Diffusion) decode $K$ tokens per forward pass in parallel, promising sub-millisecond/low-millisecond TPOT without maintaining a separate draft model. However, two structural barriers govern their true Quality–Latency Pareto frontier against Autoregressive (AR) + EAGLE-3 speculative decoding:

1. **The KV-Cache / $O(S \cdot L^2)$ Recompute Cliff:** Full-sequence bidirectional diffusion invalidates prefix KV caches on every denoising step, recomputing $O(S \cdot L)$ linear/FFN FLOPs and $O(S \cdot L^2)$ attention FLOPs.
2. **The Factorized-Independence Collapse on Coupled Spans:** Simultaneously unmasking a subset $U$ samples from the factorized product $\prod_{i \in U} p(x_i \mid x_{\text{ctx}})$ rather than the joint $p(x_U \mid x_{\text{ctx}})$, incurring exact KL divergence equal to the conditional Total Correlation $\text{TC}(X_U \mid x_{\text{ctx}})$ (conditional mutual information $I(X_i; X_j \mid x_{\text{ctx}})$ for pairs). Even high-confidence marginals ($0.80 \ge \tau_c = 0.75$) corrupt coupled syntax/carry pairs at $32.0\%$ per pair!

## Novel Algorithms Implemented

1. **`KVBlock-ConfDiff`** (`models.py`): Semi-autoregressive block diffusion combining **exact prefix KV-cache freezing** (verified to `1.110e-15` FP64 parity against full-matrix block-causal attention) with **mutual-information-gated greedy parallel unmasking** (always unmasking the top-confidence token for strict progress $S_b \le W$, and adding candidates with $c_j \ge \tau_c$ only while cumulative pairwise MI stays $\le \varepsilon_{\text{MI}}$) plus hardware-aware adaptive block width $W^*(B, L) \in \{8, 16, 32, 64\}$.
2. **`Hybrid-DiffAR`** (`models.py`, `roofline.py`): Monitors the active block's span coupling density $\bar{\rho}_{\text{MI}}$ and seamlessly hands off the **exact same frozen prefix KV cache** to causal AR / EAGLE-3 on high-coupling spans ($\bar{\rho}_{\text{MI}} > \rho_{\text{crit}}$, guaranteeing $D_{\text{KL}} = 0$ and $100\%$ exact match on arithmetic carry chains and nested code syntax) while running `KVBlock-ConfDiff` on low-coupling prose/boilerplate spans with zero draft-model overhead.

## Headline Quantitative Results

### 1. Exact Quality & Parallelism Benchmarks (Exact Belief-Propagation Oracle, $W=16$)

| Workload ($\bar{\rho}_{\text{MI}}$) | Decoder | Mean NLL | Exact Match | Steps | Tok/Step | AR Fallback |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Prose** (`0.0002` nats) | `AR_Exact` | 7.296 | 100.0% | 16.00 | 1.00 | 100.0% |
| **Prose** (`0.0002` nats) | **`KVBlock-ConfDiff`** | 8.085 | **100.0%** | **2.00** | **8.00** | 0.0% |
| **Prose** (`0.0002` nats) | **`Hybrid-DiffAR`** | 7.495 | **100.0%** | **2.00** | **8.00** | 0.0% |
| **Carry Chain** (`0.6931` nats) | `AR_Exact` | 0.693 | 100.0% | 16.00 | 1.00 | 100.0% |
| **Carry Chain** (`0.6931` nats) | **`KVBlock-ConfDiff`** | **0.693** | **100.0%** | 3.00 | 5.33 | 0.0% |
| **Carry Chain** (`0.6931` nats) | **`Hybrid-DiffAR`** | **0.693** | **100.0%** | 16.00 | 1.00 | 100.0% |
| **Carry Chain** (`0.6931` nats) | `DeadEnd_AggressivePar_k4` | **20.208** | **17.5%** | 4.00 | 4.00 | 0.0% |
| **Syntax Pairs 80/20** (`0.2669` nats) | `AR_Exact` | 3.951 | 100.0% | 16.00 | 1.00 | 100.0% |
| **Syntax Pairs 80/20** (`0.2669` nats) | **`KVBlock-ConfDiff`** | 4.159 | **100.0%** | **2.00** | **8.00** | 0.0% |
| **Syntax Pairs 80/20** (`0.2669` nats) | **`Hybrid-DiffAR`** | 4.246 | **100.0%** | 16.00 | 1.00 | 100.0% |
| **Syntax Pairs 80/20** (`0.2669` nats) | `DeadEnd_AggressivePar_k4` | **12.818** | **41.2%** | 4.00 | 4.00 | 0.0% |
| **Syntax Pairs 80/20** (`0.2669` nats) | `DeadEnd_NaiveConf_NoMI` | **39.501** | **2.5%** | 1.00 | 16.00 | 0.0% |

### 2. H100-SXM5 (TP=4, FP8) & B200-SXM (TP=2, FP8) Llama-3-70B TPOT (ms/tok)

| Hardware | $(L, B)$ | AR | EAGLE-3 ($N^*$) | `KVBlock` Prose ($W^*$) | **`Hybrid-DiffAR` Mixed** | `FullBidir-NoKV` | `Fixed-S64` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **H100-TP4** | `(512, 1)` | 8.31 | 3.04 (64) | **1.34** (64) | **1.93** (1.57× E3) | 2.4 | 8.31 |
| **H100-TP4** | `(2048, 32)` | 9.31 | 3.94 (8) | **1.97** (8) | **2.66** (1.48× E3) | 279.1 | 58.61 |
| **H100-TP4** | `(8192, 64)` | 16.32 | 7.33 (4) | **3.74** (8) | **5.00** (1.47× E3) | **2,483.0** | 128.13 |
| **H100-TP4** | `(32768, 64)` | 40.36 | 17.08 (8) | **8.45** (16) | **11.47** (1.49× E3) | **13,970.9** | 179.41 |
| **B200-TP2** | `(512, 1)` | 6.79 | 2.48 (64) | **1.09** (64) | **1.58** (1.57× E3) | 2.1 | 6.80 |
| **B200-TP2** | `(8192, 64)` | 13.50 | 6.07 (4) | **3.24** (8) | **4.23** (1.43× E3) | **2,183.9** | 112.45 |
| **B200-TP2** | `(32768, 64)` | 33.63 | 14.23 (8) | **7.12** (8) | **9.61** (1.48× E3) | **12,288.1** | 157.56 |

## Formal Verification (`PROOFS.md` & `proofs.lean`)

All 9 core theorems (linear & attention FLOP reductions, quadratic full-bidirectional blowup, factorized off-diagonal collapse, falsification of naive confidence thresholding, monotonic step-budget bounds, cumulative MI/KL budget bound, falsification of fixed-$S=W$ denoising, and TPOT crossover + `Hybrid-DiffAR` dominance) are machine-checked in pure **Lean 4.36.0 core** (`Init` only, `0 sorry`, `0` custom axioms).

## Reproduction Commands

```bash
/usr/bin/lean diffusion-llm-parallel-decode/proofs.lean
python3 diffusion-llm-parallel-decode/verify.py
python3 -m pytest -q diffusion-llm-parallel-decode/
```
