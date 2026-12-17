# Matrix-Preconditioned Optimizers: Muon (Newton–Schulz & Polar-Express) vs. SOAP vs. AdamW & Schedule-Free

**Problem 6** (from Section 4.5.1 of `docs/AI Compute Optimization Audit.md`) — Loop 1 Mathematical & Empirical Study.

## Overview

Diagonal optimizers (AdamW) ignore cross-neuron gradient correlations in 2D transformer weight matrices, over-allocating step budget to dominant singular directions. This directory implements a self-contained, verified pure-NumPy research suite evaluating four competing pathways across polar-factor polynomial approximation, QKV/aspect-ratio failure modes, end-to-end Transformer LM training across batch regimes, and optimizer-state compression.

### Files
- `polar_poly.py` — Exact IEEE-754 BF16 round-to-nearest-even simulator, Remez exchange minimax odd quintic solver (`solve_minimax_odd_quintic`), Polar-Express compositional schedule generator with BF16 safety damping, Jordan quintic & cubic Newton–Schulz, and exact GEMM FLOP counter.
- `transformer_lm.py` — Vectorized float32 Causal Transformer LM with exact analytic backpropagation, bit-identical `split_qkv` vs. `fused_qkv` toggle, exact forward/backward FLOP accounting, and a deterministic structured LM dataset (associative key-value recall + copy-induction + Zipfian Markov transitions).
- `optimizers.py` — `AdamW` (cosine + warmup), `ScheduleFreeAdamW` (Polyak–Ruppert averaging with `eval_mode`/`train_mode`), `Muon` (configurable polynomial schedule, BF16/FP32 NS, Moonlight/aspect/unscaled RMS matching, FP32/BF16/8-bit block-64 momentum), `LowRankMuon` (GaLore-style SVD subspace projection), and `SOAP` (two-sided & one-sided Kronecker eigenbasis).
- `test_suite.py` — 7 pytest unit tests covering BF16 RTNE tie-breaking, Remez equioscillation, finite-difference Transformer gradient verification, split/fused QKV exactness, int8 quantizer bounds, optimizer memory ordering, and Schedule-Free parameter switching.
- `bench_pathway_a.py`, `bench_pathway_b.py`, `bench_pathway_c.py`, `bench_pathway_d.py` — Reproducible experiment drivers producing `pathway_{a,b,c,d}_results.json`.
- `make_plots.py` — Generates `pathway_a_polar.png`, `pathway_b_qkv_rms.png`, `pathway_c_training.png`, and `pathway_d_memory.png`.

---

## Pathway A: Newton–Schulz Polynomial Optimization (Remez / Polar-Express vs. Jordan Quintic)

![Pathway A Polar Factor Results](pathway_a_polar.png)

### Derivation & Key Finding
Jordan et al.'s fixed quintic $(a, b, c) = (3.4445, -4.7750, 2.0315)$ intentionally sacrifices asymptotic convergence to $1.0$ (hitting a permanent error floor of **0.187** even at $\kappa = 10$) in order to maximize slope near $0$. Using the Remez exchange algorithm sequentially across shrinking singular-value intervals $[\ell_k, u_k]$ with a BF16 safety cushion ($\ell_0 \ge 0.02$, safety damping $s = 1.01$) yields **Polar-Express** odd quintic schedules that eliminate this floor while remaining numerically stable in BF16.

**Relative Frobenius Error $\|X_k - UV^\top\|_F / \sqrt{r}$ on $128\times 128$ matrices (5-seed mean):**

| Schedule | FP32 ($\kappa=10$) | FP32 ($\kappa=100$) | FP32 ($\kappa=1000$) | BF16 ($\kappa=10$) | BF16 ($\kappa=100$) | BF16 ($\kappa=1000$) | $256\times 1024$ Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cubic_5` | 0.5787 | 0.7370 | 0.8132 | 0.5787 | 0.7370 | 0.8132 | — |
| `jordan_3` | 0.1749 | 0.4770 | 0.6558 | 0.1750 | 0.4770 | 0.6558 | — |
| `jordan_5` | 0.1869 | 0.1933 | 0.3555 | 0.1873 | 0.1936 | 0.3576 | 8.58 ms |
| `remez_raw_3` (un-damped) | 0.6298 | 0.5581 | 0.6649 | 0.6301 | 0.5584 | 0.6652 | — |
| `polar_express_3` | **0.0704** | 0.4079 | 0.6173 | **0.0707** | 0.4080 | 0.6173 | **5.10 ms** (1.68× faster) |
| `polar_express_4` | **0.0104** | 0.1983 | 0.4934 | **0.0120** | 0.1987 | 0.4936 | 6.72 ms |
| `polar_express_5` | **0.0004** | **0.0281** | **0.3488** | **0.0069** | **0.0315** | **0.3508** | 8.58 ms |
| Exact Thin SVD | 0.0000 | 0.0000 | 0.0000 | — | — | — | 117.31 ms (23.0× slower) |

**Spiky-Spectrum BF16 Stability Cliff ($\sigma_1 = 1.0, \sigma_{2\dots 128} = 5\times 10^{-3}$):** Un-damped Remez with aggressive $\ell_0 = 10^{-4}$ overshoots catastrophically in BF16 ($\max \sigma_i = 1.8456$, error $0.7484$), whereas BF16-safe `polar_express_5` achieves error **0.0006 (FP32) / 0.0267 (BF16)** with $\max \sigma_i = 1.0026$ (vs. `jordan_5`'s 0.1592 error and $\max \sigma_i = 1.1868$).

---

## Pathway B: Fused QKV vs. Split Q/K/V Failure Mode & Rectangular RMS Norm-Matching

![Pathway B QKV and RMS Results](pathway_b_qkv_rms.png)

### 1. Why Fused `W_QKV` Orthogonalization Degrades Muon
In Transformer attention, `W_V` connects linearly to the residual stream while `W_Q` and `W_K` pass through $QK^\top / \sqrt{d_h}$ softmax saturation. In real Transformer LM training, we measured $\|G_V\| / \|G_Q\| = \mathbf{67.6\times}$ at step 1, $\mathbf{37.3\times}$ at step 10, and **$2.7\times\text{--}3.8\times$** in steady state.
- **Spectral Leakage:** Even at equal block norms ($1\times$), orthogonalizing $[G_Q; G_K; G_V]$ as one $3d \times d$ matrix suppresses each block's step norm by **42.5%** ($1 - 1/\sqrt{3}$) and introduces orthogonality error **0.726**. At $\|G_V\| / \|G_Q\| = 5\times$ ($10\times$), `W_Q`'s update norm is suppressed by **66.3%** (**73.8%**) and cosine similarity with the true split polar factor drops to **0.755** (**0.645**).
- **End-to-End LM Validation Loss (200 steps, $B=32$, identical init & data):**
  - `AdamW` Split vs. Fused: **2.2492 vs. 2.2492** (bit-identical control).
  - `Muon` Split Q/K/V: **2.2063** (-0.0429 nats vs. AdamW).
  - `Muon` Fused QKV: **2.2309** (+0.0246 nats degradation — **wipes out 57% of Muon's convergence advantage**).

### 2. Rectangular RMS Update-Norm Matching
For an exact polar factor $UV^\top \in \mathbb{R}^{A \times B}$, $\|UV^\top\|_F = \sqrt{\min(A, B)}$, so $\text{RMS}(UV^\top) = 1/\sqrt{\max(A, B)}$.

| Shape $(A \times B)$ | Unscaled ($1.0$) | Aspect ($\sqrt{\max(1, A/B)}$) | Moonlight ($0.2\sqrt{\max(A, B)}$) |
| :--- | ---: | ---: | ---: |
| $64 \times 64$ | 0.12460 | 0.12460 | **0.19936** |
| $256 \times 64$ (tall 4:1) | 0.06250 | 0.12500 | **0.20001** |
| $1024 \times 64$ (tall 16:1) | 0.03125 | 0.12500 | **0.20000** |
| $64 \times 256$ (wide 1:4) | 0.06250 | **0.06250** (2× drop) | **0.20000** |
| $64 \times 1024$ (wide 1:16) | 0.03125 | **0.03125** (4× drop) | **0.20001** |

- `unscaled` collapses by $4\times$ across 16:1 shapes; `aspect` ($\sqrt{\max(1, A/B)}$) fixes tall matrices (`W_up`) but **breaks symmetry on wide matrices (`W_down`)** by $4\times$; **Moonlight** ($0.2\sqrt{\max(A, B)}$) locks update RMS to **0.20000** across all aspect ratios, matching AdamW's natural update RMS.

---

## Pathway C: Head-to-Head Training Benchmark (Small Batch vs. Large Batch)

![Pathway C Training Curves](pathway_c_training.png)

Trained a 2-layer, $d=64$, 4-head, $d_{ff}=256$ Causal Transformer LM ($T=32, V=64$) with tuned per-optimizer LRs in two regimes: **Small-Batch Noisy ($B=8$, 350 steps)** vs. **Large-Batch ($B=128$, 110 steps)**.

### Small-Batch Noisy Regime ($B=8$, 256 tokens/step) — Target Val Loss: `2.3030` (AdamW Best)
| Optimizer | Final Val | ms/step (Opt %) | State Mem | Steps to Target | Wall-Clock to Target | Total FLOPs to Target |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AdamW (Cosine)** | 2.3031 | 20.43 (10.3%) | 850.5 KB | 325.0 | 6.65 s (1.00×) | 55.63 G (1.00×) |
| **Schedule-Free AdamW** | 2.2992 | 20.53 (11.3%) | 850.5 KB | 318.2 | **6.46 s (1.03×)** | **54.54 G (1.02×)** |
| **Muon (Jordan 5-step)** | 2.2939 | 28.89 (36.2%) | **466.5 KB** | 307.9 | 8.92 s (0.75×) | 100.96 G (0.55×) |
| **Muon (Polar-Express 3)** | 2.2941 | 26.48 (28.1%) | **466.5 KB** | 307.1 | 8.06 s (0.83×) | 81.38 G (0.68×) |
| **SOAP (Two-Sided)** | **2.2937** | 45.96 (55.8%) | 3538.5 KB | **305.4** | 13.99 s (0.48×) | 135.86 G (0.41×) |
| **SOAP (One-Sided)** | 2.2980 | 25.76 (25.7%) | 1234.5 KB | 315.5 | 8.26 s (0.81×) | 70.88 G (0.78×) |

### Large-Batch Regime ($B=128$, 4,096 tokens/step) — Target Val Loss: `2.2877` (AdamW Best)
| Optimizer | Final Val (Recall) | ms/step (Opt %) | State Mem | Steps to Target | Wall-Clock to Target | Total FLOPs to Target |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AdamW (Cosine)** | 2.2877 (2.777) | 419.69 (0.5%) | 850.5 KB | 110.0 | 46.17 s (1.00×) | 299.11 G (1.00×) |
| **Schedule-Free AdamW** | 2.2837 (2.781) | 437.89 (0.7%) | 850.5 KB | 95.1 | 42.76 s (1.08×) | 258.73 G (1.16×) |
| **Muon (Jordan 5-step)** | 2.2530 (2.723) | 379.83 (2.5%) | **466.5 KB** | 63.4 | 24.69 s (1.87×) | 182.19 G (1.64×) |
| **Muon (Polar-Express 3)** | **2.2502 (2.710)** | **341.33 (1.7%)** | **466.5 KB** | **59.9** | **21.95 s (2.10×)** | **168.45 G (1.78×)** |
| **SOAP (Two-Sided)** | 2.2608 (2.779) | 314.98 (5.4%) | 3538.5 KB | 76.8 | 26.02 s (1.77×) | 229.75 G (1.30×) |
| **SOAP (One-Sided)** | 2.2835 (2.775) | 325.25 (1.5%) | 1234.5 KB | 89.7 | 27.99 s (1.65×) | 248.63 G (1.20×) |

**Critical Regime Flip:** Matrix-preconditioned optimizer FLOPs scale as $O(d^3)$ independent of batch size $B$, while forward/backward scales as $O(B)$. At tiny batches ($B=8$), Newton–Schulz (28–36% step time) and SOAP (56% step time) lose in wall-clock and total FLOPs to Schedule-Free AdamW. At large batches ($B=128$), optimizer overhead amortizes to **1.7%**, and **Muon (Polar-Express 3-step)** achieves **2.10× wall-clock speedup** and **1.78× FLOP efficiency** (56.3% of AdamW's FLOPs) with **45% less state memory** than AdamW and **7.6× less** than SOAP-2S.

---

## Pathway D: Memory-Footprint & Low-Rank Hybrid Muon

![Pathway D Memory Pareto](pathway_d_memory.png)

Tested in the large-batch ($B=128$, 110 steps) regime using `polar_express_3`:

| Optimizer Variant | 2D State (B/param) | Compression vs. AdamW | Final Val (Recall) | FLOPs to AdamW Target | Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `AdamW-FP32` | 8.00 | 1.00× | 2.2877 (2.777) | 299.11 G (1.00×) | Baseline |
| `Muon-FP32` | 4.00 | 2.00× | **2.2502 (2.710)** | 168.45 G (1.78×) | `[PROMISING]` |
| `Muon-BF16-Mom+NS` | **2.00** | **4.00×** | **2.2503 (2.712)** | 169.24 G (1.77×) | `[PROMISING]` |
| `Muon-Int8-Mom` (block-64) | **1.06** | **7.53×** | **2.2503 (2.731)** | **162.87 G (1.84×)** | `[PROMISING]` |
| `LowRank-Muon-r50` | 3.00 | 2.67× | 2.2602 (2.772) | 206.01 G (1.45×) | `[NOT PROMISING]` |
| `LowRank-Muon-r25` | 1.50 | 5.33× | 2.2802 (2.773) | 253.86 G (1.18×) | `[NOT PROMISING]` |

**Why Quantized Momentum Wins & Low-Rank Projection Collapses:** Polar orthogonalization equalizes all singular values to $1$, making Muon insensitive to $<1\%$ element-wise quantization noise in $M_t$ (both BF16 and block-64 int8 match FP32 Muon within **+0.0001 nats** while cutting 2D optimizer memory by **4.0×–7.5×** vs. FP32 AdamW). Conversely, GaLore-style low-rank projection truncates the exact tail singular directions that Muon's spectral equalization is designed to amplify — using **more** memory than 8-bit Muon (1.50–3.00 vs. 1.06 B/param due to storing projection $P$) while wiping out up to **80% of Muon's convergence gain**.

---

## Reproduction

```bash
cd muon-vs-adamw-opt
python3 -m pytest -v test_suite.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench_pathway_a.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench_pathway_b.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench_pathway_c.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench_pathway_d.py
python3 make_plots.py
```
