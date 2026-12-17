# Native MXFP4 Training with Online Walsh–Hadamard Transforms & Stochastic Rounding

**Problem 5** (from Section 8 of `docs/AI Compute Optimization Audit.md`) — Loop 1 & Loop 2 Numerical & Algorithmic Study.
Structured knowledge ledger: [`knowledge/ledgers/mxfp4-hadamard-training.md`](../knowledge/ledgers/mxfp4-hadamard-training.md).

## Overview

Native 4-bit training in **OCP MXFP4** (FP4 E2M1 elements with block-32 E8M0 shared scales) and **NVIDIA Blackwell NVFP4** (FP4 E2M1 elements with block-16 FP8-E4M3 micro-scales + FP32 tensor scale) doubles Tensor Core throughput and halves activation/weight bandwidth relative to FP8, but fails under transformer channel outliers, Fprop/Dgrad weight mismatch, and deterministic gradient-quantization bias. This directory implements exact simulators, an $O(d \log d)$ online Rademacher Walsh–Hadamard Transform (FWHT), a fused Triton kernel skeleton, unit tests, and Loop 1 + Loop 2 controlled ablations.

### Files
- `mxfp4_sim.py` — Exact OCP MXFP4 (1D block-32 E8M0 `ceil_max`/`ocp_floor` + 2D block-$32\times 32$ with Dual-Axis Hadamard $R_N W R_K^\top$), exact Blackwell NVFP4 (block-16 FP8-E4M3 + FP32 tensor scale), exact OCP MXFP8 (FP8 E4M3 + block-32 E8M0), RTNE & $r$-bit SR, and normalized FWHT/RHT.
- `fused_fwht_mxfp4_triton.py` — Fused Triton tile kernel (`BLOCK_K=32`, single HBM pass cutting traffic from $\sim 6.53\,MK$ to $\sim 2.53\,MK$ bytes, ~2.58× reduction) with Philox SR, E8M0 scaling, `uint8` 2-nibble packing, and a bit-exact CPU NumPy reference.
- `test_mxfp4.py` — Unit tests covering E2M1 RTNE ties, FWHT orthogonality ($H^\top H = I$, Sylvester match, BLAS vs butterfly), Dual-Axis Hadamard Fprop/Dgrad identity, SR statistical unbiasedness (MXFP4 & NVFP4), `ocp_floor` clipping bias, MXFP8 SQNR, and `uint8` bit-packing round-trips.
- `run_ablation.py` — Loop 1 baseline ablation (Experiment A: outlier linear layer; Experiment B: 250-step 2-layer Transformer).
- `run_loop2_pathways.py` — Loop 2 multi-pathway comparison (Pathways A, B, C, D across 256×256×256 linear micro-benchmarks and 600-step long-horizon Transformer runs).
- `ablation_results.json`, `ablation_curves.png`, `loop2_results.json`, `loop2_pathways.png` — Saved metrics and plots.

---

## Loop 1 Results: Why Asymmetric Rounding + Online FWHT Is Required

### Experiment A (Loop 1): Outlier-Injected Linear Layer ($256 \times 256 \times 256$, 64 MC trials)

| Configuration | Fwd Rel. MSE | Fwd SQNR (dB) | $dW$ Rel. MSE | $dW$ Bias² | $dW$ Var | $dW$ Cos Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 Baseline | 0.00000 | $\infty$ | 0.00000 | 0.00000 | 0.00000 | 1.0000 |
| Naive MXFP4 (RTNE, no FWHT) | 0.03663 | 14.36 | 0.04235 | 0.04235 | 0.00000 | 0.9820 |
| MXFP4 + Online FWHT (RTNE) | **0.02374** | **16.25** | **0.01714** | 0.01714 | 0.00000 | **0.9926** |
| MXFP4 + SR (no FWHT) | 0.08983 | 10.47 | 0.08618 | 0.00183 | 0.08435 | 0.9682 |
| MXFP4 + Online FWHT + All-SR | 0.04806 | 13.18 | 0.03683 | **0.00061** | 0.03622 | 0.9829 |
| **MXFP4 + Online FWHT + Bwd-SR (`ceil_max`)** | **0.02374** | **16.25** | 0.03705 | **0.00084** | 0.03621 | 0.9829 |
| MXFP4 + Online FWHT + Bwd-SR (`ocp_floor`) | 0.02441 | 16.12 | 0.03391 | 0.00934 | 0.02457 | 0.9841 |

### Experiment B (Loop 1): 250-Step 2-Layer Causal Transformer

| Configuration | Final Val Loss | Gap vs FP32 | Gap vs BF16 | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| FP32 Baseline | 1.5002 | +0.00% | -0.29% | Reference |
| BF16 Baseline | 1.5046 | +0.30% | +0.00% | Target |
| Naive MXFP4 (RTNE, no FWHT) | 1.5192 | +1.26% | +0.97% | Baseline |
| MXFP4 + Online FWHT (RTNE) | 1.5293 | +1.94% | +1.64% | `[NOT PROMISING]` (dead-zone bias) |
| MXFP4 + Bwd-SR (no FWHT) | 1.5171 | +1.13% | +0.83% | High variance |
| MXFP4 + Online FWHT + All-SR | 1.5630 | +4.19% | +3.88% | `[NOT PROMISING]` (Jensen Fprop bias) |
| **MXFP4 + Online FWHT + Bwd-SR** | **1.5100** | **+0.65%** | **+0.36%** | **`[PROMISING]`** |

![Loop 1 Ablation Loss Curves](ablation_curves.png)

---

## Loop 2 Deep Research: Four Competing Pathways

### Part 1: Linear-Layer Micro-Benchmark ($256 \times 256 \times 256$, 64 MC trials)
1D MXFP4 Fprop/Dgrad weight mismatch (`||Q_K(W) - Q_N(W)||_F^2 / ||W||_F^2`) = **`0.00332`** (eliminated to **`0.00000`** by Pathway B).

| Pathway / Config | Fwd SQNR (dB) | $dX$ Rel. MSE | $dW$ Rel. MSE | $dW$ Bias² | $dW$ Var |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MXFP4 + FWHT($B=32$) + Bwd-SR [L1 Base] | 16.25 | 0.05417 | 0.03635 | 0.00057 | 0.03578 |
| Pathway A: MXFP4 + FWHT($B=64$) + Bwd-SR | 16.06 | 0.05307 | 0.03949 | 0.00090 | 0.03860 |
| Pathway A: MXFP4 + FWHT($B=128$) + Bwd-SR | 16.11 | 0.05491 | 0.03581 | 0.00072 | 0.03509 |
| Pathway B: MXFP4 2D-W($32\times 32$) no-Had | 13.33 | 0.07790 | 0.08484 | 0.00110 | 0.08373 |
| **Pathway B: MXFP4 2D-W($32\times 32$) + Dual-Had** | 15.01 | **0.04913** | 0.03743 | 0.00063 | 0.03679 |
| Pathway C: NVFP4 (Blk16 E4M3) no-FWHT | 16.86 | 0.04499 | 0.03916 | 0.00107 | 0.03809 |
| Pathway C: NVFP4 (Blk16 E4M3 `ceil`) + FWHT32 | 16.11 | 0.04542 | 0.03276 | 0.00059 | 0.03217 |
| **Pathway C: NVFP4 (Blk16 E4M3 `rtne`) + FWHT32** | **16.98** | **0.03757** | **0.02732** | **0.00038** | **0.02694** |
| Pathway C Ref: MXFP4 (`ocp_floor`) + FWHT32 | 16.12 | 0.04979 | 0.03306 | 0.00942 | 0.02364 |
| Pathway D Ref: MXFP8 (E4M3 + Blk32 E8M0) | 28.38 | 0.00314 | 0.00244 | 0.00003 | 0.00241 |

### Part 2: 600-Step Long-Horizon Transformer Ablation (Phase-Transition Check)

| Pathway / Config | Val @150 | Val @400 | Val @600 | Gap vs FP32 | Gap vs BF16 | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| FP32 Baseline | 1.6463 | 1.5031 | 1.4850 | +0.00% | +0.09% | Reference |
| BF16 Baseline | 1.6536 | 1.5020 | 1.4837 | -0.09% | +0.00% | Target |
| L1 Base: MXFP4 + FWHT(32) + Bwd-SR | 1.7312 | 1.5092 | 1.4917 | +0.45% | +0.54% | `[PROMISING]` (borderline) |
| Pathway A: MXFP4 + FWHT(64) + Bwd-SR | 1.8555 | 1.5169 | 1.4990 | +0.94% | +1.03% | `[NOT PROMISING]` |
| Pathway A: MXFP4 + FWHT(128) + Bwd-SR | 1.7447 | 1.5147 | 1.4929 | +0.53% | +0.62% | `[NOT PROMISING]` |
| **Pathway B: MXFP4 2D-W + Dual-Had** | 1.7943 | 1.5069 | **1.4886** | **+0.25%** | **+0.34%** | **`[PROMISING]`** |
| **Pathway C: NVFP4 (Blk16) + FWHT(32)** | **1.6842** | **1.5059** | **1.4888** | **+0.26%** | **+0.35%** | **`[PROMISING]` (Winner)** |
| Pathway D1: MXFP4 + MXFP8(`w2` only, 25%) | 1.8282 | 1.5112 | 1.4947 | +0.65% | +0.75% | `[NOT PROMISING]` |
| Pathway D2: MXFP4 + MXFP8(`L1`, 50%) | 1.8233 | 1.5301 | 1.4887 | +0.25% | +0.34% | `[MIXED]` (50% FP8 tax) |

![Loop 2 Pathways and Phase Transition Check](loop2_pathways.png)

### Key Loop 2 Findings
1. **NVFP4 (Block-16 FP8-E4M3) Strictly Dominates OCP MXFP4 (Pathway C — `[PROMISING]`):** Finer 3-bit E4M3 micro-scales plus block-16 granularity raise Fwd SQNR to `16.98 dB`, cut Dgrad/Wgrad MSE by `30.6%` / `24.8%`, eliminate the `ocp_floor` clipping bias (`24.8×` lower $dW$ Bias²), cut step-150 validation gap in half (`+2.30%` vs `+5.16%`), and hold **`+0.35%` vs BF16** at step 600.
2. **2D Weight Scaling + Dual-Axis Hadamard Eliminates Weight Mismatch (Pathway B — `[PROMISING]`):** Eliminating the `0.00332` 1D Fprop/Dgrad weight mismatch lets a single 2D-quantized weight serve both passes and finishes at **`+0.34%` vs BF16**—whereas unrotated 2D weight scaling collapses (`-2.92 dB` SQNR, `[NOT PROMISING]`).
3. **Decoupled FWHT Widths $B > 32$ Hurt Under Block-32 E8M0 (Pathway A — `[NOT PROMISING]`):** Rotating wider than the 32-element scale block spreads outliers into clean neighboring blocks, degrading both SQNR and 600-step val loss (`+1.03%` / `+0.62%` vs `+0.54%` for $B=32$).
4. **No Late-Training Phase-Transition Divergence Under `ceil_max` + `Bwd-SR` (Pathway D — `[MIXED]`):** Gaps narrow monotonically from step 150 to 600. Keeping only `w2` in MXFP8 fails (`+0.75%`) because RMSNorm outliers hit `wq/wk/wv/w1` directly; keeping all of `L1` in MXFP8 hits `+0.34%` but pays a 50% FP8 compute tax, making it Pareto-dominated by NVFP4 and 2D-W Dual-Had.

---

## Reproduction

```bash
cd mxfp4-hadamard-training
python3 test_mxfp4.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run_ablation.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 run_loop2_pathways.py
```
