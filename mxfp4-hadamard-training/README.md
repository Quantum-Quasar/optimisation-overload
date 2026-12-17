# Native MXFP4 Training with Online Walsh–Hadamard Transforms & Stochastic Rounding

**Problem 5** (from Section 8 of `docs/AI Compute Optimization Audit.md`) — Loop 1 Numerical & Algorithmic Study.

## Overview

Native 4-bit training in **OCP MXFP4** (FP4 E2M1 elements with block-32 E8M0 power-of-two shared exponents) doubles Tensor Core compute density and halves activation/weight bandwidth relative to FP8, but collapses under transformer channel outliers and deterministic gradient-quantization bias. This directory implements an exact OCP MXFP4 simulator, an $O(d \log d)$ online Rademacher Walsh–Hadamard Transform (FWHT), a fused Triton kernel skeleton, unit tests, and controlled training/micro-benchmark ablations.

### Files
- `mxfp4_sim.py` — Exact OCP FP4 E2M1 (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`) quantizer with block-32 E8M0 scaling (`ceil_max` and `ocp_floor`), Round-to-Nearest-Even (RTNE), hardware-emulated $r$-bit Stochastic Rounding (SR), $O(d \log d)$ normalized FWHT/RHT, and `mxfp4_matmul`.
- `fused_fwht_mxfp4_triton.py` — Fused Triton tile kernel (`BLOCK_K=32`, single HBM pass cutting traffic from $\sim 6.53\,MK$ to $\sim 2.53\,MK$ bytes, ~2.58× bandwidth reduction) with Philox SR, E8M0 scale extraction, `uint8` 2-nibble packing, and an exact CPU NumPy reference.
- `test_mxfp4.py` — Unit tests for FP4 E2M1 RTNE tie-breaking, FWHT orthogonality ($H^\top H = I$, Sylvester equivalence, Parseval norm), GEMM invariance, SR statistical unbiasedness, `ocp_floor` clipping bias, and bit-packing round-trips.
- `run_ablation.py` — Controlled Experiment A (outlier-injected linear layer bias/variance decomposition) and Experiment B (2-layer Causal Transformer training ablation).
- `ablation_results.json` & `ablation_curves.png` — Raw metrics and loss curves from the ablation runs.

---

## Core Algebraic Mechanism

For any linear-layer GEMM $C = AB$ along contracting dimension $K$ (Fprop: $X W^\top$, Dgrad: $dY\, W$, Wgrad: $dY^\top X$), applying the same block-diagonal orthogonal Rademacher–Hadamard transform $R = H_B D$ ($R^\top R = I$, $B = 32$) to both operands along $K$ preserves the exact inner product with **no inverse transform needed on the output**:

$$\hat{C} = Q\!\left(A R^\top\right) \, Q\!\left(B^\top R^\top\right)^\top, \qquad (A R^\top)(B^\top R^\top)^\top = A (R^\top R) B = AB.$$

---

## Measured Ablation Results

### Experiment A: Outlier-Injected Linear Layer ($256 \times 256 \times 256$, 64 Monte Carlo trials)

Activations $X$ contain 2% persistent $25\times$ channel outliers; upstream gradients $dY$ follow Student-$t(\nu=3)$ plus 1.5% $20\times$ token spikes.

| Configuration | Fwd Rel. MSE | Fwd SQNR (dB) | $dW$ Rel. MSE | $dW$ Bias² | $dW$ Var | $dW$ Cos Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP32 Baseline** | 0.00000 | $\infty$ | 0.00000 | 0.00000 | 0.00000 | 1.0000 |
| **Naive MXFP4 (RTNE, no FWHT)** | 0.03663 | 14.36 | 0.04235 | 0.04235 | 0.00000 | 0.9820 |
| **MXFP4 + Online FWHT (RTNE)** | **0.02374** | **16.25** | **0.01714** | 0.01714 | 0.00000 | **0.9926** |
| **MXFP4 + SR (no FWHT)** | 0.08983 | 10.47 | 0.08618 | 0.00183 | 0.08435 | 0.9682 |
| **MXFP4 + Online FWHT + All-SR** | 0.04806 | 13.18 | 0.03683 | **0.00061** | 0.03622 | 0.9829 |
| **MXFP4 + Online FWHT + Bwd-SR (`ceil_max`)** | **0.02374** | **16.25** | 0.03705 | **0.00084** | 0.03621 | 0.9829 |
| **MXFP4 + Online FWHT + Bwd-SR (`ocp_floor`)** | 0.02441 | 16.12 | 0.03391 | 0.00934 | 0.02457 | 0.9841 |

Key takeaways from Experiment A:
- **Online FWHT** reduces forward MSE by **35.2%** (+1.89 dB SQNR) and cuts backward SR gradient variance by **2.33×** (`0.08435 → 0.03621`).
- **Backward SR (`ceil_max`)** slashes systematic gradient bias² by **50×** relative to Naive RTNE (`0.04235 → 0.00084`, finite-sample MC noise approaching zero).
- **Asymmetric Fprop-RTNE + Bwd-SR** keeps the best of both worlds: minimum forward error (`16.25 dB`) and unbiased backward gradients.

### Experiment B: 2-Layer Causal Transformer Training (250 steps, $B=16$, $L=32$, $d=64$, $d_{\text{ff}}=128$)

All 12 attention/MLP linear projections run Fprop, Dgrad, and Wgrad in the target precision; RMSNorm, softmax, embeddings, LM head, and AdamW master weights stay in FP32. Two RMSNorm channels per layer are initialized at $10\times$ gain to emulate emergent LLM activation outliers.

| Configuration | Final Val Loss | Best Val Loss | Train Floor (last 40) | Gap vs FP32 | Gap vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **FP32 Baseline** | 1.5002 | 1.5002 | 1.4419 | +0.00% | -0.29% |
| **BF16 Baseline** | 1.5046 | 1.5046 | 1.4438 | +0.30% | +0.00% |
| **Naive MXFP4 (RTNE, no FWHT)** | 1.5192 | 1.5192 | 1.4747 | +1.26% | +0.97% |
| **MXFP4 + Online FWHT (RTNE)** | 1.5293 | 1.5293 | 1.4862 | +1.94% | +1.64% |
| **MXFP4 + Bwd-SR (no FWHT)** | 1.5171 | 1.5171 | 1.4739 | +1.13% | +0.83% |
| **MXFP4 + Online FWHT + All-SR** | 1.5630 | 1.5630 | 1.5645 | +4.19% | +3.88% |
| **MXFP4 + Online FWHT + Bwd-SR** | **1.5100** | **1.5100** | **1.4588** | **+0.65%** | **+0.36%** |

**`MXFP4 + Online FWHT + Bwd-SR`** closes **~63%** of the Naive MXFP4 validation-loss gap to BF16 and lands at **+0.36% vs BF16** (inside the 0.5% parity gate).

![MXFP4 Training Ablation Loss Curves](ablation_curves.png)

---

## Observed Failure Modes

1. **All-GEMM Stochastic Rounding (Fprop SR) Severely Degrades Convergence (+4.19% vs FP32):** Applying SR to forward passes doubles forward quantization MSE (`0.02374 → 0.04806`) and passes zero-mean noise through nonlinear layers (SiLU, softmax, cross-entropy), where Jensen's inequality converts forward variance into systematic loss/gradient bias. **Rule:** Always use **RTNE on Fprop** and **SR only on Backward (`Dgrad`/`Wgrad`)**.
2. **Online FWHT + Deterministic RTNE Can Worsen Small-Model Loss Floors (+1.94% vs FP32):** Spreading an outlier's energy across all 32 elements raises the shared block scale for previously small entries; under deterministic RTNE, small gradient coordinates systematically underflow into the zero dead-zone (`|v| <= 0.25`), creating directional bias unless paired with backward SR.
3. **OCP MX v1.0 Floor-Scale Clipping Bias (`ocp_floor` vs `ceil_max`):** Strict OCP MX v1.0 Section 6.3 exponent selection (`X = floor(log2(amax)) - 2`) clips block maxima falling in $(6 \cdot 2^X, 8 \cdot 2^X)$ down to $6 \cdot 2^X$. In Experiment A, this re-introduces **11× higher $dW$ squared bias** (`0.00934` vs `0.00084` under `ceil_max`) even with SR enabled.

---

## Concrete Next Steps for Loop 2

1. **Hybrid Block-Size FWHT + Selective BF16/FP8 Fallback for Sensitive Layers:** Test larger Hadamard block sizes ($B \in \{64, 128\}$) while keeping MXFP4 E8M0 scaling at block-32, and quantify the accuracy/compute Pareto frontier of keeping only the first/last transformer blocks or SwiGLU `w2` down-projections in FP8/MXFP8.
2. **2D / Transposed Weight Quantization Consistency (Fprop vs Dgrad):** In real GPU training, $W$ is quantized along $K$ in Fprop and along $N$ in Dgrad; evaluate **2D block-32×32 scaling** (or dual-axis Hadamard $H_N W H_K^\top$) to avoid re-quantizing weights from BF16 master copies twice per step and cut HBM traffic.
3. **GPU Kernel Benchmarking & Blackwell `tcgen05` / Hopper Validation:** Benchmark `fused_fwht_mxfp4_quant_kernel` on real H100/B200 hardware against unfused FWHT + `torch`/TransformerEngine quantizers (measuring achieved HBM bandwidth, register pressure, and Philox SR overhead), and scale Experiment B to a 125M–350M Transformer on FineWeb-Edu tokens with late-training loss-floor tracking.

---

## Reproduction

```bash
cd mxfp4-hadamard-training
python3 test_mxfp4.py
python3 run_ablation.py
```
