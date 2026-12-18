# Adaptive Speculative Verification Trees & Multi-Draft Ensemble Routing (`causal-speculative-verification-tree/`)

## Problem Statement

Prior speculative-tree labs (`speculative-tree-medusa-eagle/`, `speculative-kv-compress-coopt/`) assumed a **single draft model** operating under a **stationary acceptance rate $\alpha$**. In real mixed **code / math / prose** generation streams, token entropy $H_t$ and domain alignment fluctuate abruptly between:
- **Deterministic boilerplate / algebraic carry spans** ($\alpha_1 \approx 0.92\text{--}0.96$, $p_2 \approx 0.025\text{--}0.045$), where $p_1^2 \gg p_2$ and **deep narrow chains** maximize accepted tokens per verification pass.
- **High-entropy branching / creative / proof-step spans** ($\alpha_1 \approx 0.42\text{--}0.48$, $p_2 \approx 0.27\text{--}0.28$), where $p_2 > p_1^2$ and **wide shallow trees** strictly beat chains—and where routing to a **domain-specialized draft head** (code vs. math vs. prose) dramatically lifts acceptance over a single general draft model.

This lab designs, proves (both analytically in `PROOFS.md` and machine-checked in pure **Lean 4.36.0 core** in `proofs.lean`), and benchmarks two novel algorithms maximizing exact accepted tokens per verification millisecond across mixed streams and batch sizes $B \in [1, 32]$, while explicitly falsifying four concrete dead ends.

---

## Novel Algorithms

1. **`EntropyMorph-SpecTree` (`entropy_morph.py`)**:
   - **Exact $O(N \log N)$ Global Optimal Tree Morpher:** Proves that under monotonically non-increasing conditional rank acceptance probabilities $1 \ge p_1 \ge p_2 \ge \dots \ge p_K \ge 0$, reach weights $\pi(u)$ are monotone along every root-to-leaf path and across siblings, so best-first max-heap expansion produces the **exact global optimum** of $E[\tau(T)]$ for any budget $N$ and depth cap $D$ in $O(N \log N)$ time (`8.882e-16` max error vs $O(N^2 K)$ Sequoia DP).
   - **Hardware-Aware Joint $(N, D, T^*)$ Morphing + Zero-Overhead EWMA Estimator:** Tracks local rank-acceptance vectors $\hat{\mathbf{p}}_t$ directly from verified tree outcomes (zero extra neural forward passes) and morphs $(N^*, D^*, T^*)$ online against the H100/B200 batched roofline $c_{\text{draft}}(B, D) + c_{\text{ver}}(B, N)$.

2. **`SpecBandit-Router` (`multi_draft_bandit.py`) + Exact Tree Verification (`tree_verification.py`)**:
   - **Zero-Overhead Discounted-UCB + Abrupt Drop Detector:** Selects **exactly one** specialized draft head $m_t \in \{\text{code}, \text{math}, \text{prose}\}$ per verification step (`1x` draft latency, never `Mx`), adapting within 2–4 steps after domain switches via forgetting factor $\gamma = 0.78$ and a reward-drop reset shock.
   - **Exact Multi-Branch Tree Rejection Sampling & Ancestor Masking:** Uses the exact causal ancestor mask $M_{ij} = \mathbb{I}[j \in \text{Anc}(i)]$ and exact SpecInfer/Sequoia residual resampling $p_{\text{res}} = (p - q)_+ / Z$, guaranteeing **zero target distribution distortion (`TVD < 1e-15`)** regardless of which draft head or tree topology is selected.

---

## Headline Quantitative Results

### Exactness & Parity Gates
| Check | Exact Method | Falsified Naive Baseline | Status |
| :--- | :--- | :--- | :--- |
| Tree-Attention Mask Parity (FP64) | `5.551e-16` max err (`1.670e-15` logit TVD) | Flat causal mask: `0.3859` err (`0.6052` TVD) | `PASS` |
| Multi-Branch Tree Rejection Sampling TVD | `1.844e-16` max single-step; `1.028e-17` joint ($H=3, V=4$) | No-residual fallback: `0.2334` TVD | `PASS` |
| 50K Monte Carlo Goodness-of-Fit | $\chi^2 = 3.0421$, $p = 0.8816$ | — | `PASS` |
| $O(N \log N)$ Morpher vs $O(N^2 K)$ Sequoia DP | `8.882e-16` max abs err | — | `PASS` |
| Exact Crossover ($N=3$, $p_2$ vs $p_1^2$) | Low-H: Chain `2.8816` > Star `1.9850`; High-H: Star `1.7300` > Chain `1.6525` | — | `PASS` |
| Pure Lean 4.36.0 Core (`proofs.lean`) | 8 theorems, `Init` only, `0 sorry`, `0` custom axioms | — | `PASS` |

### Mixed-Stream Throughput Speedup vs Autoregressive (H100-SXM5 TP=4, Llama-3-70B FP8, $L=2048$)
| Batch $B$ | `EntropyMorph + SpecBandit` | `EntropyMorph` (Gen) | `StaticSequoia` (Gen) | `StaticWide` (DE1) | `StaticChain` (DE2) | `ParallelAllM` (DE3) | `Oracle` | Head Acc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **5.371x** | 3.300x | 3.076x | 2.294x | 2.107x | 4.395x | 6.033x | 81.4% |
| **2** | **5.371x** | 3.302x | 3.074x | 2.293x | 2.109x | 4.400x | 6.033x | 81.4% |
| **4** | **5.369x** | 3.299x | 3.071x | 2.292x | 2.112x | 4.410x | 6.033x | 81.4% |
| **8** | **5.400x** | 3.277x | 3.053x | 2.289x | 2.119x | 4.417x | 6.016x | 82.5% |
| **16** | **4.946x** | 2.945x | 2.777x | 2.284x | 2.133x | 4.232x | 5.649x | 78.9% |
| **32** | **3.864x** | 2.625x | 2.485x | 1.299x | 1.354x | 3.579x | 4.262x | 78.6% |

On **B200-SXM (TP=2)**, `EntropyMorph + SpecBandit` achieves **5.107x** ($B=1$), **5.094x** ($B=8$), and **3.720x** ($B=32$) vs Static Sequoia (`3.057x` / `3.024x` / `2.404x`) and Parallel-All-M (`4.274x` / `4.293x` / `3.456x`).

### Per-Regime Breakdown ($B=8$, H100-SXM5 TP=4)
- **Low-entropy boilerplate (`code_boilerplate`, $\alpha_1 = 0.96$):** `EntropyMorph+SpecBandit` hits **8.435x** vs `StaticWide` **2.602x** (`-69.2%` collapse due to $D+1=3$ ceiling) and `ParallelAllM` **5.932x** (`3x` draft latency penalty).
- **High-entropy branching (`prose_creative`, $\alpha_1 = 0.42, p_2 = 0.27 > 0.42^2$):** `EntropyMorph+SpecBandit` hits **2.684x** vs `StaticChain` **1.127x** (`-58.0%` collapse from 15 sequential draft steps with `< 1.8` accepted tokens).

---

## Reproduction Commands

```bash
/usr/bin/lean causal-speculative-verification-tree/proofs.lean
python3 causal-speculative-verification-tree/verify.py
pytest -q causal-speculative-verification-tree/
```
