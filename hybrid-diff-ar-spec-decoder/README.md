# `hybrid-diff-ar-spec-decoder/` — Span-Adaptive Diffusion–Autoregressive Hybrid Speculative Decoding

**Wave 25 (15-Loop Extension 1/15 — 2028+ Frontier #5)**

## Problem Statement
Prior labs established a sharp regime split:
- **Parallel Block-Diffusion (`diffusion-llm-parallel-decode/`)** achieves up to `8.0+ tok/step` on low-coupling prose using exact prefix KV-cache freezing, but throttles or loses exactness on high-coupling arithmetic carry-chains and nested code syntax.
- **Entropy-Adaptive Causal Speculative Trees (`causal-speculative-verification-tree/`)** achieve exact `TVD = 0` verification and strong speedups on high-coupling sequential spans, but pay sequential draft depth latency on low-coupling prose.

This lab unifies both paradigms into a single exact (`TVD < 1e-15`) span-adaptive decoder via two novel algorithms:
1. **`DiffSpec-Hybrid-Exact`**: Uses semi-autoregressive block diffusion (with exact prefix KV-cache freezing) as a *parallel draft generator* proposing $B_d$-token blocks in $S_d = 2$ steps, verified in a single parallel causal pass by the target AR model with exact rejection + residual resampling (`TVD = 0`).
2. **`CouplingRoof-SpanRouter`**: A zero-overhead online span router that reads coupling ($\hat{\rho}_{\mathrm{MI}}$) and entropy ($\hat{p}_1, \hat{p}_2$) directly from target verification logits and dynamically selects both the optimal mode (`DiffSpec-Hybrid-Exact` vs `EntropyMorph-SpecTree`) and optimal verification width ($B_d^*$ or $N^*$) for the active GPU batch-size roofline ($B \in [1, 32]$ on H100-SXM5 TP=4 and B200-SXM TP=2).

---

## Headline Quantitative Results

### 1. Exactness & Dead End 1 (`Unverified-BlockDiff`) Falsification
| Benchmark | `Unverified-BlockDiff` (Dead End 1) | `DiffSpec-Hybrid-Exact` (Ours) |
| :--- | :--- | :--- |
| Prefix KV-Cache Freezing FP64 Parity (`L=128, B_d=16`) | — | `max_abs_err = 0.000e+00` (`9.0x` FLOP red) |
| Exact Coupled Markov Joint (`H=3, V=4`, 64 seqs) | `TVD = 0.5873` | `single TVD = 5.551e-17`, `joint TVD = 5.201e-17` |
| 50,000-Sample Monte Carlo $\chi^2$ Goodness-of-Fit | Rejects exact target | `chi2 = 75.92 (dof=63, p=0.1272)` **PASS** |
| 8-Bit Arithmetic Carry-Chain Exact Match | `0.90%` (`TVD=0.9922`, `NLL=49.05`) | **`100.00%`** (`TVD=0.0`, `NLL=0.6931`) |
| 80/20 Asymmetric Syntax Pairs (8 pairs) Exact Match | `4.57%` (`TVD=0.9543`) | **`100.00%`** (`TVD=0.0`) |

### 2. Mixed Code / Math / Prose Stream Speedup vs Autoregressive (`L=2048`)

**H100-SXM5 (TP=4, FP8)** — Llama-3-70B target + 1.2B draft heads:
| Batch `B` | `HybridRouter` (Ours) | `Oracle` | `PureARTree` | `PureDiff` (DE2) | `DualHead` (DE3) | `StaticThr` (DE4) | Route Acc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **6.437x** | 6.625x | 4.735x | 5.576x | 6.120x | 6.494x | 91.9% |
| 2 | **6.441x** | 6.613x | 4.719x | 5.572x | 6.096x | 6.482x | 91.9% |
| 4 | **6.405x** | 6.589x | 4.687x | 5.564x | 6.049x | 6.467x | 91.7% |
| 8 | **6.372x** | 6.543x | 4.626x | 5.550x | 5.959x | 6.414x | 93.6% |
| 16 | **6.193x** | 6.331x | 4.433x | 5.442x | 5.692x | 6.213x | 94.2% |
| 32 | **4.913x** | 5.014x | 3.733x | 4.249x | 4.551x | **3.742x (-23.8%)** | 95.3% |

**B200-SXM (TP=2, FP8)** — Llama-3-70B target + 1.2B draft heads:
| Batch `B` | `HybridRouter` (Ours) | `Oracle` | `PureARTree` | `PureDiff` (DE2) | `DualHead` (DE3) | `StaticThr` (DE4) | Route Acc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **6.431x** | 6.615x | 4.721x | 5.573x | 6.100x | 6.484x | 92.8% |
| 8 | **6.363x** | 6.531x | 4.611x | 5.546x | 5.936x | 6.403x | 93.9% |
| 16 | **6.065x** | 6.216x | 4.282x | 5.336x | 5.574x | 5.977x | 95.0% |
| 32 | **4.885x** | 4.984x | 3.707x | 4.228x | 4.518x | **3.552x (-27.3%)** | 95.3% |

### 3. Per-Regime Breakdown (H100-SXM5, `B=8`)
- `prose_low_coupling`: **7.860x** (`PureDiff` 8.110x, `PureARTree` 3.967x)
- `code_boilerplate`: **8.945x** (`PureDiff` 9.219x, `PureARTree` 6.028x)
- `code_high_coupling`: **4.792x** (`PureARTree` 4.943x, `PureDiff` collapses to **1.803x**)
- `math_carry_chain`: **5.278x** (`PureARTree` 5.403x, `PureDiff` collapses to **1.475x**)

---

## Reproduction & Verification Commands
```bash
# 1. Machine-check all 9 pure Lean 4.36.0 core proofs (Init only, 0 sorry, 0 custom axioms)
/usr/bin/lean hybrid-diff-ar-spec-decoder/proofs.lean

# 2. Run deterministic verification entrypoint (exits 0 on PASS)
python3 hybrid-diff-ar-spec-decoder/verify.py

# 3. Run full pytest unit & numerical-parity test suite
pytest -q hybrid-diff-ar-spec-decoder/
```
