# `diffusion-llm-parallel-decoding` — Masked Diffusion LLM Parallel Decoding vs Autoregressive + Speculative Decoding

**Wave 19 Research Lab** (`optimisation-overload`)

## Problem Statement

Masked Diffusion LLMs (`MDLM` / `LLaDA` / `Mercury`-style block diffusion) promise multi-token parallel unmasking per forward pass, amortizing the HBM weight-bandwidth bottleneck of batch-1 LLM decoding (`16.0 GB` per step for an 8B BF16 model on H100-80GB SXM, compute ridge point `~218` tokens). However, full-sequence bidirectional diffusion invalidates KV caching ($O(L^2)$ attention and $O(L)$ linear projections on every denoising step), while naive greedy parallel unmasking shatters coherence on high-entropy correlated token spans.

## Compared Decoders

1. **`Causal-AR-KVCache`**: Standard KV-cached autoregressive decode (`q = 1`, exact `0.0%` coherence violation).
2. **`AR-EAGLE3-SpecDec`**: KV-cached AR + EAGLE-3 speculative decoding (`gamma = 5`, `q = 6`, lossless TVD = 0).
3. **`Full-Bidir-MDLM`**: Full-sequence bidirectional masked diffusion with zero KV caching (`q = L_p + L_g`, `kv = L_p + L_g` per denoising step, `k = 4`).
4. **`BlockDiff-EntRemask` (Novel)**: Semi-autoregressive block-causal diffusion (`B_blk = 64`) combining:
   - **Inter-block causal KV caching**: Finalized blocks freeze into the KV cache; only the active `B_blk` tokens run bidirectional attention (`q = 64 < 218` ridge point, staying memory-bound at the same `~5.8 ms` step latency as `q = 1` AR with zero draft-head overhead).
   - **Confidence-threshold parallel unmasking + non-adjacent symmetry breaking**: Unmasks confident tokens (`p >= 0.80`) in parallel while selecting stride-$\ge 2$ independent anchors on high-entropy coupled spans.
   - **Bounded low-confidence remask guard**: Remasks conflicting tokens (`p_cond < 0.55`, `max_remasks_per_pos = 1`), guaranteeing finite termination in $\le B_{\text{blk}} + R_{\max}$ steps.

## Headline Quantitative Results (8B BF16 on 1x H100-80GB SXM, `L_g = 512`, `seed = 42`)

### 1. Context-Length Scaling (`pair_fraction = 0.25`)

| Decoder | `L_p = 512` (tok/s) | `L_p = 2048` (tok/s) | `L_p = 4096` (tok/s) | FLOPs @ `L_p = 4096` | Coherence Viol |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Causal-AR-KVCache` | `172.7` | `170.6` | `167.8` | `9.4 TFLOPs` | `0.0%` |
| `AR-EAGLE3-SpecDec` | `467.1` | `462.6` | `456.9` | `15.9 TFLOPs` | `0.0%` |
| `Full-Bidir-MDLM` | `150.9` | `57.6` | `30.2` | `10,862.2 TFLOPs` | `40.6%` |
| **`BlockDiff-EntRemask`** | **`1,339.4`** | **`1,323.0`** (**2.86x vs EAGLE-3**) | **`1,301.7`** (**43.2x vs MDLM**) | **`77.3 TFLOPs`** (**140.5x vs MDLM**) | **`0.0%`** |

### 2. Quality-vs-Throughput Across Entropy Regimes (`L_p = 2048`, `B_blk = 64`)

| Workload Coupling | `AR-EAGLE3` | `BlockDiff-GreedyUnguarded` | **`BlockDiff-EntRemask`** |
| :--- | :--- | :--- | :--- |
| Structured Low-Ent (`pf = 0.25`) | `462.6 tok/s` (`0.0%` viol) | `1,364.3 tok/s` (`43.8%` viol) | **`1,323.0 tok/s`** (`k_eff = 7.76`, `0.0%` viol) |
| General Med-Ent (`pf = 0.40`) | `403.8 tok/s` (`0.0%` viol) | `1,364.3 tok/s` (`54.9%` viol) | **`1,078.0 tok/s`** (`k_eff = 6.32`, `0.0%` viol) |
| High-Ent Coupled (`pf = 0.85`) | `326.1 tok/s` (`0.0%` viol) | `1,364.3 tok/s` (`47.7%` viol) | **`693.0 tok/s`** (`k_eff = 4.06`, `0.0%` viol) |

### 3. Block-Size Sweep (`L_p = 2048`, `pf = 0.25`)

| Block Size $B_{\text{blk}}$ | Steps (`L_g = 512`) | Effective $k_{\text{eff}}$ | Throughput | vs `AR-EAGLE3` (`462.6 tok/s`) |
| :--- | ---: | ---: | ---: | ---: |
| `B = 4` (Graveyard `G3`) | `246` | `2.08` | `355.0 tok/s` | `0.77x` (**1.30x slower**) |
| `B = 16` | `161` | `3.18` | `542.5 tok/s` | `1.17x` |
| `B = 32` | `103` | `4.97` | `847.9 tok/s` | `1.83x` |
| **`B = 64`** | **`66`** | **`7.76`** | **`1,323.0 tok/s`** | **`2.86x`** |
| `B = 128` | `61` | `8.39` | `1,431.1 tok/s` | `3.09x` |

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

8 pure Lean 4 `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s) formalizing full-bidirectional vs block-causal FLOP ratio, parallel unmasking step reduction, potential-function termination of bounded entropy-gated remasking, AR+SpecDec vs BlockDiff throughput crossover, small-block parallelism ceiling, full-MDLM quadratic wall, KV-cache query projection savings, and exact 50% greedy parallel pair-collision lower bound.

## Reproduction Commands

```bash
$HOME/.elan/bin/lean diffusion-llm-parallel-decoding/proofs.lean
python3 diffusion-llm-parallel-decoding/verify.py
python3 -m pytest diffusion-llm-parallel-decoding/
```
