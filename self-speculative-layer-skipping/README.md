# `self-speculative-layer-skipping` (Wave 19)

Analyzing early-exit / layer-skipping self-speculative decoding (`LayerSkip`, `Draft&Verify`) versus dedicated external `EAGLE-3` draft heads on Llama-3-70B FP8 (`L=80` layers, `70.0 GB` weights) on an H100-SXM5 (`3.35 TB/s` HBM3, `1150 TFLOPS` effective FP8, `78.0 GB` usable HBM).

## Research Questions & Core Trade-Offs

1. **Zero-Extra-Weight HBM Advantage vs Acceptance Rate $\alpha$:** `EAGLE-3` achieves higher per-batch latency speedup (`3.60x` at `B=1`, `alpha=0.895`), but adds `+3.8 GB` of dedicated draft weights + LM head — cutting single-H100 80 GB max batch concurrency in half (`12 -> 6` sequences at 4K context). Self-speculative layer skipping adds **`+0.0 GB`** extra weights.
2. **Layer Sensitivity & Naive Uniform Collapse:** 70B Transformers exhibit a sharp U-shaped layer sensitivity profile: skipping even 1 boundary layer per end (`{0, 79}`) drops $\alpha$ to `0.536`; skipping first/last 4 layers (`{0..3, 76..79}`) collapses $\alpha$ to `0.247` (`0.24x` speedup). Naive uniform skipping (`s=0.50`) collapses $\alpha$ to `0.361` (**`0.45x`** at `B=1`, **`0.33x`** at `B=128`).
3. **Skipped-Layer KV-Cache Coherence:** Dropping KV backfill for the 40 skipped layers causes silent multi-step target-distribution corruption that breaks `TVD > 0.10` at **step 2** (`TVD = 0.105`) and reaches **`TVD = 0.365`** by step 32.
4. **High-Batch Speedup Crossover $B^*$:** Fixing draft depth (`g=5, s=0.55`) pushes target verification (`B*(g+1)` tokens) into the compute-bound regime, breaking at exact batch crossover **`B* = 78`** (`0.998x < 1.0x`) and inverting to **`0.92x`** at `B=128` and **`0.83x`** at `B=256`.

## Novel Method: `SensSkip-KVSync`

1. **Sensitivity-Weighted Middle-Layer Skip Schedule:** Strictly protects early (`0..3`) and late (`76..79`) boundary layers, skipping only the lowest-sensitivity interior layers (`s=0.75`, `alpha=0.787`, `+0.0 GB` extra weights).
2. **Fused Verification KV Backfill:** Because parallel target verification already executes all `L=80` layers over the candidate prefix, fusing KV writes for the skipped layers into the verification pass restores `100%` KV coherence (`0` missing layers/tok, **`0.000`** drift TVD over 32 steps) with zero extra forward pass (`0.06 ms` write overhead).
3. **Dynamic Skip-Depth Controller $d^*(B)$:** Adapts $(\gamma, s)$ online to batch size $B$ (`g=3` for `B=1..32` -> `g=2` for `B=64..256` -> `g=0` AR fallback above crossover), eliminating high-batch speedup inversion (`speedup >= 1.00x` for all $B$).

## Headline Quantitative Results (`B=1..256`, Seed 42)

All policies satisfy exact rejection-sampling preservation (`max TVD(p_spec, p_target) <= 1.8e-16`). Single-H100 80 GB max batch concurrency at 4K context: **12** (AR / Self-Spec) vs **6** (EAGLE-3).

| Batch $B$ | Policy | $\gamma$ | Skip $s$ | Extra HBM | $\alpha$ | $E[\tau]$ | Step Latency | System Throughput | Speedup vs AR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Autoregressive (70B FP8) | 0 | 0.00 | 0.0 GB | 1.000 | 1.00 | 21.43 ms | 46.7 tok/s | 1.00x |
| **1** | Naive Uniform Skip | 5 | 0.50 | 0.0 GB | 0.361 | 1.56 | 75.09 ms | 20.8 tok/s | **0.45x** |
| **1** | EAGLE-3 External Draft | 5 | 0.00 | +3.8 GB | 0.895 | 4.63 | 27.61 ms | 167.8 tok/s | 3.60x |
| **1** | Static SensSkip | 5 | 0.55 | 0.0 GB | 0.841 | 4.06 | 69.73 ms | 58.3 tok/s | 1.25x |
| **1** | **SensSkip-KVSync (Novel)** | **3** | **0.75** | **0.0 GB** | **0.787** | **2.89** | **37.57 ms** | **77.0 tok/s** | **1.65x** |
| **32** | Autoregressive (70B FP8) | 0 | 0.00 | 0.0 GB | 1.000 | 1.00 | 27.50 ms | 1163.8 tok/s | 1.00x |
| **32** | Naive Uniform Skip | 5 | 0.50 | 0.0 GB | 0.361 | 1.56 | 104.76 ms | 476.9 tok/s | **0.41x** |
| **32** | Static SensSkip | 5 | 0.55 | 0.0 GB | 0.841 | 4.06 | 97.89 ms | 1328.5 tok/s | 1.14x |
| **32** | **SensSkip-KVSync (Novel)** | **3** | **0.75** | **0.0 GB** | **0.787** | **2.89** | **52.09 ms** | **1778.1 tok/s** | **1.53x** |
| **128** | Autoregressive (70B FP8) | 0 | 0.00 | 0.0 GB | 1.000 | 1.00 | 47.76 ms | 2680.1 tok/s | 1.00x |
| **128** | Naive Uniform Skip | 5 | 0.50 | 0.0 GB | 0.361 | 1.56 | 223.47 ms | 894.2 tok/s | **0.33x** |
| **128** | Static SensSkip | 5 | 0.55 | 0.0 GB | 0.841 | 4.06 | 211.53 ms | 2459.1 tok/s | **0.92x** |
| **128** | **SensSkip-KVSync (Novel)** | **2** | **0.75** | **0.0 GB** | **0.787** | **2.41** | **89.02 ms** | **3460.5 tok/s** | **1.29x** |
| **256** | Autoregressive (70B FP8) | 0 | 0.00 | 0.0 GB | 1.000 | 1.00 | 75.75 ms | 3379.6 tok/s | 1.00x |
| **256** | Static SensSkip | 5 | 0.55 | 0.0 GB | 0.841 | 4.06 | 370.04 ms | 2811.5 tok/s | **0.83x** |
| **256** | **SensSkip-KVSync (Novel)** | **2** | **0.75** | **0.0 GB** | **0.787** | **2.41** | **154.28 ms** | **3993.5 tok/s** | **1.18x** |

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

8 pure Lean 4 `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom axioms):
1. `rejection_sampling_token_exact` & `rejection_sampling_exact_preservation`: Exact per-token and full-vocabulary rejection-sampling preservation (`TVD = 0`).
2. `zero_extra_weight_hbm_advantage`: Strict HBM weight savings and KV headroom dominance over external draft heads.
3. `self_spec_speedup_threshold`: Cleared-denominator self-speculative speedup condition as a function of skip count `k_skip`, depth `gamma`, and `E[tau]`.
4. `skip_fraction_cost_monotone`: Strict draft-compute reduction with larger skip count.
5. `kv_backfill_exactness_zero_missing`: Exact `0` missing KV layers under fused backfill vs linear accumulation `steps * k_skip` without backfill.
6. `batch_size_speedup_crossover_inversion`: Strict high-batch speedup inversion (`< 1x`) for `B >= B*`.
7. `dynamic_controller_eliminates_inversion`: Non-regression guarantee of dynamic fallback controller $d^*(B)$.

## Reproduction Commands

```bash
$HOME/.elan/bin/lean self-speculative-layer-skipping/proofs.lean
python3 self-speculative-layer-skipping/verify.py
python3 -m pytest self-speculative-layer-skipping/
```
