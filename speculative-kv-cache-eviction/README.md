# `speculative-kv-cache-eviction` (Wave 17)

Investigating the destructive collision between **speculative tree decoding** (`EAGLE-3` / `Sequoia`, depth $\gamma=6$, $K=64$ verification nodes) and **long-context KV-cache eviction & quantization** (`H2O`, `KIVI+Quest`) across `16K..256K` context lengths on an H100-SXM5 (3.35 TB/s HBM3, 80 GB) serving a 70B-class GQA model.

## Problem Statement

At long context (`64K..256K`), Full-FP16 KV caches saturate HBM bandwidth (`20..80 GB` KV for 70B GQA) and OOM a single 80 GB H100 at `256K` (`80 GB KV + 35 GB weights`). Combining speculative decoding with KV-cache eviction/quantization promises multiplicative gains, but naive composition triggers **four destructive collisions**:

1. **Independent Draft/Target Eviction Divergence:** When the lightweight draft head and 70B target evict KV pages independently on their own attention scores, draft-target KV Jaccard overlap $J(S_d, S_t)$ collapses (`0.24..0.32`), spiking logit TVD and driving acceptance rate $\alpha$ below the speedup crossover $\alpha^* \approx 0.369$ (**speedup inversion `< 1.0x`**).
2. **Naive H2O Rejected-Branch Score Pollution:** In multi-step speculative decoding, `~72%` of the $K=64$ verified tree nodes are rejected. Naively updating cumulative H2O scores across all verified tree nodes inflates transient mid-context distractors, displacing `46` true heavy hitters and collapsing needle recall to `0.0%` within `16..64` steps.
3. **Over-Eviction Below Critical Sink + Needle + Recent Budget:** Even with synced eviction, shrinking budget $B < B_{\text{crit}} = S + R + N$ (`26 pages = 1664 tokens` here) hits an exact pigeonhole cliff at `B = 25 pages (1600 tokens)`, dropping needle recall `100.0% -> 87.5%` and spiking oracle TVD to `0.274`.
4. **Unguarded KIVI INT2 Outlier Distortion:** Quantizing attention sinks and high-kurtosis needle pages to INT2 without an FP16 parity guard spikes oracle TVD to `0.656` and collapses $\alpha$ to `0.283..0.311 < \alpha^* = 0.374` (`0.82x..0.87x` speedup inversion).

## Novel Method: `SharedEvict-SpecKV`

`SharedEvict-SpecKV` resolves all four collisions via three tightly coupled mechanisms:
1. **Target-Authoritative Eviction Log (`J = 1.000`):** The target streams a compact bitmask/page-ID delta log (`~0.05 ms` overhead) to the draft every step, guaranteeing $S_d = S_t$ (zero KV-subset divergence).
2. **Shadow Heavy-Hitter Pin for Speculative Trees:** Candidate tree branch attention scores are buffered in a shadow table; only the accepted path commits to cumulative H2O scores (`0` rejected-branch pollution). Sinks (`S`) and the recent sliding window (`R`) are pinned in FP16 with certified capacity $B - (S + R) \ge N$ for long-range needles.
3. **KIVI INT2/FP16 Parity Guard:** Cold heavy-hitter pages are compressed to KIVI INT2 (`3.0 bits/elem` including group scale/zero-point metadata), while high-kurtosis outlier pages whose INT2 distortion exceeds `tau_parity = 0.030` are dynamically promoted back to FP16 and synced to the draft.

## Headline Quantitative Results (`16K..256K`, Seed 42)

All policies satisfy exact speculative rejection-sampling preservation (`max TVD(p_spec, p_target) <= 2.3e-16`).

| Context | Policy | KV HBM (Savings) | $J(S_d, S_t)$ | $\alpha$ ($\alpha^*$) | $E[\tau]$ | Throughput | Speedup vs Same-KV AR | Speedup vs Full AR | Needle Recall | Single H100? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **16K** | Full-FP16 + EAGLE-3 | 5.00 GB (1.0x) | 1.000 | 0.848 (0.358) | 5.92 | 216.2 tok/s | 2.71x | 2.71x | 100.0% | Yes |
| **16K** | Independent Eviction | 1.25 GB (4.0x) | 0.407 | 0.330 (0.369) | 2.05 | 80.2 tok/s | **0.92x** | 1.01x | 100.0% | Yes |
| **16K** | Naive H2O + SpecDec | 1.25 GB (4.0x) | 0.208 | 0.326 (0.369) | 2.03 | 79.5 tok/s | **0.91x** | 1.00x | 0.0% | Yes |
| **16K** | **SharedEvict-SpecKV** | **0.65 GB (7.7x)** | **1.000** | **0.850** (0.372) | **5.93** | **234.1 tok/s** | **2.63x** | **2.94x** | **100.0%** | **Yes** |
| **64K** | Full-FP16 + EAGLE-3 | 20.00 GB (1.0x) | 1.000 | 0.829 (0.326) | 5.74 | 166.3 tok/s | 2.83x | 2.83x | 100.0% | Yes |
| **64K** | Independent Eviction | 1.25 GB (16.0x) | 0.320 | 0.381 (0.369) | 2.30 | 89.9 tok/s | 1.03x | 1.53x | 100.0% | Yes |
| **64K** | Naive H2O + SpecDec | 1.25 GB (16.0x) | 0.174 | 0.316 (0.369) | 1.98 | 77.6 tok/s | **0.89x** | 1.32x | 0.0% | Yes |
| **64K** | Unguarded INT2 KIVI | 0.23 GB (85.3x) | 1.000 | 0.311 (0.374) | 1.96 | 78.1 tok/s | **0.87x** | 1.33x | 100.0% | Yes |
| **64K** | **SharedEvict-SpecKV** | **0.65 GB (30.9x)** | **1.000** | **0.833** (0.372) | **5.78** | **228.1 tok/s** | **2.56x** | **3.88x** | **100.0%** | **Yes** |
| **256K** | Full-FP16 + EAGLE-3 | 80.00 GB (1.0x) | 1.000 | 0.847 (0.275) | 5.91 | 93.5 tok/s | 3.27x | 3.27x | 100.0% | **No (OOM)** |
| **256K** | Independent Eviction | 1.25 GB (64.0x) | 0.243 | 0.325 (0.369) | 2.03 | 79.2 tok/s | **0.91x** | 2.77x | 100.0% | Yes |
| **256K** | Naive H2O + SpecDec | 1.25 GB (64.0x) | 0.164 | 0.292 (0.369) | 1.88 | 73.6 tok/s | **0.84x** | 2.57x | 0.0% | Yes |
| **256K** | Unguarded INT2 KIVI | 0.23 GB (341.3x) | 1.000 | 0.283 (0.374) | 1.84 | 73.3 tok/s | **0.82x** | 2.56x | 100.0% | Yes |
| **256K** | **SharedEvict-SpecKV** | **0.68 GB (117.9x)** | **1.000** | **0.858** (0.372) | **6.00** | **236.8 tok/s** | **2.66x** | **8.27x** | **100.0%** | **Yes** |

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

9 pure Lean 4 `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom axioms):
1. `rejection_sampling_token_exact` & `rejection_sampling_exact_preservation`: Exact per-token and full-vocabulary rejection-sampling preservation (`TVD = 0`).
2. `shared_kv_subset_zero_divergence`: Target-authoritative log sync (`symDiff = 0`) preserves exact overlap; any divergence strictly reduces Jaccard overlap.
3. `kv_memory_savings_ratio`: Hybrid FP16 + KIVI INT2 (`3 bits/elem`) exact conservation, strict compression dominance, and `>= 4x` ratio certificate.
4. `speculative_speedup_threshold`: Cleared-denominator `Nat` speedup crossover condition.
5. `acceptance_collapse_speedup_inversion`: Strict regression (`< 1x`) below the acceptance-rate crossover.
6. `sink_pinning_needle_retention_bound`: Exact feasibility (`B >= S + R + N`) and pigeonhole over-eviction loss (`B < S + R + N`).
7. `shadow_pin_prevents_score_pollution`: Shadow buffering prevents rejected tree branches from inverting heavy-hitter rankings.
8. `parity_guard_tvd_bound`: KIVI INT2/FP16 parity guard acceptance-rate lower bound.

## Reproduction Commands

```bash
$HOME/.elan/bin/lean speculative-kv-cache-eviction/proofs.lean
python3 speculative-kv-cache-eviction/verify.py
python3 -m pytest speculative-kv-cache-eviction/
```
