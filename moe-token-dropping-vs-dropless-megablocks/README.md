# Dropless Block-Sparse MegaBlocks vs Token-Dropping Capacity Factor (`DropLess-MegaOpt`)

Exact FLOP, tile-padding waste, latency, and quality comparison between dropless block-sparse grouped GEMM (MegaBlocks) and fixed capacity-factor (`CF=1.0..1.5`) token dropping across Zipfian routing skew `s = 0.0..1.8` and `E = 64..256` experts, backed by 9 machine-checked pure Lean 4 theorems.

## Technical Overview

In Mixture-of-Experts (MoE) transformers with $E$ experts and $N_{\text{assign}} = T \cdot k$ routed token-expert assignments, real workloads exhibit heavy-tailed Zipfian routing skew $p_e \propto (e + 1)^{-s}$:
- **Fixed Capacity Factor (`CF`)** allocates $C = \lceil \text{CF} \cdot N_{\text{assign}} / E \rceil$ slots per expert, incurring a permanent $(\text{CF}-1)$ FLOP tax on cold experts while dropping $\sum_e \max(0, n_e - C)$ tokens on hot experts.
- **Naive Dense-Max-Pad** avoids drops by padding every expert to $n_{\max} = \max_e n_e$, exploding compute to $E \cdot n_{\max}$ ($34\times\text{–}137\times$ ideal FLOPs at $s=1.8$).
- **`DropLess-MegaOpt` (MegaBlocks)** packs each expert's routed tokens into $B_{\text{tile}}$-aligned TensorCore tiles (`B_tile = 128`), guaranteeing **zero dropped tokens** while strictly bounding total padding waste by $(B_{\text{tile}} - 1)\cdot E$, independent of routing skew $s$.

## Lean 4 Theorem Inventory (`proofs.lean`)

Verified with pure Lean 4 `Init` only (0 external libraries, 0 `sorry`, 0 custom axioms):

1. `tile_alignment_single_expert_bound` — Single-expert ceiling tile rounding satisfies $n \le \text{tileAlign}(B, n) \le n + (B - 1)$.
2. `megablocks_zero_drop_token_conservation` — Exact zero-drop token conservation: $\text{totalTokens} \le \text{paddedTotal}$ and $\text{totalTokens} + \text{paddingWaste} = \text{paddedTotal}$.
3. `tile_alignment_padding_upper_bound` — Global padding upper bound: $\text{paddingWaste} \le (B_{\text{tile}} - 1) \cdot E$ and $\text{paddedTotal} \le N_{\text{assign}} + (B_{\text{tile}} - 1) \cdot E$.
4. `cf_token_conservation_and_drop_split` — Exact capacity-factor conservation: $\text{processedCF} + \text{droppedCF} = \text{totalTokens}$.
5. `cf_drop_lower_bound_under_skew` — Hot-expert drop lower bound: if $n_{\text{hot}} > C$, then $\text{droppedCF} \ge n_{\text{hot}} - C > 0$.
6. `cf_zero_drop_iff_max_le_cap` — Fixed-CF is dropless if and only if $\max_e n_e \le C$.
7. `naive_dense_max_padding_blowup` — Dense max-expert padding lower bound $\text{totalTokens} \le (\max_e n_e)\cdot E$.
8. `megablocks_strictly_dominates_dense_max_padding` — Whenever $N_{\text{assign}} + (B_{\text{tile}}-1)E < n_{\max}\cdot E$, MegaBlocks uses strictly fewer compute slots than dense max-padding.
9. `crossover_skew_threshold_quality_cost` — Crossover skew threshold $s^*$: once $p\cdot(B_{\text{tile}}-1)E < q\cdot(n_{\text{hot}} - C)$, MegaBlocks strictly beats Fixed-CF in quality-adjusted cost.

## Verified Benchmark Metrics (`sim.py`, `T=16384`, `top_k=2`, `B_tile=128`, `base_ppl=5.20`)

### Crossover Skew Thresholds $s^*$ (Quality-Adjusted Cost)
- **E=64:** $s^*(\text{CF}=1.0) = 0.05$, $s^*(\text{CF}=1.25) = 0.00$
- **E=128:** $s^*(\text{CF}=1.0) = 0.10$, $s^*(\text{CF}=1.25) = 0.10$
- **E=256:** $s^*(\text{CF}=1.0) = 0.15$, $s^*(\text{CF}=1.25) = 0.15$

### Selected Sweep Comparison (`E=64` and `E=256`)

| Experts & Skew | Policy | Drop Rate | FLOPs (Overhead) | Latency | Est. PPL ($\Delta$) | QA-Cost |
|---|---|---:|---:|---:|---:|---:|
| **E=64, s=0.0** | **DropLess-MegaOpt (B=128)** | **0.00%** | **1.86T (1.12x)** | **2.61 ms** | **5.200 (+0.000)** | **2.61** |
| | Fixed CF=1.00 | 1.68% | 1.65T (1.00x) | 2.22 ms | 5.257 (+0.057) | 2.53 |
| | Fixed CF=1.25 | 0.00% | 2.06T (1.25x) | 2.78 ms | 5.200 (+0.000) | 2.78 |
| **E=64, s=0.8** | **DropLess-MegaOpt (B=128)** | **0.00%** | **1.84T (1.11x)** | **2.58 ms** | **5.200 (+0.000)** | **2.58** |
| | Fixed CF=1.00 | 35.98% | 1.65T (1.00x) | 2.22 ms | 7.841 (+2.641) | 13.23 |
| | Fixed CF=1.25 | 30.69% | 2.06T (1.25x) | 2.78 ms | 7.210 (+2.010) | 13.79 |
| | Naive Dense-Max-Pad | 0.00% | 14.70T (8.91x) | 19.81 ms | 5.200 (+0.000) | 19.81 |
| **E=64, s=1.8** | **DropLess-MegaOpt (B=128)** | **0.00%** | **1.94T (1.18x)** | **2.72 ms** | **5.200 (+0.000)** | **2.72** |
| | Fixed CF=1.00 | 77.87% | 1.65T (1.00x) | 2.22 ms | 20.299 (+15.099) | 37.64 |
| | Fixed CF=1.25 | 75.45% | 2.06T (1.25x) | 2.78 ms | 18.954 (+13.754) | 44.87 |
| | Naive Dense-Max-Pad | 0.00% | 57.07T (34.61x) | 76.94 ms | 5.200 (+0.000) | 76.94 |
| **E=256, s=1.2** | **DropLess-MegaOpt (B=128)** | **0.00%** | **2.87T (1.74x)** | **4.04 ms** | **5.200 (+0.000)** | **4.04** |
| | Fixed CF=1.00 | 66.23% | 1.65T (1.00x) | 2.22 ms | 14.810 (+9.610) | 29.61 |
| | Fixed CF=1.25 | 63.44% | 2.06T (1.25x) | 2.78 ms | 13.812 (+8.612) | 34.78 |
| | Naive Dense-Max-Pad | 0.00% | 106.80T (64.76x) | 143.99 ms | 5.200 (+0.000) | 143.99 |
| **E=256, s=1.8** | **DropLess-MegaOpt (B=128)** | **0.00%** | **2.92T (1.77x)** | **4.11 ms** | **5.200 (+0.000)** | **4.11** |
| | Fixed CF=1.00 | 87.38% | 1.65T (1.00x) | 2.22 ms | 27.049 (+21.849) | 44.93 |
| | Fixed CF=1.25 | 86.08% | 2.06T (1.25x) | 2.78 ms | 25.969 (+20.769) | 54.87 |
| | Naive Dense-Max-Pad | 0.00% | 226.44T (137.30x) | 305.28 ms | 5.200 (+0.000) | 305.28 |

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
