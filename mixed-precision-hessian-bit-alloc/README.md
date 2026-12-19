# Hessian-Trace Mixed-Precision Bitwidth Allocation (`HessianIP-BitAlloc`)

Layer-wise Fisher/Hessian-trace weighted integer-programming bitwidth allocation across `{2, 3, 4, 8}`-bit weight formats under an exact memory budget, formulated as an exact Multiple-Choice Knapsack DP and backed by 9 machine-checked pure Lean 4 theorems.

## Technical Overview

Given an $L$-layer transformer with per-layer parameter counts $n_l$, Hessian trace $\text{Tr}(H_l)$, and quantization MSE $\text{MSE}_l(b)$ over discrete bitwidths $b \in \{2, 3, 4, 8\}$, `HessianIP-BitAlloc` minimizes the second-order Taylor loss perturbation:
$$\min_{b_0,\dots,b_{L-1} \in \{2,3,4,8\}} \sum_{l=0}^{L-1} \frac{1}{2}\text{Tr}(H_l)\,\text{MSE}_l(b_l) \quad \text{subject to} \quad \sum_{l=0}^{L-1} n_l b_l \le B$$

Because both memory consumption and second-order quadratic perturbation decompose additively across layers, Bellman's principle of optimality holds exactly, allowing a deterministic $O(L \cdot B \cdot |\mathcal{B}|)$ dynamic program (`solve_hessian_ip_dp`) to find the exact integer global optimum—strictly dominating uniform quantization, heuristic edge-FP16 rules, L2-norm-only allocation, and greedy marginal-ratio heuristics.

## Lean 4 Theorem Inventory (`proofs.lean`)

Verified with pure Lean 4 `Init` only (0 external libraries, 0 `sorry`, 0 custom axioms):

1. `memory_budget_additive_and_conservation` — Total bit footprint decomposes additively across layer partitions and conserves exact budget slack.
2. `quadratic_perturbation_additive_decomp` — Second-order Hessian-weighted loss perturbation decomposes additively across layer partitions.
3. `quant_mse_4x_per_bit_scaling` — Strict $4\times$ per-bit quantization MSE reduction ($b_1 < b_2 \implies 4^{b_1} < 4^{b_2}$ and $V\cdot 4^{b_1} < V\cdot 4^{b_2}$).
4. `monotonic_distortion_reduction` — Strictly reducing a sensitive layer's quantization distortion strictly lowers total network perturbation.
5. `optimality_exchange_inequality` — Necessary pairwise exchange optimality condition: no feasible budget-preserving swap yields net improvement.
6. `improving_swap_strictly_dominates` — Converse constructive proof that any violation of the exchange inequality admits a strictly better feasible allocation.
7. `dp_bellman_optimal_substructure` — Bellman optimal substructure for exact Multiple-Choice Knapsack DP recursion.
8. `mixed_4_2_dominates_uniform_3_3` — Exact Pareto dominance of mixed `(4, 2)`-bit over uniform `(3, 3)`-bit at identical bit budget under Hessian skew.
9. `zero_sensitivity_min_bit_optimal` — Layers with zero curvature optimally receive the minimum bitwidth, releasing exact bit slack for sensitive layers.

## Verified Benchmark Metrics (`sim.py`, `seed=42`)

### 32-Layer LLM-8B Profile (FP16 PPL = `5.450`)

| Policy | Avg bpw | Memory (GiB) | Perturbation $\Omega$ | Est. PPL ($\Delta$ vs FP16) | Bit Allocation Histogram |
|---|---:|---:|---:|---:|---|
| Uniform 2-bit | 2.00 | 1.64 | 223.37 | 13.926 (+8.476) | `{2: 32}` |
| Uniform 3-bit | 3.00 | 2.46 | 31.08 | 6.210 (+0.760) | `{3: 32}` |
| Heuristic Edge-FP16 (3.00 target) | 3.75* | 3.07 | 121.61 | 9.083 (+3.633) | `{2: 28, 16: 4}` |
| Heuristic Edge-FP16 (4.00 bpw) | 4.00 | 3.28 | 116.48 | 8.889 (+3.439) | `{2: 20, 3: 8, 16: 4}` |
| L2-Norm-Only Alloc (3.00 bpw) | 3.00 | 2.46 | 32.01 | 6.234 (+0.784) | `{2: 5, 3: 22, 4: 5}` |
| **HessianIP-BitAlloc (3.00 bpw)** | **3.00** | **2.46** | **10.80** | **5.703 (+0.253)** | `{2: 10, 3: 12, 4: 10}` |
| **HessianIP-BitAlloc (3.50 bpw)** | **3.50** | **2.87** | **6.85** | **5.609 (+0.159)** | `{2: 4, 3: 16, 4: 10, 8: 2}` |
| Uniform 4-bit | 4.00 | 3.28 | 6.42 | 5.599 (+0.149) | `{4: 32}` |
| **HessianIP-BitAlloc (4.00 bpw)** | **4.00** | **3.28** | **4.12** | **5.545 (+0.095)** | `{2: 2, 3: 16, 4: 9, 8: 5}` |

*\*Edge-FP16 cannot fit 3.00 bpw on 32 layers because 4 FP16 layers + 28 2-bit layers already require 3.75 bpw.*

### 80-Layer LLM-70B Profile (FP16 PPL = `3.200`)

| Policy | Avg bpw | Memory (GiB) | Perturbation $\Omega$ | Est. PPL ($\Delta$ vs FP16) | Bit Allocation Histogram |
|---|---:|---:|---:|---:|---|
| Uniform 2-bit | 2.00 | 15.27 | 408.79 | 6.411 (+3.211) | `{2: 80}` |
| Uniform 3-bit | 3.00 | 22.91 | 58.24 | 3.533 (+0.333) | `{3: 80}` |
| Heuristic Edge-FP16 (3.00 bpw) | 3.00 | 22.91 | 179.89 | 4.345 (+1.145) | `{2: 52, 3: 24, 16: 4}` |
| Heuristic Edge-FP16 (4.00 bpw) | 4.00 | 30.55 | 25.05 | 3.339 (+0.139) | `{3: 48, 4: 28, 16: 4}` |
| L2-Norm-Only Alloc (3.00 bpw) | 3.00 | 22.91 | 53.81 | 3.507 (+0.307) | `{2: 12, 3: 56, 4: 12}` |
| **HessianIP-BitAlloc (3.00 bpw)** | **3.00** | **22.91** | **21.16** | **3.317 (+0.117)** | `{2: 22, 3: 40, 4: 17, 8: 1}` |
| **HessianIP-BitAlloc (3.50 bpw)** | **3.50** | **26.73** | **12.64** | **3.270 (+0.070)** | `{2: 8, 3: 48, 4: 18, 8: 6}` |
| Uniform 4-bit | 4.00 | 30.55 | 12.17 | 3.267 (+0.067) | `{4: 80}` |
| **HessianIP-BitAlloc (4.00 bpw)** | **4.00** | **30.55** | **6.89** | **3.238 (+0.038)** | `{2: 3, 3: 38, 4: 28, 8: 11}` |

### Exact Global Optimality Check (7-Layer Heterogeneous Profile, `seed=8`, `2.75 bpw`)
- **Exact DP (`HessianIP-BitAlloc`):** $\Omega = 20.197106$ (`bpw = 2.737`, exact `0.00e+00` gap vs brute-force enumeration).
- **Greedy Marginal-Ratio:** $\Omega = 28.457965$ (**+40.90% suboptimal**).

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
