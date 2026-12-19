# Lean 4 Formal Horner's Method & Estrin's $O(\log n)$ Parallel-Depth Tree

Frontier algorithmic optimization lab formally verifying **Horner's rule** (minimal multiplication count $n$ vs naive $n(n+1)/2$) and **Estrin's pairwise binary-tree evaluation** ($O(\log_2 n)$ critical-path FMA latency collapse) in **18 pure Lean 4 (`Init`-only) theorems**, paired with a cycle-accurate superscalar FMA pipeline simulator and 100,000-point FP64/integer benchmarks.

## Core Algebra

For $P(x) = \sum_{k=0}^n c_k x^k$:
1. **Horner's Rule:** $P(x) = c_0 + x(c_1 + x(c_2 + \dots))$ executes exactly $n$ FMAs (optimal by Ostrowski/Pan), cutting multiplications by $(n+1)/2 \times$ over naive monomial evaluation, but forms an $n$-stage serial dependency chain (`4n` cycles on a 4-cycle FMA pipeline).
2. **Estrin's Pairwise Tree:** Contracts adjacent pairs in parallel:
   $$[c_0, c_1, c_2, c_3, \dots] \mapsto [c_0 + c_1 x,\; c_2 + c_3 x,\; \dots] \quad \text{evaluated at } x^2,$$
   halving the polynomial length at every level ($\lceil \log_2(n + 1) \rceil$ levels total) so wide superscalar and GPU warp FMA pipelines execute independent pairs concurrently.

## Lean 4 Formal Verification (`proofs.lean`)

18 public theorems compiled with pure Lean 4 `Init` (**0 `Mathlib`**, **0 `sorry`**, **0 custom `axiom`**):
- **Horner $\equiv$ Naive Monomial (Theorems 1–4):** `horner_eq_naive` ($\forall \text{coeffs}, x$), `horner_eval_zero`, `horner_eval_append`, `horner_eval_scale`.
- **Minimal Multiplication Count (Theorems 5–8):** `naiveMults_double`, `naiveMults_eq_closed_form` ($n(n+1)/2$), `horner_mults_strictly_less_naive` ($\forall n \ge 2$), `horner_mults_collapse_factor` ($k \cdot n \le n(n+1)/2$ for $2k \le n+1$).
- **Estrin $\equiv$ Horner $\equiv$ Naive (Theorems 9–13):** `estrinPairStep_length`, `estrinPairStep_preserves_eval`, `estrinEvalAux_eq_horner`, `estrin_eq_horner`, `estrin_eq_naive`.
- **Critical-Path Latency Collapse (Theorems 14–18):** `estrin_depth_log2_upper`, `estrin_depth_exact_pow2`, `estrin_strictly_shallower_than_horner`, `estrin_fma_cycles_lt_horner`, `estrin_over_3x_latency_collapse` ($>3\times$ FMA cycle reduction for $n = 2^k - 1, k \ge 4$).

## Benchmarks (`sim.py`, 100k FP64 Points, 4-Cycle FMA, 2-Wide Issue)

| Degree $n$ | Naive Mults | Horner Mults | Mult Cut | Horner Cycles | Estrin Cycles | 2-Wide ILP Speedup | Estrin vs Horner FP64 Err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 36 | 8 | 4.50× | 32 | 19 | **1.68×** | `8.33e-17` |
| 16 | 136 | 16 | 8.50× | 64 | 27 | **2.37×** | `5.55e-17` |
| 32 | 528 | 32 | 16.50× | 128 | 39 | **3.28×** | `5.55e-17` |
| 64 | 2,080 | 64 | 32.50× | 256 | 59 | **4.34×** | `5.55e-17` |

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
