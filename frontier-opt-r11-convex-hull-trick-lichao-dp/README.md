# Convex Hull Trick (CHT) & Li-Chao Segment Tree (`O(N^2) -> O(N) / O(N log X)`)

Exact algorithmic optimization collapsing $O(N^2)$ linear-envelope dynamic programming recurrences
$$\text{dp}[i] = \min_{0 \le j < i} (m_j x_i + b_j) + c_i$$
(optimal dynamic batching, KV-chunk boundary selection, piecewise-linear activation checkpointing) to **$O(N)$** via Monotone Deque CHT (division-free integer cross-multiplication) and **$O(N \log X)$** via a coordinate-compressed Li-Chao Segment Tree for arbitrary unordered slopes.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified with pure Lean 4 core (`Init` only — **0 `Mathlib`, 0 `sorry`, 0 custom axioms**, **14 theorems**):
1. `int_le_of_mul_le_mul_left` — Positive-factor cancellation lemma over `Int`.
2. `cht_bad_line_elimination` — Exact division-free cross-multiplication bad-line elimination lemma: for $m_1 > m_2 > m_3$ and $(b_3 - b_1)(m_1 - m_2) \le (b_2 - b_1)(m_1 - m_3)$, $\forall x,\; L_1(x) \le L_2(x) \lor L_3(x) \le L_2(x)$.
3. `parallel_line_domination` — Equal-slope domination by smaller intercept.
4. `cht_front_pop_monotone_queries` — Front-popped lines remain dominated for all future queries $x_2 \ge x_1$.
5. `cht_amortized_pop_bound` — `pops <= N` and `pushes + pops <= 2*N` ($O(N)$ amortized).
6. `lichao_midpoint_one_side_only` — Losing line at `mid` can beat winning line on **at most one** side of `mid`.
7. `lichao_left_branch_prunes_right` — Recursing left only is exact on $[\text{mid}, r]$.
8. `lichao_right_branch_prunes_left` — Recursing right only is exact on $[l, \text{mid}]$.
9. `lichao_both_endpoints_dominate_interval` — Endpoint domination implies full-interval domination on $[l, r]$.
10. `lichao_interval_halving` — Strictly shrinking recursion depth $O(\log X)$.
11. `cht_linear_beats_quadratic` — $\forall N \ge 6,\; 2N < N(N-1)/2$.
12. `cht_concrete_5000_speedup` — $> 1,200\times$ deque-op vs. naive-eval collapse at $N=5,000$.
13. `lichao_concrete_5000_speedup` — $> 150\times$ Li-Chao op collapse at $N=5,000, \log X = 16$.
14. `dp_quadratic_cost_linearization` — Exact linearization of $(S_i - S_j)^2 + C$ into `evalLine (-2*S_j) (dp_j + S_j^2) S_i + (S_i^2 + C)`.

## Verified Metrics (`seed=2026`)

### 1. Exact Integer Dynamic-Batching / KV-Chunking DP (`diff == 0`)
| $N$ | Naive $O(N^2)$ (ms) | Deque CHT $O(N)$ (ms) | Li-Chao $O(N \log N)$ (ms) | CHT Wall Speedup | Li-Chao Wall Speedup | CHT Eval Red. | Li-Chao Eval Red. | Max Diff |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 5.24 | 0.27 | 1.38 | 19.7× | 3.8× | 69.4× | 5.8× | **0** |
| 2,000 | 83.83 | 0.93 | 7.24 | 90.3× | 11.6× | 282.5× | 18.5× | **0** |
| **5,000** | **580.41** | **2.69** | **22.02** | **216.1×** | **26.4×** | **702.0×** | **40.7×** | **0** |

### 2. FP64 Parity & Arbitrary Unordered Slopes
- **FP64 Piecewise-Linear DP (`N=1000`):** Both CHT and Li-Chao achieve **`0.000e+00`** max relative error (`< 1e-11`).
- **Arbitrary Unordered Slopes (`1,500` lines × `1,500` queries, negative & positive coords):**
  - **Li-Chao Segment Tree:** **`diff == 0`** (bit-exact!), `20,039` vs. `2,250,000` evaluations (**`112.3×` reduction**).
  - **Deque CHT (without monotonicity):** fails on `1,500 / 1,500` queries.

## Reproduction
```bash
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache_cht
/home/spark/.elan/bin/lean proofs.lean
```
