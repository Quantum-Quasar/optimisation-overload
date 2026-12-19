# Griewank-Walther `Revolve` Optimal Binomial Activation Checkpointing

## Technical Overview

Reverse-mode automatic differentiation over an $L$-layer residual network normally requires $O(L)$ activation memory. Under a strict budget of $c$ checkpoint slots, **Griewank-Walther `Revolve`** (Griewank & Walther, *ACM TOMS* 2000, Algorithm 799) achieves the provably global minimum number of extra forward recomputation steps (`advances`):

$$\beta(t, c) = \binom{t + c}{c}, \qquad \beta(t, c) = \beta(t - 1, c) + \beta(t, c - 1)$$

$$R(L, c) = \min_{1 \le m < L}\Big(m + R(L - m, c - 1) + R(m, c)\Big) = t \cdot L - \beta(t - 1, c + 1)$$

for the unique recomputation depth $t$ satisfying $\beta(t - 1, c) < L \le \beta(t, c)$. Because the right subproblem $[m, L]$ runs with $c - 1$ slots while $x_0$ remains pinned and the left subproblem $[0, m]$ regains all $c$ slots after $x_m$ is freed, the optimal split $m^* \in [\max(\beta(t-2, c), L - \beta(t, c-1)),\, \min(\beta(t-1, c), L - \beta(t-1, c-1))]$ is strictly **asymmetric**—eliminating **24.5%–38.6%** of redundant forward passes vs. memory-matched `Uniform-Sqrt`, **35.4%–51.6%** vs. `Uniform-Bisect`, and **85.3%–91.1%** vs. `Uniform-Segment` at $L = 512\text{--}1024$.

## Verified Metrics (`sim.py`, Exact FP64 Reverse-Mode Tape, `seed = 42`)

| Layers $L$ | Slots $c$ | Revolve Advances | Depth $t$ | Uniform-Bisect | Eliminated vs Bisect | Uniform-Sqrt | Eliminated vs Sqrt | Uniform-Segment | Eliminated vs Segment | Max Grad Err |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2 | **45** | 5 | 50 | 10.0% | 64 | 29.7% | 64 | 29.7% | `0.00e+00` |
| 32 | 3 | **93** | 4 | 100 | 7.0% | 100 | 7.0% | 177 | 47.5% | `0.00e+00` |
| 64 | 4 | **200** | 4 | 214 | 6.5% | 214 | 6.5% | 528 | 62.1% | `0.00e+00` |
| 128 | 6 | **392** | 4 | 450 | 12.9% | 419 | 6.4% | 1,418 | 72.4% | `0.00e+00` |
| 256 | 8 | **804** | 4 | 1,024 | 21.5% | 962 | 16.4% | 4,192 | 80.8% | `0.00e+00` |
| 512 | 12 | **1,488** | 4 | 2,304 | **35.4%** | 1,970 | **24.5%** | 11,147 | **86.7%** | `0.00e+00` |
| 1024 | 16 | **2,956** | 4 | 5,120 | **42.3%** | 4,480 | **34.0%** | 33,216 | **91.1%** | `0.00e+00` |
| 1024 | 32 | **2,477** | 3 | 5,120 | **51.6%** | 4,032 | **38.6%** | 16,864 | **85.3%** | `0.00e+00` |

## Formal Verification Inventory (`proofs.lean` — 14 Pure Lean 4 `Init` Theorems)

Compiled cleanly with `/home/spark/.elan/bin/lean proofs.lean` (ZERO `Mathlib`, ZERO `sorry`, ZERO custom `axiom`s):

1. `choose_zero_right` — $C(n, 0) = 1$.
2. `choose_zero_left` — $C(0, k + 1) = 0$.
3. `choose_succ_succ` — Pascal's identity $C(n + 1, k + 1) = C(n, k) + C(n, k + 1)$.
4. `choose_diag` — Diagonal identity $C(n, n) = 1$.
5. `revolve_beta_zero_t` — $\beta(0, c) = 1$.
6. `revolve_beta_zero_c` — $\beta(t, 0) = 1$.
7. `revolve_beta_recurrence` — Exact Griewank-Walther optimality recurrence $\beta(t+1, c+1) = \beta(t, c+1) + \beta(t+1, c)$.
8. `revolve_beta_pos` — Strict positivity $0 < \beta(t, c)$.
9. `revolve_beta_mono_t` — Monotonicity in recomputation depth $\beta(t, c) \le \beta(t+1, c)$.
10. `revolve_beta_mono_c` — Monotonicity in checkpoint slots $\beta(t, c) \le \beta(t, c+1)$.
11. `revolve_beta_strict_mono_t` — Strict growth in $t$ for $c \ge 1$.
12. `revolve_beta_linear_c1` — 1-slot linear capacity $\beta(t, 1) = t + 1$.
13. `revolve_cost_boundary_continuity` — Continuity of closed-form $R(L, c)$ across every binomial threshold $L = \beta(t+1, c)$.
14. `revolve_dominates_uniform_regimes` — Kernel-decided strict dominance of `revolveAdvances` over both `uniformBisectAdvances` and `uniformSegmentAdvances` on `(16, 2)`, `(64, 4)`, `(256, 8)`, and `(1024, 16)`.

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
