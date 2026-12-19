# Log-Domain Stabilized & Anderson-Accelerated Sinkhorn-Knopp OT for MoE Routing

Fundamental numerical optimization for perfectly balanced Mixture-of-Experts (MoE) Token-to-Expert routing (`P 1 = 1`, `P^T 1 = (T/E) 1`):
1. **Log-Domain Stabilization:** Keeps dual potentials `(u, v)` in log space via max-shifted `LSE(x) = m + log(sum(exp(x - m)))`, eliminating IEEE-754 underflow/overflow at small entropic temperature `ε` and materializing `P = exp(S/ε + u + v)` only once at convergence.
2. **Gauge-Fixed Type-II Anderson Acceleration (`AA-LogSinkhorn`):** Accelerates the composed Sinkhorn fixed-point map `v_{k+1} = G(v_k)` strictly in the compact `E`-dimensional expert-dual space (with `v[0] = 0` gauge-fixing and Tikhonov regularization `reg = 1e-10`), cutting iterations and FLOPs by **2.8×–7.0×+** with negligible `O(m^2 E)` overhead.

## Verified Benchmark Table (`T = 128` tokens, `E = 16` experts, `tol = 1e-6`, `max_iter = 2000`)

| Temp `ε` | Naive-Mult | Log-Sinkhorn (err) | AA-LogSinkhorn (err) | Iter Speedup | FLOP Speedup | `\|P_log - P_aa\|` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.200` | 41 it | 41 it (`8.5e-7`) | **14 it** (`4.2e-7`) | **2.93×** | **2.84×** | `9.43e-7` |
| `0.100` | 110 it | 110 it (`9.9e-7`) | **30 it** (`7.3e-7`) | **3.67×** | **3.53×** | `2.77e-6` |
| `0.050` | 323 it | 323 it (`1.0e-6`) | **52 it** (`6.0e-7`) | **6.21×** | **5.97×** | `2.84e-6` |
| `0.020` | >2000 it | >2000 it (`2.2e-5`) | **273 it** (`9.7e-7`) | **>7.33×** | **>7.01×** | — |
| `0.005` | **NaN / UNDERFLOW** | >2000 it (`2.9e-3`) | >2000 it (**`1.8e-5`**) | 160× lower err | Zero NaNs | — |

## Lean 4 Formal Theorem Inventory (`proofs.lean` — Pure `Init`, 11 Theorems)

1. `max_shift_invariance` — Scalar max-shift invariance `max(a + c, b + c) = max(a, b) + c`.
2. `shifted_exponent_invariance` — Exact invariance of stabilized exponent `(a + c) - max(a + c, b + c) = a - max(a, b)`.
3. `maxVec_shift_invariance` — Inductive vector-level shift invariance for arbitrary-length logit rows (`LSE(x + c) = LSE(x) + c`).
4. `dual_potential_gauge_invariance` — Gauge invariance `(u + c, v - c)` of the log-transport matrix.
5. `sinkhorn_row_marginal_preservation` — Exact token marginal preservation under row scaling.
6. `sinkhorn_col_marginal_preservation` — Exact expert capacity preservation under column scaling.
7. `bvn_balanced_capacity_conservation` — Birkhoff-von Neumann total mass conservation (`T · R = E · C`).
8. `bvn_convex_combination_preserves_marginals` — Convex combinations of balanced doubly-stochastic rows preserve marginals.
9. `naive_sinkhorn_fp64_underflow_bound` — Proves `|S|/ε = 800 > 709` exceeds IEEE-754 FP64 `exp` limit at `ε = 0.005`.
10. `anderson_iteration_flop_reduction` — Proves `>= 2×` FLOP reduction whenever `2 · K_aa ≤ K_std`.
11. `anderson_strict_flop_savings` — Strict FLOP savings for any `K_aa < K_std` (`T, E > 0`).

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
