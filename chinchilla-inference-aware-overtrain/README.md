# Inference-Amortized Overtraining Scaling Laws (`InfAware-Chinchilla`)

Jointly minimizes total lifecycle compute for a target validation loss $L^*$ across lifetime serving demand $D_{\text{inf}} \in [10^{10}, 10^{14}]$ tokens (10B–100T):

$$C_{\text{tot}}(N; D_{\text{inf}}) = C_{\text{train}}(N, D(N)) + C_{\text{inf}}(N, D_{\text{inf}}) = 6 N D(N) + 2 N D_{\text{inf}}$$

subject to the Chinchilla iso-loss contour (Besiroglu et al. 2024 replication of Hoffmann et al. 2022: $E = 1.6934$, $A = 482.01$, $B = 2085.43$, $\alpha = 0.3478$, $\beta = 0.3658$):

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} = L^* \quad \Longrightarrow \quad D(N) = \left(\frac{B}{\Delta L - A N^{-\alpha}}\right)^{1/\beta}, \quad N > N_{\min}(L^*) = \left(\frac{A}{\Delta L}\right)^{1/\alpha}$$

### Exact First-Order KKT Condition

Differentiating $C_{\text{tot}}(N; D_{\text{inf}})$ along the iso-loss contour yields a strictly monotone KKT equation with a unique global minimizer $N^*(D_{\text{inf}}) \in (N_{\min}(L^*), N_{\text{chin}}^*]$:

$$\frac{\alpha}{\beta} \frac{A N^{-\alpha}}{B D(N)^{-\beta}} = 1 + \frac{D_{\text{inf}}}{3 D(N)}$$

- At $D_{\text{inf}} = 0$, this recovers the exact Classic Chinchilla optimum (`20.21:1` at $L^* = 2.00$).
- For any two iso-loss models with $N_2 < N_1$ and $N_2 D_2 > N_1 D_1$, overtraining breaks even at exactly:
  $$D_{\text{inf}}^* = \frac{3 (N_2 D_2 - N_1 D_1)}{N_1 - N_2}$$

---

## Verified Benchmark Metrics ($L^* = 2.00$, $N_{\min} = 1.551\text{B}$)

Classic Chinchilla ($D_{\text{inf}} = 0$): $N = 10.593\text{B}$, $D = 214.11\text{B}$, $D/N = 20.21:1$.
Break-even serving volume of Fixed `100:1` vs. Classic Chinchilla: $D_{\text{inf}}^* = 3.271 \times 10^{11}$ tokens (`0.327T`).

| Serving Demand $D_{\text{inf}}$ | `InfAware` $N^*$ | Optimal $D^*/N^*$ | `InfAware` $C_{\text{tot}}$ (FLOPs) | Savings vs. Chinchilla (`20:1`) | Savings vs. Fixed `100:1` | Savings vs. Naive Smallest | `\|KKT\|` Residual |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `10.593B` | `20.2:1` | `1.3608e+22` | `0.00%` | `20.19%` | `99.93%` | `1.55e-15` |
| `10B` (`1e10`) | `10.371B` | `21.1:1` | `1.3818e+22` | `0.02%` | `19.46%` | `99.93%` | `4.44e-16` |
| `100B` (`1e11`) | `8.969B` | `28.5:1` | `1.5546e+22` | `1.15%` | `14.19%` | `99.93%` | `3.33e-15` |
| `1T` (`1e12`) | `5.616B` | `86.7:1` | `2.7647e+22` | `20.54%` | `0.23%` | `99.87%` | `4.44e-16` |
| `10T` (`1e13`) | `3.343B` | `473.7:1` | `9.8623e+22` | `56.26%` | `20.25%` | `99.53%` | `9.33e-15` |
| `100T` (`1e14`) | `2.377B` | `2838.6:1` | `5.7151e+23` | `73.19%` | `47.24%` | `97.29%` | `7.11e-15` |

### Sensitivity Across Target Losses (at $D_{\text{inf}} = 10^{14}$ tokens)

| Target Loss $L^*$ | Chinchilla $N$ ($D/N$) | `InfAware` $N^*$ ($D^*/N^*$) | Lifecycle FLOP Savings vs. Chinchilla |
|---:|---:|---:|---:|
| `2.10` | `4.70B` (`21.0:1`) | `0.98B` (`5356.4:1`) | `76.07%` |
| `2.00` | `10.59B` (`20.2:1`) | `2.38B` (`2838.6:1`) | `73.19%` |
| `1.90` | `32.96B` (`19.1:1`) | `8.49B` (`1161.2:1`) | `67.26%` |

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

10 machine-checked theorems in pure Lean 4 core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `lifecycle_compute_decomposition`: Exact additive decomposition $C_{\text{tot}}(N, D, D_{\text{inf}}) = C_{\text{train}}(N, D) + C_{\text{inf}}(N, D_{\text{inf}})$.
2. `chinchilla_recovery_at_zero_demand`: Exact reduction $C_{\text{tot}}(N, D, 0) = C_{\text{train}}(N, D)$ recovering Classic Chinchilla at zero serving demand.
3. `overtraining_breakeven_serving_volume`: Necessary and sufficient break-even threshold $D_{\text{inf}} (N_1 - N_2) \ge 3(N_2 D_2 - N_1 D_1) \iff C_{\text{tot}}(N_2, D_2, D_{\text{inf}}) \le C_{\text{tot}}(N_1, D_1, D_{\text{inf}})$.
4. `overtraining_strictly_worse_below_breakeven`: Overtraining is strictly suboptimal below break-even.
5. `overtraining_dominance_preserved_above_breakeven`: Once overtraining wins at $D_{\text{inf}, 1}$, it remains dominant for all $D_{\text{inf}, 2} \ge D_{\text{inf}, 1}$.
6. `optimal_N_monotone_nonincreasing_in_Dinf`: Revealed-preference monotonicity $N^*(D_{\text{inf}, 2}) \le N^*(D_{\text{inf}, 1})$ whenever $D_{\text{inf}, 1} < D_{\text{inf}, 2}$.
7. `strict_optimal_N_reduction_under_higher_demand`: Strict optimal model size shrinkage $N_2 < N_1$ whenever the optimum shifts under higher serving demand.
8. `iso_loss_smaller_N_implies_larger_overtrain_ratio`: Smaller iso-loss model ($N_2 < N_1, D_1 < D_2$) strictly increases overtraining ratio ($D_1 N_2 < D_2 N_1$).
9. `lifecycle_compute_gap_strictly_grows_with_demand`: Inference compute savings $2(N_1 - N_2) D_{\text{inf}}$ strictly increase with $D_{\text{inf}}$.
10. `training_amortization_within_1_over_m`: Training compute is amortized to $\le 1/m$ of inference compute whenever $D_{\text{inf}} \ge 3 m D$.

---

## Reproduction Commands

```bash
# 1. Verify all 10 pure Lean 4 proofs
/home/spark/.elan/bin/lean proofs.lean

# 2. Run benchmark simulator
python3 sim.py

# 3. Run full 11-check verification suite
python3 verify.py

# 4. Run pytest unit & property test suite
python3 -m pytest -q
```

See `graveyard.md` for quantitative failure analyses of 4 rejected naive designs.
