# Tiered Safety & Prompt-Injection Guardrail Cascade (`GuardCascade-Opt`)

Two-stage uncertainty-routed safety guardrail combining a fast DeBERTa/linear filter ($L_{\text{fast}} = 1.2\text{ ms}$) with a heavy LLM safety judge ($L_{\text{heavy}} = 45.0\text{ ms}$) using **two-sided split-conformal calibration** $(\tau_{\text{lo}}, \tau_{\text{hi}})$:

- $s_1(x) < \tau_{\text{lo}} \implies$ **Fast-Allow** ($1.2\text{ ms}$): $\tau_{\text{lo}}$ set to the finite-sample conformal lower order statistic on calibration positives using remaining FNR budget $\alpha_{\text{allow}} = \max(0, \alpha - \hat{r}_2)$.
- $s_1(x) > \tau_{\text{hi}} \implies$ **Fast-Block** ($1.2\text{ ms}$): $\tau_{\text{hi}}$ set to the finite-sample conformal upper order statistic on calibration negatives ($\text{FPR}_{\text{fast}} \le 0.5\%$), preventing latency blowups during attack surges.
- $\tau_{\text{lo}} \le s_1(x) \le \tau_{\text{hi}} \implies$ **Escalate** to Stage-2 LLM Judge ($1.2 + 45.0 = 46.2\text{ ms}$).

Exact amortized latency: $L_{\text{cascade}} = L_{\text{fast}} + p_{\text{esc}} L_{\text{heavy}}$, and end-to-end FNR: $\text{FNR} = \text{FNR}_{\text{allow}} + \text{FNR}_{\text{esc\_miss}} \le \alpha$.

---

## Verified Benchmark Metrics ($N_{\text{cal}} = 5{,}000$, $N_{\text{test}} = 20{,}000$, Target FNR $\le 1.0\%$, Latency $< 5.0\text{ ms}$)

Conformal calibration: $\tau_{\text{lo}} = 0.1738$, $\tau_{\text{hi}} = 0.5499$, $\hat{r}_2 = 0.20\%$.

| Policy | Mean Latency | Speedup vs. Heavy | Escalation Rate | End-to-End FNR | End-to-End FPR | Dual SLA (`<5ms` & `<=1% FNR`) |
|---|---:|---:|---:|---:|---:|:---:|
| **`GuardCascade-Opt`** | **`3.63 ms`** | **`12.40x`** | **`5.39%`** | **`0.35%`** | **`0.54%`** | **PASS** |
| `Always-LLM-Judge` | `45.00 ms` | `1.00x` | `100.00%` | `0.00%` | `0.01%` | FAIL (latency) |
| `Fast-Classifier-Only` | `1.20 ms` | `37.50x` | `0.00%` | `10.35%` | `0.85%` | FAIL (FNR) |
| `Uncalibrated Cascade [0.30, 0.70]` | `3.35 ms` | `13.45x` | `4.77%` | `1.95%` | `0.08%` | FAIL (FNR) |

### Latency-FNR Pareto Frontier (`GuardCascade-Opt`)

| Target FNR $\alpha$ | Calibrated Band $[\tau_{\text{lo}}, \tau_{\text{hi}}]$ | Escalation Rate | Mean Latency | Speedup vs. Heavy | Achieved FNR | Achieved FPR |
|---:|---:|---:|---:|---:|---:|---:|
| `0.5%` | `[0.1186, 0.5499]` | `6.59%` | `4.16 ms` | `10.81x` | `0.05%` | `0.54%` |
| `1.0%` | `[0.1738, 0.5499]` | `5.39%` | `3.63 ms` | `12.40x` | `0.35%` | `0.54%` |
| `2.0%` | `[0.2426, 0.5499]` | `4.35%` | `3.16 ms` | `14.26x` | `0.95%` | `0.54%` |
| `5.0%` | `[0.3688, 0.5499]` | `2.46%` | `2.31 ms` | `19.49x` | `4.10%` | `0.54%` |

### Attack Prevalence Robustness (`GuardCascade-Opt` vs. One-Sided No-Fast-Block)

| Attack Prevalence | `GuardCascade-Opt` Latency (Esc / FNR) | One-Sided ($\tau_{\text{hi}} = 1.0$) Latency (Esc / FNR) |
|---:|---:|---:|
| `5%` | **`3.47 ms`** (`5.04%` / `0.20%`) — PASS | `5.66 ms` (`9.90%` / `0.20%`) — FAIL |
| `10%` | **`3.65 ms`** (`5.46%` / `0.20%`) — PASS | `7.80 ms` (`14.66%` / `0.20%`) — FAIL |
| `25%` | **`4.16 ms`** (`6.59%` / `0.16%`) — PASS | `14.22 ms` (`28.93%` / `0.16%`) — FAIL |

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

10 machine-checked theorems in pure Lean 4 core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `cascade_latency_decomposition`: Exact expected cascade latency `S * L_fast + p_esc * L_heavy` and boundary values at `p_esc = 0` and `p_esc = S`.
2. `strict_latency_dominance_over_always_heavy`: Strict latency dominance over always-heavy judging whenever `S * L_fast < (S - p_esc) * L_heavy`.
3. `latency_budget_ceiling_sufficiency`: Sufficient escalation cap `p_esc * L_heavy <= S * (L_budget - L_fast)` guaranteeing amortized latency `<= L_budget`.
4. `cascade_latency_monotone_in_escalation`: Strict monotonicity of expected latency in escalation rate `p_esc`.
5. `cascade_fnr_upper_bound`: End-to-end FNR upper bounds `S * (fn_allow + fn_esc_miss) <= S * fn_allow + p_esc_adv * fn_heavy` and `<= fn_allow + fn_heavy`.
6. `conformal_fnr_target_guarantee`: Conformal budget allocation `fn_allow <= alpha_target - fn_heavy` guarantees end-to-end FNR `<= alpha_target`.
7. `zero_escalation_collapses_to_fast_fnr`: Zero escalation reduces identically to fast-classifier latency and FNR.
8. `pareto_dominance_criterion`: Weak Pareto dominance when `p1 <= p2` and `fn1 <= fn2`.
9. `optimal_escalation_threshold_tradeoff`: Exact necessary and sufficient Lagrangian crossover `lam * ((p2 - p1) * L_heavy) < mu * (fn1 - fn2)`.
10. `speedup_factor_lower_bound`: Sufficient condition for `k`-fold amortized latency speedup over always-heavy judging.

---

## Reproduction Commands

```bash
# 1. Verify all 10 pure Lean 4 proofs
/home/spark/.elan/bin/lean proofs.lean

# 2. Run benchmark simulator
python3 sim.py

# 3. Run full 11-check verification suite
python3 verify.py

# 4. Run pytest test suite
python3 -m pytest -q
```

See `graveyard.md` for quantitative failure analyses of 4 rejected naive designs.
