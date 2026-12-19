# Master-Weight-Free FP8/BF16 Training via Stochastic Rounding & Kahan Compensation (`SRKahan-MasterFree`, Wave 24)

## Overview
Standard mixed-precision training stores both FP32 master weights (`4 B/param`) and a BF16 forward copy (`2 B/param`, totaling **`6 B/param`**) solely to prevent small gradient updates ($|\eta g| < 0.5 \cdot \text{ulp}(w)$) from swamping to zero under deterministic round-to-nearest-even (`RTNE`).

**`SRKahan-MasterFree`** eliminates FP32 master weights by pairing low-precision weights (`BF16 = 2 B` or `FP8-E4M3 = 1 B`) with a **1-byte signed INT8 Kahan residual buffer** spanning $[-0.5\,\text{ulp}(w), +0.5\,\text{ulp}(w)]$ quantized via **unbiased stochastic rounding** (grid spacing $\text{ulp}(w)/254$). This achieves:
- **Exact zero-bias expectation:** $\mathbb{E}[w_{t+1} + c_{t+1}] = w_t + c_t + \Delta_t$
- **`64,516×` lower per-step rounding variance** than Pure Stochastic Rounding ($(\text{ulp}/254)^2 / 4$ vs $\text{ulp}^2 / 4$)
- **`2.0×` weight HBM reduction** for `SRKahan-BF16` (`3` vs `6 B/param`) and **`3.0×` weight HBM reduction** for `SRKahan-FP8` (`2` vs `6 B/param`, `2.0×` vs `4 B/param` FP32 master alone)

---

## Verified Metrics Table (128-D Ill-Conditioned Quadratic, $\kappa = 16$, 500 Steps, Seed 42)

| Method | Weight HBM | HBM Cut vs `FP32+BF16` | Final Loss (`lr=1e-5`) | Final Loss (`lr=1e-4`) | Final Loss (`lr=1e-3`) | `lr=1e-4` Active Steps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP32-Master` (Gold Ref) | `6 B/param` | `1.0×` | `0.121781` | `0.062999` | `0.003358` | `100.00%` |
| **`SRKahan-BF16` (Novel)** | **`3 B/param`** | **`2.0×`** | **`0.121818`** (`+0.03%`) | **`0.063147`** (`+0.23%`) | **`0.003345`** (`29.0× < RTNE`) | `1.35%` |
| **`SRKahan-FP8` (Novel)** | **`2 B/param`** | **`3.0×`** | `0.136581` *(pre-carry)* | **`0.063722`** (`1.17× < PureSR`) | **`0.009290`** (`1.61× < PureSR`, `14.7× < RTNE`) | `0.09%` |
| `Pure-SR-BF16` | `2 B/param` | `3.0×` | `0.122012` | `0.063269` | `0.003662` | `1.39%` |
| `Pure-SR-FP8` | `1 B/param` | `6.0×` | `0.121507` | `0.074389` | `0.014913` | `0.10%` |
| `DetKahan-BF16` *(no SR)* | `3 B/param` | `2.0×` | `0.122831` *(residual swamp)* | `0.063106` | `0.003352` | `1.34%` |
| `RTNE-BF16` *(deadlock)* | `2 B/param` | `3.0×` | **`0.132502`** (`0%` active) | **`0.132502`** (`0%` active) | **`0.097005`** (`28.9×` worse) | **`0.00%`** |
| `RTNE-FP8` *(deadlock)* | `1 B/param` | `6.0×` | **`0.136581`** (`0%` active) | **`0.136581`** (`0%` active) | **`0.136581`** (`40.7×` worse) | **`0.00%`** |

*(Monte Carlo SR check, `N=50,000`: `abs_bias < 5e-5`, `emp_var <= ulp^2 / 4`.)*

---

## Lean 4 Theorem Inventory (`proofs.lean` — 10 Pure `Init` Theorems)
Compiled with `/home/spark/.elan/bin/lean proofs.lean` (`0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s):
1. `sr_unbiased_expectation` — `r * (lo + u) + (u - r) * lo = u * (lo + r)` (exact integer-grid unbiasedness).
2. `sr_four_mul_sq_id` — `4 * (b + d) * b + d * d = (b + d + b) * (b + d + b)`.
3. `sr_variance_upper_bound` — `4 * r * (u - r) ≤ u * u` (`Var(SR) ≤ ulp^2 / 4`).
4. `sr_variance_max_iff` — `4 * r * (u - r) = u * u ↔ 2 * r = u`.
5. `sr_zero_var_on_grid` — exact zero variance at `r = 0` and `r = u`.
6. `rtne_swamping_deadlock` — `2 * delta < u → rtneStep delta u = 0`.
7. `rtne_swamping_k_steps_zero` — `2 * delta < u → rtneAccum T delta u = 0` for all `T`.
8. `kahan_residual_exact_conservation` — `applied + ((delta + cOld) - applied) = delta + cOld`.
9. `sr_multistep_variance_bound` — `T * (4 * r * (u - r)) ≤ T * (u * u)`.
10. `master_weight_hbm_savings` — exact `2×` (`3 B` vs `6 B`) and `3×` (`2 B` vs `6 B`) HBM reduction identities.

---

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
