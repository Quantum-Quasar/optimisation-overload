# Auxiliary-Loss-Free Dynamic MoE Bias Load Balancing (`AuxFree-BiasMoE`)

Formal Lean 4 verification and deterministic NumPy MoE training simulation of DeepSeek-V3 style **Auxiliary-Loss-Free Load Balancing** (`b_i += gamma * sign(mean_load - load_i)`), benchmarked against Switch/GShard auxiliary loss (`alpha = 0.01`, `0.10`), unbalanced routing, and naive large-gamma bias oscillation across **64, 128, and 256 experts**.

## Architecture Summary
1. **Decoupled Selection vs. Gating**:
   - **Expert selection** uses biased sigmoid affinities $r_i(x) = s_i(x) + b_i$ to pick the top-$k$ experts $I_k(x)$.
   - **Gating weights** use **only** unbiased affinities $g_i(x) = s_i(x) / \sum_{j \in I_k} s_j(x)$, and the differentiable objective contains **zero** auxiliary load-balancing loss ($\alpha = 0$).
2. **Zero-Interference Lyapunov Bias Control**:
   - After each step, routing biases update outside autograd via $b_i \leftarrow b_i + \gamma \operatorname{sign}(\bar{c} - c_i)$ (zero-centered to preserve shift invariance), with gentle late-phase decay (`0.25 * gamma`) in the final 20% of training.
   - Eliminates the negative gradient cosine (`GradCos < 0`) between language-modeling loss and load balancing, achieving strictly the **lowest capacity-constrained loss (`Cap_loss`)** across all expert scales while maintaining `< 4%` token drops under `CF = 1.25`.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
9 pure Lean 4 `Init` theorems (**zero** `import Mathlib`, **zero** `sorry`, **zero** custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `token_conservation_across_experts` | Total expert token load is strictly conserved (`sum_load = T * k = E * meanLoad`) under any bias-shifted top-$k$ assignment. |
| 2 | `zero_gradient_interference_identity` | Decoupled `alpha = 0` preserves exact LM gradient `g_lm`, while any `alpha > 0` with `g_aux ≠ 0` strictly perturbs it. |
| 3 | `aux_loss_gradient_conflict_reversal` | Opposing auxiliary gradient (`g_lm > 0`, `g_aux < 0`) reduces descent and reverses direction once `alpha * (-g_aux) > g_lm`. |
| 4 | `bias_update_sign_monotonicity` | Overloaded experts strictly decrease bias, underloaded strictly increase, and balanced experts are exact fixed points. |
| 5 | `bias_update_lyapunov_contraction` | Pairwise bias gap `b_i - b_j` contracts strictly by exact `2 * gamma` per step for overloaded/underloaded pairs. |
| 6 | `bias_sum_conservation` | Symmetric pairwise sign updates strictly conserve `b_i + b_j`, preventing global bias drift. |
| 7 | `large_gamma_overshoot_oscillation_cliff` | When `gamma > b_i - b_j > 0`, a single step overshoots past zero into a strictly larger magnitude of opposite sign (limit-cycle oscillation). |
| 8 | `max_load_violation_zero_drop_bound` | `MaxVio <= vioPct` with capacity factor `cfPct >= 100 + vioPct` guarantees `maxLoad <= cap` (strictly zero dropped tokens). |
| 9 | `quadratic_load_energy_minimum_at_uniform` | Switch/GShard quadratic load energy satisfies `2(c_1^2 + c_2^2) = 4m^2 + (c_1 - c_2)^2 >= 4m^2`, minimized iff `c_1 = c_2 = m`. |

## Verified Benchmark Metrics (`sim.py`, `top_k = 4`, `CF = 1.25`, seed `42`)

| Experts | Method | LM Loss | **Cap Loss (`CF=1.25`)** | MaxVio | Drop Rate | GradCos |
|---:|---|---:|---:|---:|---:|---:|
| **64** | `no_balance` | `0.8018` | `3.5012` | `6.459` | `49.78%` | `+0.000` |
| **64** | `aux_0.01` | `0.9623` | `2.2890` | `2.184` | `22.24%` | `-0.216` |
| **64** | `aux_0.10` | `1.3024` | `1.4695` | `0.734` | `3.39%` | `-0.121` |
| **64** | `large_gamma` (`0.35`) | `3.3035` | `4.9544` | `7.537` | `62.96%` | `+0.000` |
| **64** | **`auxfree_bias`** | **`1.1569`** | **`1.2270`** | **`0.756`** | **`3.15%`** | **`+0.000`** |
| **128** | `no_balance` | `0.7925` | `4.6425` | `12.766` | `57.14%` | `+0.000` |
| **128** | `aux_0.01` | `1.0256` | `2.7263` | `3.253` | `20.34%` | `-0.286` |
| **128** | `aux_0.10` | `1.4440` | `1.6561` | `0.869` | `3.49%` | `-0.113` |
| **128** | `large_gamma` (`0.35`) | `2.6089` | `5.3729` | `12.906` | `63.08%` | `+0.000` |
| **128** | **`auxfree_bias`** | **`1.2687`** | **`1.3517`** | **`0.925`** | **`3.34%`** | **`+0.000`** |
| **256** | `no_balance` | `1.0333` | `6.5398` | `24.816` | `59.89%` | `+0.000` |
| **256** | `aux_0.01` | `1.6059` | `2.7966` | `2.966` | `17.52%` | `-0.238` |
| **256** | `aux_0.10` | `1.9645` | `2.0877` | `0.881` | `2.99%` | `-0.042` |
| **256** | `large_gamma` (`0.35`) | `4.1816` | `7.8490` | `20.159` | `70.84%` | `+0.000` |
| **256** | **`auxfree_bias`** | **`1.7642`** | **`1.8987`** | **`1.034`** | **`3.96%`** | **`+0.000`** |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
