# `frontier-opt-r3-swiglu-fused-gate-sparsity-skip`: SwiGLU Gate-First Early-Exit & Output-Sparsity Column/Row Pruning

Pure fundamental algorithmic optimization eliminating redundant FFN MACs in gated MLPs ($y = (\text{act}(x W_g) \odot (x W_u)) W_{\text{down}}$). By evaluating $a = \text{act}(x W_g)$ **first** and skipping every neuron $j$ with $|a_j| \le \tau$, we eliminate **both** the $j$-th column of $W_u$ and the $j$-th row of $W_{\text{down}}$ — cutting total FFN FLOPs to $\frac{1 + 2(1 - s)}{3}$ of dense (up to **$2/3$ FLOP elimination** as sparsity $s \to 1$).

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`, Pure `Init` Only)
11 theorems verified with `/home/spark/.elan/bin/lean proofs.lean` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`):
1. `zero_gate_annihilates_neuron` — `0 * u * w_down = 0` annihilates both `W_u` and `W_down` contributions.
2. `exact_zero_skip_preserves_ffn_sum` — Induction over arbitrary neuron lists proving `ffnSum (skipZeroGate neurons) = ffnSum neurons`.
3. `zero_gate_accumulator_invariance` — Streaming FFN accumulator is identically invariant to skipping `a_j = 0`.
4. `single_pruned_neuron_error_bound` — Single pruned neuron bound `a ≤ tau → a * u * w ≤ tau * u * w`.
5. `aggregate_pruned_error_bound` — Inductive aggregate bound `∑ |a_j||u_j||w_j| ≤ tau * (∑ |u_j|) * W_max`.
6. `l2_squared_error_bound` — Cleared-root squared L2 output error bound `err^2 ≤ (tau * U * W)^2`.
7. `gate_first_macs_factorization` — Exact MAC count `d * d_ff + 2 * d * k_active = d * (d_ff + 2 * k_active)`.
8. `swiglu_flop_savings_identity` — Exact identity `gateFirstMacs + 2 * d * k_skip = denseSwiGLUMacs` ($\frac{1 + 2(1 - s)}{3}$).
9. `swiglu_strict_flop_reduction` — Strict FLOP reduction whenever `d > 0` and `k_skip > 0`.
10. `swiglu_two_thirds_asymptotic_floor` — Exact `1/3` floor at 100% sparsity (`3 * gateFirst(0) = dense`).
11. `swiglu_half_sparsity_exact_ratio` — Exact `50%` sparsity cuts total FFN FLOPs by `1/3` (`1.50×` reduction).

## Verified Empirical Metrics (`sim.py`, `d = 1024, d_ff = 4096`)

### 1. Exact Zero-Skipping (ReGLU, $\tau = 0$)
| Sparsity ($s$) | Active Neurons | `max_abs_err` | FLOP Ratio | FLOP Reduction | Dense (ms) | Sparse (ms) | Wall Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0% | 4,096 | `1.95e-14` | `1.0000` | 1.00× | 15.653 | 60.272 | 0.26× |
| 25.0% | 3,072 | `8.44e-15` | `0.8333` | 1.20× | 13.461 | 28.159 | 0.48× |
| 50.0% | 2,048 | `5.33e-15` | `0.6667` | **1.50×** | 19.208 | 35.199 | 0.55× |
| 70.0% | 1,229 | `2.55e-15` | `0.5334` | **1.87×** | 15.500 | 10.977 | **1.41×** |
| **90.0%** | **410** | **`9.99e-16`** | **`0.4001`** | **2.50×** | **18.925** | **6.794** | **2.79×** |

### 2. Bounded-Error SwiGLU Early-Exit Pareto Curve ($\tau > 0$)
| Sparsity ($s$) | Threshold ($\tau$) | RelRMSE | L2 Err $\le$ L2 Bound | Bound Holds | FLOP Ratio | FLOP Reduction | Wall Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0% | `0.0000` | `0.0000` | `0.0000 <= 0.0000` | True | `1.0000` | 1.00× | 0.12× |
| **25.0%** | `0.0332` | **`0.0062`** | `0.2392 <= 17.4062` | True | `0.8333` | **1.20×** | 0.36× |
| **50.0%** | `0.1434` | **`0.0359`** | `1.3931 <= 147.8400` | True | `0.6667` | **1.50×** | 0.35× |
| 70.0% | `0.2556` | `0.0791` | `3.0699 <= 366.7615` | True | `0.5334` | **1.87×** | 0.93× |
| 80.0% | `0.2784` | `0.1071` | `4.1564 <= 457.0500` | True | `0.4666` | **2.14×** | **1.08×** |
| **90.0%** | `1.6554` | `0.2635` | `10.2245 <= 3053.6382` | True | `0.4001` | **2.50×** | **2.55×** |

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 -m pytest -q
python3 verify.py
```
