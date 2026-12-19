# `speculative-draft-tree-adaptive-depth` — `AdaptTree-SpecDec` (Wave 25)

**Confidence-Gated Adaptive Speculative Draft Tree (`AdaptTree-SpecDec`)** dynamically selects speculation depth $\gamma(H, B)$ and tree fan-out $f(H, B)$ using live draft-token entropy $H$ and batch size $B$ under an H100-SXM5 80GB roofline model (70B FP8 target + 1.5B FP8 draft head, ridge point $N_{\text{ridge}} = 214.3$ tokens/step), with exact autoregressive (`gamma = 0`) fallback preventing high-batch verification slowdown while preserving exact target distributions (`TVD = 0`).

## Formal Lean 4 Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom axioms) — **10 verified theorems**:
1. `pow_mono_left`: Power monotonicity helper for acceptance rates.
2. `rejection_sampling_token_exact`: Per-token exact marginal conservation `min p q + (p - q) = p`.
3. `zero_loss_target_distribution_preservation`: Full-vocabulary exact rejection sampling (`TVD = 0`).
4. `expected_accepted_tokens_monotonicity`: Monotonicity of cleared-denominator expected accepted tokens in acceptance rate `a` and depth `gamma`.
5. `draft_verify_speedup_threshold`: Exact cleared-denominator `Nat` iff condition for speculative speedup `> 1x`.
6. `batch_size_inversion_point`: Proves the high-batch inversion threshold `B*` where compute-bound verification (`c_comp * B * K`) drives static speculation strictly slower than AR.
7. `static_wide_tree_compute_saturation`: Proves `B * K > N_ridge` compute-roofline saturation for static wide trees.
8. `confidence_gated_early_stopping_dominance`: Proves early stopping strictly dominates extending depth when marginal rate `dT / dL < T_cur / L_cur`.
9. `adaptive_zero_regression_guarantee`: Proves `AdaptTree-SpecDec` throughput is guaranteed `>= AR` for all `(B, alpha)`.
10. `low_batch_tree_fanout_dominance`: Proves tree fan-out strictly dominates fixed chains inside the low-batch HBM-bound plateau.

## Verified Headline Metrics (`1× H100-SXM5 80GB`, `max TVD = 4.43e-16`)

### 1. Throughput Speedup vs Autoregressive Baseline (`alpha = 0.7`, `B = 1..128`)

| Batch $B$ | AR (`tok/s`) | Fixed-Depth $\gamma=5$ | Static Wide Tree ($K=32$) | **`AdaptTree-SpecDec`** | Selected Config |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 39.9 | 2.55× | 3.24× | **3.32×** | `tree_g6_f2` ($\gamma=6, K=40$) |
| **4** | 158.8 | 2.53× | 3.08× | **3.13×** | `tree_g6_f2` ($\gamma=6, K=40$) |
| **8** | 315.3 | 2.51× | 2.57× | **2.75×** | `tree_g4_f2` ($\gamma=4, K=24$) |
| **16** | 621.4 | 2.46× | 1.41× | **2.48×** | `chain_g6` ($\gamma=6, K=7$) |
| **32** | 1,207.9 | 2.37× | **0.76× (inv)** | **2.38×** | `chain_g6` ($\gamma=6, K=7$) |
| **64** | 2,286.8 | 1.56× | **0.41× (inv)** | **1.99×** | `chain_g3` ($\gamma=3, K=4$) |
| **128** | 4,132.6 | **0.92× (inv)** | **0.23× (inv)** | **1.54×** | `chain_g1` ($\gamma=1, K=2$) |

### 2. Mixed-Entropy Dynamic Trace (`50%` easy `alpha~0.86`, `50%` hard `alpha~0.36`, `seed=42`)

| Batch $B$ | Fixed-Depth $\gamma=5$ | Static Wide Tree ($K=32$) | **`AdaptTree-SpecDec`** | Mean $\gamma$ / Mean $K$ |
| :---: | :---: | :---: | :---: | :---: |
| **1** | 2.60× | 3.11× | **3.49×** | 5.04 / 36.2 |
| **16** | 2.51× | 1.35× | **2.87×** | 4.08 / 7.0 |
| **32** | 2.42× | **0.73× (inv)** | **2.75×** | 4.08 / 7.0 |
| **64** | 1.59× | **0.39× (inv)** | **2.01×** | 2.52 / 3.5 |
| **128** | **0.94× (inv)** | **0.22× (inv)** | **1.47×** | 1.00 / 2.0 |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/speculative-draft-tree-adaptive-depth
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
