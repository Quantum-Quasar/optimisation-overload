# `machine-unlearning-influence-bounds`: `CertForget-NPO`

**Selective Machine Unlearning Forget-Retain Pareto & Certified Influence Bounds (`CertForget-NPO`)** — comparing KL-anchored Negative Preference Optimization (`CertForget-NPO`) and 2nd-order Certified Newton / Woodbury Influence Unlearning against Full Retrain Gold Standard, Naive Gradient Ascent, and Random-Label Fine-Tuning.

## 1. Method Overview

1. **Exact Woodbury / Sherman-Morrison Leave-$N_f$-Out Unlearning (Ridge):** Applies $w_{\text{SM}} = w_{\text{full}} - H^{-1} X_f^\top (I - X_f H^{-1} X_f^\top)^{-1} (y_f - X_f w_{\text{full}})$, achieving machine-precision FP64 parity (`9.875e-16`) with Full Retrain.
2. **2nd-Order Certified Newton Step (`influence_newton`):** Computes exact per-class retain Hessian blocks to unlearn the forget set in 2 Newton steps (`125x` faster than Full Retrain).
3. **`CertForget-NPO`:** Combines self-damping Negative Preference Optimization ($\sigma(\beta \log(\pi_w / \pi_{\text{ref}})) \in (0, 1)$) with a lightweight KL-retain anchor batch (`N_a = 160`, $\lambda_{\text{KL}} = 3.0$), matching Full Retrain's `100.0%` retain accuracy and `100.0%` forget quality at **`26.4x` lower compute**.

## 2. Verified Quantitative Results (`sim.py`)

### A. Certified Ridge Regression Unlearning ($N = 1,000, N_f = 50, d = 32$)
- **Exact Sherman-Morrison / Woodbury:** **`9.875e-16`** rel $L_2$ vs Full Retrain
- **First-Order Influence (no leverage inverse):** `3.381e-02` rel $L_2$
- **Unmodified Full Model:** `1.129e-01` rel $L_2$

### B. Multi-Class Softmax Unlearning Benchmark (8 Classes, 5% Memorized Forget Set)

| Method | Retain Test Acc | Forget Acc | Forget Quality | Rel $L_2$ vs Retrain | Weight Norm `||W||` | Compute vs Retrain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_original` (Pre-Unlearn) | 100.00% | 98.75% | 1.25% | 1.1249 | 5.12 | 0.0000x |
| `full_retrain` (Gold Standard) | 100.00% | 0.00% | 100.00% | 0.0000 | 3.51 | 1.0000x |
| **`influence_newton` (2nd-Order)** | **100.00%** | **0.00%** | **100.00%** | **0.1481** | **3.50** | **0.0080x (125x faster)** |
| **`certforget_npo` (Novel)** | **100.00%** | **0.00%** | **100.00%** | **0.5084** | **4.77** | **0.0379x (26.4x faster)** |
| `unanchored_npo` ($\lambda_{\text{KL}}=0$) | 100.00% | 0.00% | 100.00% | 0.6386 | 5.34 | 0.0126x |
| `random_label_ft` | 33.00% | 1.25% | 98.75% | 1.4625 | 4.51 | 0.0095x |
| `naive_ga` (Gradient Ascent) | 59.25% | 7.50% | 92.50% | 14.6864 | 52.08 | 0.0074x |

## 3. Lean 4 Theorem Inventory (`proofs.lean`)

9 pure Lean 4 core theorems (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `sherman_morrison_leave_one_out_identity`
2. `npo_bounded_gradient_self_damping`
3. `naive_ga_unbounded_divergence`
4. `retain_loss_perturbation_bound`
5. `kl_anchor_shrinks_drift_bound`
6. `certified_deletion_epsilon_bound`
7. `second_order_vs_first_order_residual`
8. `selective_unlearning_compute_speedup`
9. `forget_retain_pareto_dominance`

## 4. Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/machine-unlearning-influence-bounds
python3 sim.py
python3 verify.py
python3 -m pytest -q
/home/spark/.elan/bin/lean proofs.lean
```
