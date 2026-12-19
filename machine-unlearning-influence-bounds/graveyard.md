# Falsification Graveyard: Rejected Naive Machine Unlearning Designs

All quantitative failure modes below are deterministically reproduced by `sim.py` and verified by `verify.py`.

## 1. Naive Gradient Ascent (`naive_ga`)
- **Failure Kind:** `counterexample` / `known_barrier`
- **Strategy:** Maximize cross-entropy loss directly on the forget set $D_f$ (`35` ascent steps, `lr=0.55`) without gradient damping or retain anchoring.
- **Breaks At:** Unbounded negative cross-entropy loss has no lower floor, causing parameter norm `||W||` to explode **$10.2\times$** (from `5.12` to **`52.08`**, relative distance to retrain **`14.69`**; proved unbounded in Lean 4: `naive_ga_unbounded_divergence`). Retain test accuracy crashes from `100.00%` to **`59.25%`** while still leaking `7.50%` forget accuracy (`92.50%` forget quality).
- **Salvage:** Fast $O(|D_f|)$ per-step gradient cost.
- **Closeness:** Fixed completely by replacing unbounded GA with self-damping NPO + KL-retain anchoring (`CertForget-NPO`).

## 2. Random-Label Fine-Tuning (`random_label_ft`)
- **Failure Kind:** `false_step`
- **Strategy:** Fine-tune on $D_f$ with uniformly randomized wrong class labels (`45` steps, `lr=0.40`) to overwrite memorized associations.
- **Breaks At:** Forget samples share non-zero overlap with general retain features (`dims 0..23`), so fitting random labels injects destructive decision boundaries across the general subspace: retain test accuracy collapses from `100.00%` to **`33.00%`** (`-67.0%` drop, `DistRet = 1.4625`).
- **Salvage:** Bounded cross-entropy weight norm (`||W|| = 4.51`).
- **Closeness:** Requires pairing with a strong KL-retain anchor and replacing random-label descent with NPO's self-damping negative preference objective.

## 3. First-Order Influence Function Without Woodbury Leverage Correction (`first_order_inf`)
- **Failure Kind:** `gap`
- **Strategy:** Approximate leave-$N_f$-out ridge unlearning via first-order step $w_{\text{full}} - H_{\text{full}}^{-1} X_f^\top (y_f - X_f w_{\text{full}})$, omitting the exact Woodbury leverage inverse $(I - X_f H_{\text{full}}^{-1} X_f^\top)^{-1}$.
- **Breaks At:** Batch deletion of $N_f = 50$ (`5%`) high-leverage outliers ($N = 1,000, d = 32$): relative parameter error vs Full Retrain remains **`3.381e-02` (3.38%)**, failing certified deletion parity by **$>10^{13}\times$** compared to exact Woodbury (`9.875e-16`).
- **Salvage:** Exact Hessian inverse $H_{\text{full}}^{-1}$ is directly reusable.
- **Closeness:** Solved exactly in $O(N_f^3 + N_f d^2)$ via the Woodbury / Sherman-Morrison leverage inverse (`sherman_morrison_leave_one_out_identity`).

## 4. Unanchored NPO (`unanchored_npo`, $\lambda_{\text{KL}} = 0$)
- **Failure Kind:** `false_step`
- **Strategy:** Apply Negative Preference Optimization on $D_f$ alone without a KL-retain anchor on $D_r$.
- **Breaks At:** While NPO's sigmoid damping prevents GA's norm explosion (`||W|| = 5.34` vs GA's `52.08`), omitting the KL anchor lets weights drift `25.6%` further from the retrained optimum (`DistRet = 0.6386` vs `CertForget-NPO`'s `0.5084`, `||W|| = 5.34` vs `4.77`).
- **Salvage:** Bounded self-damping NPO forget gradient (`npo_bounded_gradient_self_damping`).
- **Closeness:** Adding a lightweight KL-retain anchor batch (`N_a = 160`, $\lambda_{\text{KL}} = 3.0$) tightens weight drift (`kl_anchor_shrinks_drift_bound`) while keeping compute at `0.0379x` of Full Retrain.
