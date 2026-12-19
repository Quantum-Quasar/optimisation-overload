# Mathematical Proofs: `lora-plus-asymmetric-lr-scaling`

All core scaling, memory-neutrality, stability, and speedup inequalities are machine-checked in Lean 4.36.0 (`proofs.lean`, pure `Init`, 0 `sorry`, 0 custom axioms).

## 1. Exact Infinite-Width ($\mu$P) Asymmetric Ratio Derivation
Consider a wide linear layer $W = W_0 + \frac{\alpha}{r} B A$ with width $n$, rank $r \ll n$, inputs $x \in \mathbb{R}^n$ with $x_i = \Theta(1)$, $A \in \mathbb{R}^{r \times n}$ initialized as $A_{ij} \sim \mathcal{N}(0, 1/n)$, and $B \in \mathbb{R}^{n \times r}$ initialized at $0$.

1. **Forward scale:** $A x = \Theta(1)$ per coordinate (independent of $n$).
2. **Feature-update decomposition:** After one AdamW step with learning rates $(\eta_A, \eta_B)$,
   $$\Delta(B A x) = (\Delta B) A x + B (\Delta A) x + (\Delta B)(\Delta A) x.$$
3. **Maximal Update ($\mu$P) balance:**
   - For $(\Delta B) A x = \Theta(1)$, since $A x = \Theta(1)$ and Adam makes entrywise updates $\Delta B_{ij} = \Theta(\eta_B)$, we require **$\eta_B = \Theta(1)$**.
   - For $B (\Delta A) x = \Theta(1)$, since $B = \Theta(1)$ and $(\Delta A) x$ sums $n$ gradient-correlated terms of size $\Theta(\eta_A)$, we require **$\eta_A = \Theta(1/n)$**.
   - Therefore, the exact $\mu$P ratio is $\lambda^*(n) = \eta_B / \eta_A = \Theta(n)$ (`mup_width_invariant_eta_b` in `proofs.lean`).

## 2. Zero Extra Memory Invariant
Changing $(\eta_A, \eta_B)$ alters only scalar optimizer hyperparameters. Both trainable parameter count $2 r n$ (`zero_extra_param_memory`) and AdamW moment buffers $2 \cdot (2rn)$ (`zero_extra_optimizer_state`) remain strictly unchanged (0 extra bytes vs standard LoRA), while staying strictly below full fine-tuning $n^2$ whenever $2r < n$ (`lora_strictly_smaller_than_full`).

## 3. Falsification Proofs for Dead Ends
- **Symmetric LoRA ($\lambda = 1$):** Setting $\eta_A = \eta_B = \Theta(1/n)$ to keep $(\Delta A) x = \Theta(1)$ shrinks $(\Delta B) A x = \Theta(1/n)$, slowing convergence proportionally to width $n$ (`speedup_step_savings_bound`).
- **Inverted Ratio ($\lambda < 1$):** Enforcing $\eta_A = k \eta_B$ ($k \ge 2$) strictly starves $B$ (`inverted_ratio_starves_b`), stalling feature alignment.
- **Unbounded Ratio ($\lambda \gg \lambda^*$):** Pushing $\eta_B L > 2 \cdot \text{scale}$ breaches the finite-width curvature stability envelope (`curvature_stability_violation`), causing divergence.
