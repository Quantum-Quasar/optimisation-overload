# Mathematical Proofs: `synthetic-curriculum-difficulty-irt/`

All 9 core theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Peak of 2PL IRT Fisher Information
Under 2PL IRT, $P(\text{correct} \mid \theta, a, b) = \sigma(a(\theta - b))$ and $I(\theta; a, b) = a^2 p(1-p)$.
- **Theorem 1 (`bernoulli_variance_max_at_half`)**: For any rational $p = k/d$, $4 k(d-k) = d^2 - (d - 2k)^2 \le d^2$, proving $p(1-p) \le 1/4$ with equality at $p = 1/2$ ($b = \theta$).
- **Theorem 2 (`bernoulli_variance_strict_drop_off_center`)**: Whenever $d - 2k \ne 0$ ($b \ne \theta$), $4 k(d-k) < d^2$ strictly.
- **Theorem 3 (`fisher_info_monotone_in_discrimination`)**: For fixed variance $v > 0$, higher discrimination $a_2 > a_1$ strictly increases Fisher information $a_2^2 v > a_1^2 v$.

## 2. Falsification of Static Uniform (F1) & Hardest-Only (F2) Curricula
- **Theorem 4 (`fisher_info_collapse_hardest_only_f2`)**: When $p \le 1/20$ ($b \gg \theta$), $p(1-p) \le 19/400$, strictly $>5\times$ below the peak $100/400$ ($5 \cdot 19 < 100$).
- **Theorem 5 (`uniform_curriculum_waste_bound_f1`)**: When only $W < R$ difficulty bins fall in the informative window, uniform sampling wastes strictly positive fraction $(R-W)/R$ of synthesis FLOPs.

## 3. FLOP-Efficiency Dominance & Cramér-Rao Variance Floor
- **Theorem 6 (`flop_efficiency_ratio_dominance`)**: If item 1 has $I_1 \ge I_2 > 0$ and strictly lower FLOP cost $C_1 < C_2$, then $I_1 / C_1 > I_2 / C_2$ ($I_1 C_2 > I_2 C_1$).
- **Theorem 7 (`cramer_rao_variance_decreases_with_info`)**: Higher cumulative Fisher information $I_{\text{adapt}} > I_{\text{unif}}$ strictly lowers the Cramér-Rao estimation variance bound.
- **Theorem 8 (`additive_fisher_information_monotone`)**: Every informative item ($I_{\text{new}} > 0$) strictly increases cumulative Fisher information.
- **Theorem 9 (`matched_difficulty_dominates_off_center_same_cost`)**: At equal FLOP cost $C > 0$, matched difficulty strictly dominates any off-center difficulty in Fisher info per FLOP.
