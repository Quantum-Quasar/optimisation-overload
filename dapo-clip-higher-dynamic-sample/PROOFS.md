# Mathematical Proofs: `dapo-clip-higher-dynamic-sample/`

All 9 core theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Decoupled Clip-Higher Exploration Headroom
- **Theorem 1 (`decoupled_clip_expands_upward_room`)**: For $\varepsilon_{\text{high}} > \varepsilon_{\text{low}}$, $1 + \varepsilon_{\text{high}} > 1 + \varepsilon_{\text{low}}$, strictly expanding upward importance-ratio headroom while keeping the lower trust-region bound $1 - \varepsilon_{\text{low}}$ unchanged.
- **Theorem 2 (`exploration_token_unclipped_under_clip_higher`)**: At ratio $r = 1.25$ (e.g., low-probability reasoning token $p_{\text{old}} = 0.02 \to p_{\text{new}} = 0.025$), symmetric $\varepsilon = 0.20$ clips the gradient ($1.25 > 1.20$), whereas DAPO Clip-Higher ($\varepsilon_{\text{high}} = 0.28$) preserves the full gradient ($1.25 \le 1.28$).

## 2. Zero-Gradient-Group Degeneracy & Dynamic Sampling
- **Theorem 3 (`degenerate_constant_group_zero_advantage`)**: When all $G$ rollouts in a prompt group obtain identical reward $c \in \{0, 1\}$, group-centered advantages satisfy $G c - G c = 0$ identically, contributing zero policy gradient.
- **Theorem 4 (`dynamic_sampling_strictly_increases_active_density`)**: Filtering $z > 0$ degenerate groups out of $M$ sampled groups strictly raises the active batch density from $(M-z)/M$ to $1$.
- **Theorem 9 (`group_advantage_zero_sum_invariant`)**: For any reward vector $(r_1, \dots, r_G)$, $\sum_{i=1}^G (G r_i - \sum_j r_j) = 0$.

## 3. Token-Level Weighting & Soft-Overlong Lipschitz Continuity
- **Theorem 5 (`token_level_equal_weight_invariant`)**: Under token-level loss normalization $\frac{1}{\sum_i L_i}$, every token receives identical weight $1 / T_{\text{tot}}$ regardless of response length $L_i$.
- **Theorem 6 (`sample_level_weight_skew_exact`)**: Under sample-level $1/L_i$ normalization, a short rollout ($L_{\text{short}} = 128$) receives exact $8\times$ per-token weight compared to a long rollout ($L_{\text{long}} = 1024$).
- **Theorem 7 (`soft_overlong_penalty_bounded_monotone`)**: The scaled soft-overlong penalty $p(L) = \min(L_{\text{cache}}, \max(0, L - (L_{\max} - L_{\text{cache}})))$ is bounded in $[0, L_{\text{cache}}]$ and monotone non-decreasing in $L$.
- **Theorem 8 (`soft_overlong_lipschitz_vs_hard_cliff`)**: A 1-token increase in length changes the soft-overlong penalty by at most $1/L_{\text{cache}}$, strictly smaller than the hard truncation cliff jump of $1$ whenever $L_{\text{cache}} \ge 2$ (exact $256\times$ reduction at $L_{\text{cache}} = 256$).
