# Formal Mathematical Proofs: Online Curriculum Bandits Under Non-Stationary Learning Dynamics

Every core algebraic, structural, and invariance theorem below is machine-checked in pure **Lean 4.36.0 core** (`synthetic-data-curriculum-bandits/proofs.lean` — `Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms; verified via `/usr/bin/lean synthetic-data-curriculum-bandits/proofs.lean`).

---

## 1. Loss Decomposition & Additive-Noise Invariance (Theorems 1–3)

For each domain $k \in \{0, \dots, K-1\}$, model the evaluation loss at training round $t$ as
$$L_k(t) = E_k + R_k(t),$$
where $E_k \ge 0$ is the time-invariant **irreducible entropy** (Bayes floor) and $R_k(t) \ge 0$ is the **reducible excess loss**.

### Theorem 1 (`reducible_progress_noise_invariant`)
The 1-step loss decrease is identically invariant to arbitrary additive irreducible entropy $E_k$:
$$L_k(t-1) - L_k(t) = (E_k + R_k(t-1)) - (E_k + R_k(t)) = R_k(t-1) - R_k(t).$$

### Theorem 2 (`reducible_progress_window_invariant`)
Over any multi-step window $[0, n)$, cumulative loss progress telescopes identically to the reducible loss drop:
$$\sum_{t=0}^{n-1} \big((E_k + R_k(t)) - (E_k + R_k(t+1))\big) = R_k(0) - R_k(n).$$

### Theorem 3 (`noise_trap_raw_loss_dominance`)
Suppose an unlearnable distractor domain has high irreducible entropy $E_{\text{noise}} > E_{\text{learn}} + R_{\text{learn}}$ with $R_{\text{noise}} = 0$ ($\Delta R_{\text{noise}} = 0$), while a learnable domain makes positive reducible progress $\Delta R_{\text{learn}} > 0$. Then:
1. **Raw-loss selection fails strictly:** $L_{\text{noise}} = E_{\text{noise}} > E_{\text{learn}} + R_{\text{learn}} = L_{\text{learn}}$, so any raw-loss-maximizing bandit permanently traps compute on the unlearnable noise domain.
2. **Reducible-progress selection strictly dominates:**
   $$L_{\text{learn}}(t-1) - L_{\text{learn}}(t) = \Delta R_{\text{learn}} > 0 = L_{\text{noise}}(t-1) - L_{\text{noise}}(t).$$

---

## 2. Simplex-Conserving Anti-Forgetting Floor & Adaptive Floor Savings (Theorems 4–7)

Let $q \in \Delta_K$ be the unfloored bandit allocation ($\sum_{k=0}^{K-1} q_k = 1$, $q_k \ge 0$).

### Theorem 4 (`floored_simplex_sum_conservation`)
For any uniform floor $p_{\min} \ge 0$ satisfying $K p_{\min} \le 1$, the affine-floored mixture
$$p_k = p_{\min} + (1 - K p_{\min}) q_k$$
strictly conserves total probability mass: $\sum_{k=0}^{K-1} p_k = K p_{\min} + (1 - K p_{\min}) \cdot 1 = 1$.
*(Formalized in exact scaled integer arithmetic: $\sum_{k=0}^{K-1} (f S + (S - K f) q_k) = S^2$ when $\sum_k q_k = S$.)*

### Theorem 5 (`floored_simplex_lower_bound`)
Under $K p_{\min} \le 1$ and $q_k \ge 0$, every arm satisfies $p_k \ge p_{\min}$. Consequently, choosing $p_{\min} \ge p_{\text{crit}}$ guarantees $p_k \ge p_{\text{crit}}$ for all $k$ and all $t$.

### Theorem 6 (`adaptive_floor_budget_savings`)
In `Progress-D-UCB-AdaptiveFloor`, only the $M < K$ domains whose cumulative realized progress $C_k(t) \ge \tau_{\text{learned}}$ receive the anti-forgetting floor $p_{\min}$, while the remaining $K - M$ unlearned/noise domains receive a small exploration probe $p_{\text{probe}} < p_{\min}$. The adaptive floor strictly reduces floor overhead relative to the uniform floor $K p_{\min}$ by the exact surplus:
$$K p_{\min} - \big(M p_{\min} + (K - M) p_{\text{probe}}\big) = (K - M)(p_{\min} - p_{\text{probe}}) > 0.$$
For $K=6$, $M=5$ learnable domains + $1$ distractor, $p_{\min} = 0.045$, $p_{\text{probe}} = 0.004$, this frees `4.1%` of total training FLOPs from being wasted on the unlearnable noise domain.

### Theorem 7 (`forgetting_zero_above_floor` & `forgetting_positive_at_zero`)
Under piecewise replay-threshold forgetting drift
$$\Delta R_k^{\text{forget}} = \begin{cases} 0 & \text{if } p_k \ge p_{\text{crit}}, \\ \lambda_k \left(1 - \frac{p_k}{p_{\text{crit}}}\right)^2 (R_{k,0} - R_k) & \text{if } p_k < p_{\text{crit}}, \end{cases}$$
maintaining $p_k \ge p_{\text{crit}}$ yields **identically zero** forgetting ($\Delta R_k^{\text{forget}} = 0$), whereas an unfloored bandit ($p_{\min} = 0$) driving a mastered domain ($R_k < R_{k,0}$) to $p_k = 0$ incurs strictly positive forgetting $\lambda_k (R_{k,0} - R_k) > 0$ at every step.

---

## 3. Discounted Non-Stationary Memory, Stationary Inertia & Dynamic Regret (Theorems 8–10)

### Theorem 8 (`discounted_geom_sum_identity` & `discounted_effective_window_bound`)
For geometric discount factor $\gamma = a / b \in (0, 1)$ ($0 < a < b$), the finite geometric sum satisfies the exact telescoping identity:
$$(b - a) \sum_{j=0}^{n-1} a^j b^{n-1-j} + a^n = b^n \iff \sum_{j=0}^{n-1} \gamma^j = \frac{1 - \gamma^n}{1 - \gamma} < \frac{1}{1 - \gamma} \quad \forall n \ge 1.$$
Thus `LearnProgress-EXP3-Floor` and `Progress-D-UCB-AdaptiveFloor` bound their effective reward memory to $W_{\text{eff}}(\gamma) = \frac{1}{1 - \gamma}$ rounds regardless of total training length $T$.

#### Dynamic Regret Corollary (Non-Stationary EXP3 with $S$ Phase Shifts)
Partitioning horizon $T$ into $S$ piecewise-stationary phases with bounded normalized progress rewards $\tilde{r}_k(t) \in [0, 1]$ and uniform exploration/anti-forgetting floor $p_{\min}$:
- The floor contributes at most $K p_{\min} T$ exploration cost (which is necessary for zero-forgetting replay).
- On the remaining $(1 - K p_{\min})$ active budget, discounted EXP3 with discount $\gamma = 1 - \sqrt{\frac{S \ln K}{K T}}$ and step size $\eta = \sqrt{\frac{(1 - \gamma) \ln K}{K}}$ balances stale-phase bias $O\!\left(\frac{S}{1-\gamma}\right)$ against per-window variance $O\!\left(T \sqrt{(1-\gamma) K \ln K}\right)$, yielding dynamic tracking regret
  $$\mathcal{R}_{\text{dyn}}(T, S) = O\!\left(\sqrt{K T S \ln K}\right)$$
  (sublinear $o(T)$ whenever $S = o(T)$). For $K = 6, T = 450, S = 3$, $\gamma^* = 1 - \sqrt{\frac{3 \ln 6}{2700}} \approx 0.955$.

### Theorem 9 (`stationary_inertia_switch_lag`)
Conversely, with zero discount ($\gamma = 1$, standard stationary EXP3), if an early domain accumulates cumulative score $C_{\text{early}}$ before saturating (progress $0$ thereafter) and a newly unlocked late-stage domain earns per-step progress $r_{\text{late}} > 0$, then for every post-shift step $t \le C_{\text{early}} / r_{\text{late}}$:
$$\sum_{\tau=0}^{t-1} r_{\text{late}} = t \cdot r_{\text{late}} \le C_{\text{early}}.$$
Thus the stationary bandit cannot even overtake the saturated early domain until at least $\lceil C_{\text{early}} / r_{\text{late}} \rceil$ steps after the phase shift — producing the `180`-step adaptation deadlock observed in Benchmark B.

### Theorem 10 (`dynamic_curriculum_dominates_static_two_phase`)
In a 2-phase curriculum ($T$ steps per phase) with orthogonal phase rewards $(r, 0)$ in Phase 1 and $(0, r)$ in Phase 2, **every** fixed static mixture $(w, 1-w)$ earns total reward
$$J_{\text{static}}(w) = T w r + T (1 - w) r = T r,$$
independent of $w$, whereas a phase-tracking dynamic curriculum earns $J_{\text{dynamic}} = 2 T r$ — an exact **$2\times$ strict dominance** over the hindsight-optimal static mixture (generalizing to exact $M\times$ dominance across $M$ orthogonal training phases).

---

## 4. Synthetic-Data Real-Anchor Non-Collapsing Floor (Theorem 11)

### Theorem 11 (`real_anchor_variance_floor_invariant`)
When curriculum batches draw synthetic samples subject to per-generation variance contraction $\rho = a/b \in (0, 1)$ while maintaining a fixed real-data anchor fraction $\alpha = c/d \in (0, 1)$, the variance recursion $V_{t+1} = \alpha V_0 + (1 - \alpha)\rho V_t$ preserves the exact non-collapsing lower bound
$$V^* = \frac{\alpha V_0}{1 - (1 - \alpha)\rho} > 0:$$
if $V_t \ge V^*$, then $V_{t+1} \ge V^*$ inductively for all generations $t \ge 0$. For $\rho = 0.891, \alpha = 0.25, V_0 = 1.0$, $V^* = 0.7536$ (vs. unanchored $\rho^{20} = 0.0994$ collapse at $g = 20$).
