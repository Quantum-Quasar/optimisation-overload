# Mathematical Proofs: Loss-Free Bias-Updated & Sinkhorn-Knopp Optimal-Transport MoE Routing

All 10 core algebraic, conservation, and invariance theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `proofs.lean`.

## 1. Zero-Drop Slot Conservation & Pigeonhole Overflow Bound
Let $N$ be the token count, $k$ the experts per token, $E$ the number of experts, and $C$ the per-expert capacity.
- **Theorem 1 (`zero_drop_conservation`)**: With `dropped = 0`, routed slots equal $N k$.
- **Theorem 2 (`perfect_balance_load_identity`)**: When every expert carries $C = N k / E$, total routed mass is $E C = N k$.
- **Theorem 3 (`pigeonhole_overload_lower_bound`)**: If $E \cdot \text{cap} < N k$, at least $N k - E \cdot \text{cap} \ge 1$ token-slots must be dropped regardless of the routing heuristic.
- **Theorem 8 (`capacity_factor_zero_slack_at_one`)**: At capacity factor $C_f = 1$, overflow slack is $(C_f - 1) \bar{c} = 0$, so any Zipfian logit skew immediately triggers token drops (F1).

## 2. Loss-Free Bias Routing & Zero Gradient Interference
In `LossFreeBiasPIDRouter`, routing top-$k$ selection uses biased scores $s_{ij} + b_j$, while expert output mixing weights use unperturbed $w_{ij} = \sigma(s_{ij})$ with $\alpha_{\text{aux}} = 0$.
- **Theorem 4 (`bias_shift_invariance_margin`)**: Subtracting $\bar{b} = \frac{1}{E}\sum_j b_j$ preserves exact pairwise score margins:
  $$(s_{ia} + (b_a + c)) - (s_{ib} + (b_b + c)) = (s_{ia} + b_a) - (s_{ib} + b_b).$$
- **Theorem 5 (`zero_aux_gradient_interference`)**: With $\alpha = 0$, total router gradient is $g_{\text{task}} + 0 \cdot g_{\text{aux}} = g_{\text{task}}$.
- **Theorem 6 (`aux_loss_gradient_distortion`)**: Conversely, any auxiliary loss with $\alpha \ge 1, g_{\text{aux}} \ge 1$ strictly perturbs task gradients (F2).

## 3. Log-Domain Sinkhorn-Knopp Optimal Transport
Entropic OT solves $\max_{P \in \mathcal{U}(k \mathbf{1}_N, \bar{c} \mathbf{1}_E)} \langle P, S \rangle - \tau H(P)$ via log-domain dual potentials $(u, v)$:
$$u \leftarrow \log k - \operatorname{LSE}_j\left(\frac{S_{ij}}{\tau} + v_j\right), \quad v \leftarrow \log \bar{c} - \operatorname{LSE}_i\left(\frac{S_{ij}}{\tau} + u_i\right).$$
- **Theorem 7 (`birkhoff_doubly_stochastic_total_mass`)**: Row totals $N k$ match column totals $E \bar{c}$ on the transportation polytope.
- **Theorem 10 (`sinkhorn_dual_shift_invariance`)**: Gauge-fixing $(u + c, v - c)$ leaves $S/\tau + u + v$ identically invariant while preventing numerical drift across iterations, eliminating the IEEE-754 overflow of linear-domain Sinkhorn (F3).
- **Theorem 9 (`imbalance_straggler_latency_bound`)**: Under expert parallelism, step latency is bounded below by the max-loaded straggler expert; an imbalance ratio $r \ge 2$ strictly degrades step latency ($r \bar{c} > \bar{c}$).
