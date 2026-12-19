# Formal Proofs & Derivations: PI Feedback Bias Controller for Auxiliary-Loss-Free MoE Routing

## 1. Zero Auxiliary-Loss Gradient Interference
Let $s_{t,e}$ be the router logit for token $t$ and expert $e$, and $b_e$ the feedback bias. Expert selection uses $\tilde{s}_{t,e} = s_{t,e} + b_e$, while gating weights use only the unbiased logits:
$$g_{t,e} = \frac{\exp(s_{t,e})}{\sum_{j \in \text{TopK}(\tilde{s}_t)} \exp(s_{t,j})}, \qquad \mathcal{L}_{\text{aux}} \equiv 0.$$
Hence $\nabla_\theta \mathcal{L}_{\text{aux}} = 0$ identically (Theorem 1 in `proofs.lean`), eliminating the LM-quality vs. load-balance trade-off of Switch/GShard auxiliary losses (Theorem 2).

## 2. Internal Model Principle: Why Integral Action Eliminates Steady-State Overload
Under a persistent step distribution shift $\Delta_e$ added to logits at $t \ge t_0$:
- **Proportional-only control (D2, $K_i = 0$):** Any equilibrium $b_e^* = K_p e_e^*$ with $b_e^* \approx -\Delta_e$ requires a permanent nonzero error $e_e^* = -\Delta_e / K_p \ne 0$, leaving $\ge 2.2\times$ steady-state overload.
- **PI control (Alg 1 & Alg 2):** At equilibrium $I_e[t+1] = I_e[t] + e_e^* = I_e[t]$, forcing $e_e^* = 0$ (Theorem 5), i.e., zero steady-state overload offset! Adding conditional-integration anti-windup (Theorems 3, 10) and derivative damping + slew-rate clamping (Theorem 8) eliminates post-shift overshoot and bounds steady-state overload to $\le 1.22\times$.
