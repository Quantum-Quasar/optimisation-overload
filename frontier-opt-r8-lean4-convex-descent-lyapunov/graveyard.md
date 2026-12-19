# Graveyard: Rejected Optimization Assumptions & Failure Traps

All failure modes below are formally proved in `proofs.lean` and deterministically verified in `sim.py` / `test_convex_lyapunov.py`.

---

## 1. `Overshoot-StepSize` ($\eta > 2 / L$)
- **Trap:** Choosing a step size even slightly above the smoothness stability threshold $\eta = 2 / L$ (e.g. $\eta = 2.05 / L$).
- **Failure Mode:** Formally proved in `smooth_overshoot_instability` (`proofs.lean`): the $L$-smooth quadratic upper bound strictly *exceeds* $f(x_k)$, flipping the eigenvalue contraction factor $|1 - \eta L| > 1$ into exponential divergence.
- **Quantitative Breakdown (`test_step_size_overshoot_diverges_above_2_over_L`):** At $\eta = 2.05 / 100$, the convex quadratic objective explodes by **`> 10×`** within 80 steps.

## 2. `Naive-Monotone-Objective-Requirement-for-AGM` (Checking $f(x_{k+1}) \le f(x_k)$ Instead of Lyapunov Energy $E_k$)
- **Trap:** Attempting to prove or monitor Nesterov Accelerated Gradient (AGM) convergence by asserting monotone objective decrease $f(x_{k+1}) \le f(x_k)$ at every step.
- **Failure Mode:** Nesterov momentum deliberately overshoots along high-curvature directions to accelerate along low-curvature valleys (`nesterov_non_monotone_objective_witness` in `proofs.lean`).
- **Quantitative Breakdown (`sim.py`):** On `ConvexQuad(k=100)` over 200 steps, `Nesterov-AGM` has **`60` non-monotone objective steps** where $f(x_{k+1}) > f(x_k)$, yet its exact discrete Lyapunov energy $E_k = A_k(f(x_k) - f^*) + \frac{L}{2}\|z_k - x^*\|^2$ has **`0` violations** (`max_delta = -1.98e-02 < 0`) and achieves **`560×` lower final gap than GD** (`5.59e-05` vs `3.13e-02`).

## 3. `Conflating-PL-With-Strong-Convexity`
- **Trap:** Assuming linear convergence $O(\log(1/\epsilon))$ requires global strong convexity ($\nabla^2 f(x) \succeq \mu I$).
- **Failure Mode:** Strong convexity is strictly stronger than necessary: Polyak-Lojasiewicz ($\frac{1}{2}\|\nabla f(x)\|^2 \ge \mu (f(x) - f^*)$) suffices for exact geometric linear contraction (`pl_one_step_contraction` and `pl_k_step_geometric_decay` in `proofs.lean`) even on **strictly non-convex** landscapes!
- **Quantitative Breakdown (`sim.py`):** On `NonConvex-PL(d=32)` ($f(x) = \sum_i (\frac{a_i}{2} x_i^2 + \sin^2 x_i)$, where $f''(\pi/2) = 1.6 - 2.0 = -0.4 < 0$ is strictly non-convex), `PL-GD` converges linearly to **`7.80e-105`** in 200 steps with **`0` contraction violations**.

## 4. `First-Order-GD-At-Strict-Saddle` (Ignoring Negative Curvature)
- **Trap:** Relying on pure first-order GD $x_{k+1} = x_k - \eta \nabla f(x_k)$ near a strict saddle point where $\nabla f = 0$ and $\lambda_{\min}(\nabla^2 f) < 0$.
- **Failure Mode:** First-order GD stalls indefinitely at $f_{\text{saddle}} = 0.0$, whereas a negative-curvature step along $v$ with $v^T H v = -\gamma < 0$ strictly decreases $f$ (`negative_curvature_saddle_escape` in `proofs.lean`, `decrease = 0.109375` in `sim.py`).
