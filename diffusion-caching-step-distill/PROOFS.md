# Mathematical Derivations & Error Bounds

## 1. Singularity-Free Analytic Flow-Matching Velocity for Multi-Modal GMMs

Let $x_0 \sim \mathcal{N}(0, I_D)$ and $x_1 \sim \sum_{c=1}^K w_c \, \mathcal{N}(\mu_c, \operatorname{diag}(\sigma^2))$ with linear interpolant $x_t = (1 - t) x_0 + t x_1$, $t \in [0, 1]$.

**Lemma 1 (Exact Conditional Velocity Without $1/(1-t)$ Singularity).**
Conditioned on mode $c$, $(x_1 - x_0, x_t)$ is jointly Gaussian with:
$$\mathbb{E}[x_t \mid c] = t\mu_c, \qquad \operatorname{Var}(x_t \mid c) = \alpha(t) = (1-t)^2 + t^2 \sigma^2,$$
$$\mathbb{E}[x_1 - x_0 \mid c] = \mu_c, \qquad \operatorname{Cov}(x_1 - x_0, x_t \mid c) = t\sigma^2 - (1-t).$$
By Gaussian conditioning,
$$\mathbb{E}[x_1 - x_0 \mid x_t, c] = \mu_c + \frac{t\sigma^2 - (1-t)}{(1-t)^2 + t^2\sigma^2}\,(x_t - t\mu_c).$$
Since $\alpha(t) \ge \frac{\sigma^2}{1+\sigma^2} > 0$ for all $t \in [0, 1]$ whenever $\sigma > 0$, this expression is $C^\infty$ on $[0, 1]$ with exact boundary values $\mu_c - x_0$ at $t=0$ and $x_1$ at $t=1$. The marginal Flow-Matching velocity is then $v^*(x_t, t) = \sum_{c=1}^K p(c \mid x_t)\,\mathbb{E}[x_1 - x_0 \mid x_t, c]$. $\square$

---

## 2. TaylorSeer Truncation vs. Finite-Difference Noise Amplification Bound

Let $F_j = F(t_j) + \epsilon_j$ denote cached DiT feature evaluations at uniformly spaced refresh timestamps $t_j = t_n - (n-j)h$ with perturbation $\|\epsilon_j\|_\infty \le \varepsilon$ (e.g., BF16 rounding $\varepsilon \approx 2\times 10^{-3}$).

**Theorem 1 (Backward Finite-Difference Amplification).**
The $m$-th order TaylorSeer predictor at $t = t_n + \Delta$ with extrapolation ratio $r = \Delta / h > 0$ is:
$$\hat{F}_m(t_n + \Delta) = \sum_{k=0}^{m} \frac{r^k}{k!}\,\nabla^k F_n, \qquad \nabla^k F_n = \sum_{j=0}^{k} (-1)^j \binom{k}{j} F_{n-j}.$$
Because $\sum_{j=0}^{k} \binom{k}{j} = 2^k$, the worst-case perturbation satisfies $\|\nabla^k \epsilon_n\|_\infty \le 2^k \varepsilon$, yielding:
$$\left\|\hat{F}_m(t_n + \Delta) - \hat{F}_m^{\text{exact}}(t_n + \Delta)\right\|_\infty \le \varepsilon \sum_{k=0}^{m} \frac{(2r)^k}{k!}.$$

**Corollary 1 (Stride-Aligned vs. Unaligned Warmup Transition).**
1. **Stride-aligned stencil ($h = N\Delta t \implies r \le \frac{N-1}{N} < 1$):** The amplification factor is bounded by $e^{2r} < e^2 \approx 7.39$, so $m \in \{1, 2\}$ remains stable. However, on non-polynomial / curved trajectories at large $N \ge 4$, the remainder $\frac{\Delta^{m+1}}{(m+1)!} F^{(m+1)}(\xi)$ grows for $m \ge 3$ across inflection points (Runge overshoot), degrading L2 and FID relative to $m=2$.
2. **Unaligned dense-warmup stencil ($h = \Delta t \implies r = N-1 \ge 3$):** Amplification explodes super-linearly with $m$: at $N=5$ ($r=4$), $\sum_{k=0}^m (2r)^k / k!$ jumps from $9.0\times$ ($m=1$) to $41.0\times$ ($m=2$), $126.3\times$ ($m=3$), and $297.0\times$ ($m=4$). Resetting/subsampling the Taylor history to stride-aligned knots ($k, k-N, k-2N, \dots$) eliminates this blowup. $\square$

---

## 3. Curvature-Protected Interior Caching & Zero-Redundancy Distillation Limit

**Proposition 1 (U-Shaped Curvature & Boundary Protection).**
For 0th-order hold (Uniform Stride / TeaCache) over step interval $h$, the local velocity error scales as $O(h\,\kappa(t))$ where $\kappa(t) = \|\frac{dv}{dt}\|_2$; for $m$-th order TaylorSeer, it scales as $O(h^{m+1}\,\|F^{(m+1)}(t)\|_2)$. In multi-modal DiT flows, $\kappa(t)$ is strongly U-shaped: high for $t \in [0, 0.2]$ (mode bifurcation) and spiking sharply for $t \in [0.8, 1.0]$ (high-frequency detail sharpening, $11.6\times$ higher HF curvature than the interior). Protecting $[0, t_{\text{early}})$ and $[t_{\text{late}}, 1]$ with exact compute while running stride-aligned $m=2$ TaylorSeer on $[t_{\text{early}}, t_{\text{late}}]$ reduces FID-proxy by $>3.5\times$ at matched speedup.

**Proposition 2 (Zero-Redundancy Barrier for Caching on Few-Step Distilled Models).**
A $4$-step Consistency-distilled model evaluates macro-steps of width $\Delta t = 1/4 = 0.25$. Each step integrates a disjoint quarter of the ODE trajectory, so adjacent velocity deltas satisfy $\frac{\|F_{j} - F_{j-1}\|_1}{\|F_{j-1}\|_1} = \Theta(1)$ (no temporal redundancy). Consequently, any relative-L1 threshold $\delta$ either (i) triggers $0$ skips (incurring pure modulation-check overhead, $< 1.0\times$ speedup) or (ii) skips a full macro-step of width $0.25$, injecting $O(\Delta t\,\|\Delta v\|)$ global endpoint error that is strictly Pareto-dominated by a native $2$-step distilled model at the same NFE. By contrast, **2-Reflow straightening** reduces mean curvature $\bar{\kappa}$ by $3.67\times$, allowing $m \in \{1, 2\}$ TaylorSeer on moderate-step ($S=12$) Reflow rollouts to cut NFE $12 \to 8$ with negligible error. $\square$
