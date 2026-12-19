# Graveyard: Failed & Naive Diffusion ODE Sampling Schemes

This ledger documents naive discretization, time-spacing, and guidance-parameterization approaches that fail or waste orders of magnitude in NFEs compared to **DPM-Solver++(2M)** in log-SNR coordinates.

---

### 1. `[NOT PROMISING]` Naive Euler PF-ODE Discretization (`dx/dt = f(t) x - (f(t)/sigma_t) eps`)
- **Idea:** Apply standard forward Euler directly to the full probability-flow ODE $dx/dt = f(t) x + g(t) \epsilon_\theta(x, t)$ without separating the linear drift $f(t) x$.
- **Why It Breaks:**
  - **Destroys exact linear drift:** Even on a trivial constant-data / Dirac score field ($\tau = 0$), Euler incurs an $O(h)$ defect $a^2$ per step (Lean 4 Theorem 3: `euler_vs_exact_linear_drift_defect`), yielding `2.198e-01` error at 10 steps where 1-step DPM-Solver-1 achieves **`6.11e-14`** (machine-precision zero error!).
  - **First-order $O(h)$ convergence wall:** Empirical global slope is `0.91` (vs `2.23` for DPM-Solver++(2M)), forcing **1000 NFEs** just to reach `1.745e-03` error — a tolerance DPM-Solver++(2M) beats in **20 NFEs** (`1.278e-03`, **$50\times$ NFE collapse**).
- **`breaks_at`:** Any low-NFE sampling budget ($\le 50$ NFEs), or any stiff VP schedule where $|f(t)\,\Delta t| = \frac{1}{2}\beta(t)|\Delta t| \ge 0.5$ (explicit Euler stability boundary at $|1 + f(t)\Delta t| \ge 1$).

---

### 2. `[NOT PROMISING]` Uniform Time-Grid ($t$-Spacing) vs Uniform Log-SNR ($\lambda$-Spacing)
- **Idea:** Partition reverse-time sampling uniformly in $t \in [T, \epsilon]$ instead of uniformly in log-SNR $\lambda_t = \log(\alpha_t / \sigma_t)$.
- **Why It Breaks:**
  - Under a linear-$\beta$ VP schedule ($\beta_0 = 0.1, \beta_1 = 20$), $\frac{d\lambda}{dt} = \frac{f(t)}{\sigma_t^2}$ varies by orders of magnitude across $[10^{-3}, 1.0]$.
  - Uniform $t$-spacing wastes $>60\%$ of NFEs in the high-noise regime ($t \in [0.5, 1.0]$, where $\alpha_t \ll \sigma_t$ and the score is nearly pure Gaussian) while starving the critical semantic/detail transition near $t \to 0$ (where $\sigma_t \to 0$ and $\lambda_t$ changes rapidly).
- **`breaks_at`:** Any schedule with large dynamic SNR range ($\lambda_{\max} - \lambda_{\min} > 8$) at low NFE counts ($\le 25$ NFEs). Uniform $\lambda$-spacing guarantees constant log-SNR step size $h_i = \lambda_{t_i} - \lambda_{t_{i-1}} > 0$ (Lean 4 Theorems 7–9).

---

### 3. `[NOT PROMISING]` Noise-Prediction High-Order Solvers Without Thresholding at Large Classifier-Free Guidance (CFG) Scales
- **Idea:** Use high-order multistep solvers directly in $\epsilon_\theta$-prediction space at large CFG guidance scales ($w \ge 7.5$) without switching to data-prediction $x_\theta$ parameterization (DPM-Solver++).
- **Why It Breaks:**
  - At high CFG scales, the guided noise prediction $\tilde{\epsilon}_\theta = (1 - w)\epsilon_\theta(\varnothing) + w\epsilon_\theta(c)$ amplifies out-of-distribution norm spikes, making the $\epsilon_\theta(\lambda)$ trajectory wildly non-smooth and pushing extrapolated multistep states outside the bounded data domain $[-1, 1]^d$.
  - Data-prediction parameterization $x_\theta = (x - \sigma_t \epsilon_\theta)/\alpha_t$ (DPM-Solver++) allows direct dynamic thresholding/clipping of $x_\theta$ onto the valid data manifold while remaining algebraically identical to noise prediction at 1st order (Lean 4 Theorem 6: `dpm_solver1_data_noise_equiv`).
- **`breaks_at`:** Guided diffusion sampling with CFG scale $w \ge 7.5$ and multistep order $\ge 2$ without data-prediction thresholding (causes color saturation / divergence artifacts, documented in Lu et al. 2022, DPM-Solver++).

---

### 4. `[NOT PROMISING]` Single-Step Midpoint DPM-Solver++(2S) vs Multistep DPM-Solver++(2M) at Fixed NFE Budget
- **Idea:** Use single-step midpoint 2nd-order exponential integration (`2S`, 2 NFEs/step) instead of multistep (`2M`, 1 NFE/step) when NFE budget is tight ($10$–$20$ NFEs).
- **Why It Breaks:** At an equal 20-NFE budget, `2S` can only take 10 coarse steps ($2\times$ larger $h$, hence $4\times$ larger $O(h^2)$ truncation error!), whereas `2M` reuses the previous step's $x_\theta$ evaluation to take 20 full 2nd-order steps (Lean 4 Theorem 14: `multistep_2m_halves_nfe_vs_singlestep_2s`; verified empirically in `test_dpm_solver_2m_beats_2s_at_equal_nfe_budget`).
- **`breaks_at`:** Any fixed NFE budget $B \le 40$ on smooth score trajectories.
