# Graveyard — Rejected & Failed Diffusion PF-ODE Sampling Designs

Each entry documents a concrete failure mode quantified against **Karras EDM Heun 2nd-Order (`rho = 7`)** and **Richardson-Extrapolated Heun** on our 16D nonlinear 2-mode Gaussian-Mixture EDM PF-ODE (`sigma: 80.0 → 0.002`).

---

## 1. `[NOT PROMISING]` Naive 1st-Order Euler PF-ODE Sampling (`O(h)` Curvature Drift)

- **Design:** Integrate `dx/dsigma = (x - D_theta(x; sigma)) / sigma` with 1st-order forward Euler (`x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * d_i`).
- **Why it fails:** Euler assumes the drift is constant across each interval, accumulating `O(h^2)` local curvature drift per step (formally proved in `proofs.lean`: `euler_curvature_drift_exact`) and `O(h)` global error. Halving error requires **doubling** NFEs linearly.
- **Quantitative `breaks_at` threshold:** Breaks whenever high trajectory fidelity (`< 1e-4`) is required for distillation targets or faithful inversion:
  - At `N = 128` steps, Euler still suffers **`3.556e-02`** error vs Richardson-Heun's **`4.846e-06`** (**`7,338×`** worse accuracy!).
  - To reach `< 1e-4` trajectory error, Euler requires **`45,945` NFEs** vs **`958` NFEs** for EDM Heun (**`47.96×`** fewer) and **`288` NFEs** for Richardson-Heun (**`159.53×`** fewer!).

---

## 2. `[NOT PROMISING]` Linear `sigma`-Schedule (`rho = 1`) Near `sigma_min`

- **Design:** Space noise levels linearly (`sigma_i = sigma_max + (i / N) * (sigma_min - sigma_max)`, i.e., `rho = 1`) instead of Karras et al.'s `rho = 7` schedule.
- **Why it fails:** In diffusion PF-ODEs, curvature `|d^2 x / dsigma^2|` concentrates sharply near small `sigma` (where modes split and fine details form). A linear grid wastes 95% of steps in the nearly straight high-noise regime (`sigma ∈ [10, 80]`) and takes a gigantic last step across the entire high-curvature low-noise manifold (`sigma: 2.5 → 0.002`).
- **Quantitative `breaks_at` threshold:** Breaks whenever `sigma_max / sigma_min >> 100` (here `80 / 0.002 = 40,000`). At equal budget (`N = 32` Heun steps), linear `rho = 1` suffers **`2.429`** trajectory error vs **`2.416e-02`** for EDM `rho = 7` — a **`100.6×`** accuracy collapse!

---

## 3. `[NOT PROMISING]` Naive `2N`-NFE Heun Without Final-Step Euler Downgrade at `sigma = 0`

- **Design:** Apply Heun's 2nd-order corrector unconditionally on all `N` intervals including the terminal step `sigma_{N-1} → sigma_N = 0`.
- **Why it fails:** Evaluating the denoiser drift `d_next = (x - D_theta(x; sigma)) / sigma` at `sigma_N = 0` either triggers a `0 / 0` numerical singularity (for score/denoiser networks parameterized by `1/sigma`) or wastes a full neural network evaluation (`NFE`) on an endpoint that is already clean data.
- **Quantitative `breaks_at` threshold:** Breaks on every sampling run terminating at `sigma = 0` (formally proved in `proofs.lean`: `edm_heun_final_euler_saves_nfe`, `2N - 1 < 2N`). For low-NFE distillation (`N = 4..8`), wasting 1 extra NFE inflates latency by `6.7%–14.3%` with zero quality benefit and risks `NaN` division by zero.
