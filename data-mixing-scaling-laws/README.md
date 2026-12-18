# Data-Mixing Scaling Laws, Data-Constrained Compute, & Synthetic Collapse (`data-mixing-scaling-laws/`)

Exact mathematical solvers and deterministic empirical simulators for Section 4.7 (*Data, Learning, and Distillation*) of the AI Compute Optimization Audit.

## Modules

- **`data_constrained.py`**:
  - Muennighoff et al. (2023) effective-token decay $D'(U_D, R_D) = U_D[1 + R_D^*(1 - e^{-R_D/R_D^*})]$ and effective-parameter decay $N'(N, U_N)$ across $E_{\text{ep}} \in \{1..16\}$ epochs ($R_D = E_{\text{ep}} - 1$).
  - Exact constrained parameter-epoch trade-off solver $\min_{6ND=C} L(N, D, U_D)$ with KKT optimality verification ($|\partial L / \partial \ln D| < 4 \times 10^{-9}$).
  - Exact marginal and total quality-vs-quantity crossover theorems:
    $$E_{\text{marg}}^*(q) = 1 + R_D^* \ln(1/q)$$
    deriving when repeating high-quality data beats adding fresh noisy tokens of effective quality $q \in (0, 1)$, plus closed-form optimal hybrid split.
- **`domain_mixing.py`**:
  - 6-domain heterogeneous scaling landscape (`Code`, `Math`, `Wikipedia`, `Books`, `Web-Filtered`, `Noisy-Scrape`) with distinct irreducible entropies $E_k$, scaling exponents $(\alpha_k, \beta_k)$, and cross-domain transfer matrix $T_{kj}$.
  - Implements **Uniform**, **Proportional**, **DoReMi Group-DRO** (calibrated reference vs. raw-loss and miscalibrated-reference stress tests), **RegMix** (Dirichlet proxy sampling + log-quadratic Ridge surrogate + top-$k$/SLSQP optimization), and **Oracle** target-scale optimum.
  - Tests $10\times$ (`100M/2B -> 1B/20B`) and $100\times$ (`100M/2B -> 10B/200B`) proxy-to-target transfer under both smooth scaling and an **emergent Math phase transition** ($N_{\text{crit}} = 1.5\text{B}$).
- **`model_collapse.py`**:
  - 20-generation analytical + Monte Carlo simulators comparing **(a) Replacement** (pure synthetic), **(b) Accumulation** (real + all prior synthetic, verifying Gerstgrasser et al.'s exact Basel bound $\text{Var}(\hat{\mu}_g) \le \frac{\pi^2}{6}\frac{\sigma_0^2}{n}$), **(c) Fixed Real-Fraction Anchor** ($\sigma_\infty^2 = \frac{\alpha_{\text{real}}}{1 - (1-\alpha_{\text{real}})\rho}\sigma_0^2$), and **(d) Verifier-Filtered Rejection Sampling** (Bayes precision threshold, continuous truncated-Gaussian contraction $\gamma(c) = 1 - \frac{2c\phi(c)}{2\Phi(c)-1}$, and asymmetric tail-recall extinction $\pi_g = \frac{\pi_0 (r_{\text{tail}}/r_{\text{head}})^g}{\pi_0 (r_{\text{tail}}/r_{\text{head}})^g + 1 - \pi_0}$).
- **`run_benchmarks.py`**: Prints full deterministic benchmark tables for all three tracks.
- **`verify.py`**: 11 deterministic pytest assertions (`< 1s`).

## Quick Reproduction

```bash
python3 -m pytest -q verify.py
python3 run_benchmarks.py
```

See `knowledge/ledgers/data-mixing-scaling-laws.md` for full pathway verdicts, reusable verified primitives, and structured graveyard failure reports.
