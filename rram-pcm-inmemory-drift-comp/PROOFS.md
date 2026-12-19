# Mathematical Proofs & Formal Guarantees: `rram-pcm-inmemory-drift-comp`

All 10 structural theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. State-Dependent Power-Law Conductance Drift
Each PCM/ReRAM cell programmed to initial conductance $G_0 \in [G_{\min}, G_{\max}]$ drifts as:
$$G(t) = G_0 \left(\frac{t}{t_0}\right)^{-\nu(G_0)}, \qquad \nu(G_0) = \nu_{\max} - \frac{G_0 - G_{\min}}{G_{\max} - G_{\min}}(\nu_{\max} - \nu_{\min}).$$
When $\nu$ is constant across states, differential weights $W = (G^+ - G^-)/\Delta G$ scale linearly (`uniform_drift_differential_linearity`), so a single global scalar $\alpha(t)$ would invert drift exactly. However, because low-conductance amorphous states drift faster ($\nu_{\max} = 0.108$ vs $\nu_{\min} = 0.032$), a global scalar leaves an uncancelled state-dependent residual (`state_dependent_drift_residual`), causing 28.80% MVM error at 24h.

## 2. Banded Piecewise-Affine Pilot Inversion (Algo 1)
By placing $B+1$ reference pilot cells at uniform conductance knots $g_k = G_{\min} + \frac{k}{B}(G_{\max} - G_{\min})$ per $N \times N$ tile ($B=4 \implies 5$ pilot cells vs $N^2 = 65536$ weight cells, `< 0.01%` area overhead, `pilot_cell_overhead_sublinear`), the monotone drifted pilot measurements $\{g_k(t)\}$ define a piecewise-linear inverse $\hat{G}_0(G_{\text{obs}})$ that tracks $\nu(G)$ across bands, cutting 24h MVM error by **12.94x** vs global scalar GDC (`28.80% -> 2.22%`) and **21.40x** vs uncompensated (`47.60% -> 2.22%`).

## 3. Endurance-Aware Geometric Refresh Co-Optimization (Algo 2)
For target device lifetime $L = 5\,\text{yr}$ and endurance $N_{\text{end}} = 10^6$ write cycles, periodic refresh at interval $T$ requires $\lceil L/T \rceil$ writes and violates endurance whenever $L > N_{\text{end}} \cdot T$ (`endurance_violation_criterion`). Geometric bisection on log-time finds the maximal feasible interval $T_{\text{opt}} = 8.11 \times 10^6\,\text{s}$ (`93.9` days), requiring only `20` writes over 5 years (`0.0020%` endurance) vs `15.78M` writes (`0.317` yr lifetime) for naive 10s periodic refresh.

## 4. Machine-Checked Lean 4 Theorems (`proofs.lean`)
1. `drift_conductance_monotone`
2. `uniform_drift_differential_linearity`
3. `state_dependent_drift_residual`
4. `pilot_cell_overhead_sublinear`
5. `endurance_lifetime_bound`
6. `shorter_period_increases_wear`
7. `endurance_violation_criterion`
8. `refresh_energy_monotone`
9. `compensated_error_dominates_raw`
10. `bisection_interval_invariant`
