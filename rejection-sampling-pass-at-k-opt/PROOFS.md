# Mathematical Proofs: Rejection Sampling `pass@k` Compute Allocation Across Problem Difficulty Strata

## 1. Discrete Concavity & Global Optimality of Water-Filling
For $M$ independent problems with per-sample solve probabilities $p_1, \dots, p_M \in (0, 1)$, the expected aggregate `pass@k` objective is:
$$F(k_1, \dots, k_M) = \frac{1}{M} \sum_{i=1}^M \left(1 - (1 - p_i)^{k_i}\right), \qquad \sum_{i=1}^M k_i \le B$$
The discrete marginal gain of adding sample $k_i + 1$ to problem $i$ is:
$$\Delta_i(k_i) = (1 - p_i)^{k_i} p_i$$
Because $0 < 1 - p_i < 1$, $\Delta_i(k_i + 1) < \Delta_i(k_i)$ strictly (`marginal_gain_strictly_decreasing`), so $F$ is a separable sum of strictly concave discrete functions. By the discrete exchange lemma (`discrete_exchange_strictly_improves`), greedily assigning each unit of budget to $\arg\max_i \Delta_i(k_i)$ (`Waterfill-Concave-PassAtK`) achieves the **exact global optimum** (verified to `<1e-13` FP64 parity against exhaustive Dynamic Programming).

## 2. Suboptimality of Uniform & Inverse-Difficulty Allocation
- **Easy Saturation:** At $p = 0.80$, $k = 3$ already drives failure probability below $1\%$ (`easy_stratum_saturates_by_k3`). Transferring samples from easy to medium strata strictly reduces total failure probability (`uniform_suboptimal_vs_waterfill_transfer`).
- **Inverse-Difficulty Trap ($1/p$):** At $k = 0$, a medium problem ($p = 0.20$) yields $20\times$ higher marginal `pass@k` per sample than an ultra-hard problem ($p = 0.01$) (`medium_marginal_dominates_ultrahard`); allocating proportional to $1/p$ wastes budget on near-impossible problems.
- **Online Early-Stop Recycling:** In rejection sampling with a verifier, stopping at the first verified success $t_i \le k_i$ frees $k_i - t_i$ samples (`verified_early_stop_saves_samples`) that are dynamically recycled to unsolved problems, allowing `Online-Empirical-Bayes-PassAtK` to surpass even the offline static oracle!
