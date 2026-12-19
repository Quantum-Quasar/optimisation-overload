# Graveyard: Rejected & Failed Mixed-Precision Bitwidth Allocation Designs

Every entry below was implemented, evaluated deterministically in `sim.py`, and rejected with exact quantitative failure modes.

---

### 1. `[NOT PROMISING]` Uniform Sub-3-Bit Quantization (`Uniform 2-bit`)
- **Idea:** Quantize all transformer layers uniformly to 2-bit (`2.00 bpw`) to maximize HBM compression (`1.64 GB` on 32L 8B; `15.27 GB` on 80L 70B).
- **Why it failed:** Ignores the 100x+ inter-layer Hessian-trace skew ($\text{Tr}(H_l)$) and the 2-bit clipping cliff on outlier layers. High-curvature edge and interior spike layers suffer catastrophic second-order loss perturbation.
- **Quantitative failure mode (`sim.py`, `seed=42`):**
  - **32L (8B):** $\Omega = 223.37$ (**20.7x** worse than `HessianIP-BitAlloc @ 3.00 bpw`), perplexity collapses from `5.450` to `13.926` (`+8.476` PPL).
  - **80L (70B):** $\Omega = 408.79$ (**19.3x** worse than `HessianIP-BitAlloc @ 3.00 bpw`), perplexity collapses from `3.200` to `6.411` (`+3.211` PPL).

---

### 2. `[NOT PROMISING]` Heuristic Edge-FP16 Rule (`First/Last-2 Layers FP16`)
- **Idea:** Pin the first 2 and last 2 transformer layers to FP16 (`16-bit`) based on folklore that only input/output layers are sensitive, and compress interior layers to meet the target average bitwidth.
- **Why it failed (two distinct failure modes):**
  1. **Budget infeasibility on shallow/medium depth (`L=32`):** Pinning 4 layers to 16-bit consumes $4 \times 16 / 32 = 2.00\text{ bpw}$ on its own; even forcing all 28 interior layers to 2-bit yields a minimum of `3.75 bpw` (`3.07 GB`), overshooting a `3.00 bpw` budget by **+25%**.
  2. **Interior outlier-spike starvation:** Empirically, ~12% of middle layers exhibit massive-activation / high-curvature Hessian spikes ($\text{Tr}(H_l) \in [20, 42]$). Starving these interior layers to 2-bit explodes total perturbation.
- **Quantitative failure mode (`sim.py`, `seed=42`):**
  - **32L (8B) @ 3.00 bpw target:** Overshoots budget to `3.75 bpw` (`3.07 GB`), $\Omega = 121.61$, PPL = `9.083` (`+3.633`). Even at a feasible `4.00 bpw` (`3.28 GB`), $\Omega = 116.48$, PPL = `8.889` (**10.8x** worse $\Omega$ than `HessianIP-BitAlloc @ 3.00 bpw` at 25% less memory).
  - **80L (70B) @ 3.00 bpw:** $\Omega = 179.89$, PPL = `4.345` (`+1.145`) — **8.5x** worse $\Omega$ than `HessianIP-BitAlloc @ 3.00 bpw` (`21.16`, PPL `3.317`) and **3.1x** worse than Uniform 3-bit (`58.24`). Even at `4.00 bpw` (`30.55 GB`), Edge-FP16 (`Omega=25.05`, PPL `3.339`) is strictly dominated by `HessianIP-BitAlloc @ 3.00 bpw` (`22.91 GB`, `Omega=21.16`, PPL `3.317`).

---

### 3. `[NOT PROMISING]` Weight-Norm / L2-MSE-Only Allocation (Ignoring $\text{Tr}(H_l)$)
- **Idea:** Solve the exact Multiple-Choice Knapsack DP to minimize raw weight-space quantization MSE $\sum_l \text{MSE}_l(b_l)$ without weighting by layer Hessian trace $\text{Tr}(H_l)$, avoiding Hessian/Fisher calibration overhead.
- **Why it failed:** Weight variance $\sigma_l^2$ is weakly (and on attention-outlier layers, inversely) correlated with loss curvature $\text{Tr}(H_l)$. The solver spends 4-bit budget on high-norm, flat-curvature "trap" layers ($\text{Tr}(H_l) \in [0.18, 0.40], \sigma_l^2 \in [2.8, 4.2]$) while dropping low-norm, high-curvature spike layers to 2-bit.
- **Quantitative failure mode (`sim.py`, `seed=42`):**
  - **32L (8B) @ 3.00 bpw:** $\Omega = 32.01$, PPL = `6.234` (`+0.784`) — **worse than naive Uniform 3-bit** (`Omega=31.08`, PPL `6.210`) and **2.96x** worse than `HessianIP-BitAlloc` (`Omega=10.80`).
  - **80L (70B) @ 3.00 bpw:** $\Omega = 53.81$, PPL = `3.507` (`+0.307`) — **2.54x** worse $\Omega$ than `HessianIP-BitAlloc` (`21.16`).

---

### 4. `[NOT PROMISING]` Greedy Step-by-Step Marginal-Ratio Heuristic
- **Idea:** Initialize all layers at 2-bit and iteratively upgrade the single layer with maximum marginal gain per bit $(\Delta \Omega_l / \Delta \text{bits}_l)$ until the budget is exhausted, avoiding DP table construction.
- **Why it failed:** On heterogeneous layer parameter counts (e.g., GQA attention vs wide FFN blocks) and discrete non-uniform bitwidth jumps (`{2, 3, 4, 8}`), greedy ratio selection exhibits classic 0-1/Multiple-Choice Knapsack packing failures—committing budget to small high-ratio increments that strand remaining capacity and block a globally superior allocation.
- **Quantitative failure mode (`sim.py`, 7-layer heterogeneous profile `seed=8`, `2.75 bpw`):**
  - Exact DP & Brute-Force Global Optimum: $\Omega = 20.197106$ (`gap = 0.00e+00`).
  - Greedy Marginal-Ratio: $\Omega = 28.457965$ (**+40.90% suboptimal** at the same bit budget).
