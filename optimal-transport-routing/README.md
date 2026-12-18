# Optimal-Transport MoE Routing: Sinkhorn-Knopp vs Aux-Loss-Free & Expert-Choice (`optimal-transport-routing/`)

Algorithmic, mathematical, and distributed-systems research lab comparing Entropic Optimal Transport (Sinkhorn-Knopp / BASE / S-BASE) MoE routing against Switch Auxiliary Loss, DeepSeek-V3 Auxiliary-Loss-Free Dynamic Bias Routing, and Expert-Choice Routing across severe Zipfian skew, sudden domain shifts, autoregressive causal decode ($B=1$), small-$\varepsilon$ numerical underflow, and multi-node H100/B200 RDMA Expert Parallelism ($EP \in \{8, 32, 64\}$).

Includes two novel research-grade algorithms (**`DM-Sinkhorn-MoE`** and **`EA-LogSinkhorn`**), closed-form proofs (`PROOFS.md`), and **6 machine-checked pure Lean 4.36.0 core theorems** (`proofs.lean`, zero `Mathlib`, zero `sorry`, zero custom axioms).

## Files
- `routers.py`: Vectorized implementations of Top-$k$ + Switch Aux-Loss ($\alpha \in \{0.01, 0.1, 1.0\}$), Aux-Loss-Free Dynamic Bias ($\gamma$), Expert-Choice, Naive Linear-Domain Sinkhorn, Log-Domain Stabilized Sinkhorn, **`DMSinkhornRouter` (`DM-Sinkhorn-MoE`)**, and **`EntropyAdaptiveSinkhornRouter` (`EA-LogSinkhorn`)**.
- `distributed_roofline.py`: Calibrated H100 SXM5 (400G NDR IB) and B200 SXM (800G XDR IB) distributed Sinkhorn All-Reduce and MoE layer latency roofline across $EP \in \{8, 32, 64\}$, including closed-form crossover ceiling $T_{\max}$.
- `benchmarks.py`: Deterministic 5-benchmark stress suite (`seed=42`) writing `results.json`.
- `PROOFS.md`: Complete closed-form proofs of Theorems 1–6 (Birkhoff–von Neumann exactness, Dual-Potential Equivalence, Hilbert projective metric contraction & warm-start bound, $B=1$ causality separation, distributed All-Reduce crossover $T_{\max}$, and underflow/scale-invariance).
- `proofs.lean`: Pure Lean 4.36.0 core (`Init`) formalization of 6 core theorems (9 declarations, `0 sorry`, `0` custom axioms).
- `verify.py`: Deterministic verification contract (`<15s` on CPU, 8/8 checks including `/usr/bin/lean`).
- `tests/test_routing.py`: `pytest` unit and numerical-parity test suite (8 tests).
- `claim.json`: Canonical v1 verification contract.

## Quick Reproduction
```bash
# Full deterministic verification suite + Lean 4 check (~12s)
python3 optimal-transport-routing/verify.py

# Unit & numerical parity tests
pytest optimal-transport-routing/tests

# Standalone machine-checked Lean 4 proofs (zero warnings, zero sorry)
/usr/bin/lean optimal-transport-routing/proofs.lean
```

## Headline Verified Quantitative Results

| Pathway / Stress Regime | Key Verified Quantitative Result | Exactness / Parity |
| :--- | :--- | :--- |
| **Dual-Potential Equivalence** (Thm 2) | `0` top-$k$ mismatches between converged $P_{te}$ and $S_{te} + \varepsilon v_e$; col L1 err `<1e-12`, max row err `<1e-4` | **Bit-exact** (`0` mismatches) |
| **Novel `DM-Sinkhorn-MoE`** ($T=1, 2$, Zipf $s=1.2$) | Imbalance `12.544x -> 1.306x` ($T=1$) / `1.381x` ($T=2$), beating Cold $T=20$ (`1.413x`) with **`10x-20x` fewer iterations**, `0.0%` drops, `0.000` grad conflict | Approximate (amortized OT dual) |
| **Novel `DM-Sinkhorn-MoE`** (Code$\to$Math Shift) | Mean imbalance `1.512x` (recovers in `3` / `2` steps) vs `4.041x` Cold $T=2$ (`20` steps) and `12.521x-14.162x` Aux-Loss-Free ($\gamma \le 0.10$) | Approximate (shift-aware reset) |
| **Novel `DM-Sinkhorn-MoE`** ($B=1$ Causal Decode) | **`0.00%` causal leakage** (vs `39.29%` Cold Sinkhorn, `33.93%` Expert-Choice); `1.312x` stream imbalance (`8.24x` vs Top-$k$), `0.4499` affinity (`3.13x` vs collapsed Cold Sinkhorn), `0.0` iters/tok | **Exact causality** (`0.00%` leakage) |
| **Novel `EA-LogSinkhorn`** ($T=5, \tau=0.25$) | `0` NaNs; **exact invariant `1.750x` imbalance across `1000x` logit scale** (`0.05x` to `50x`), where fixed $\varepsilon=0.5$ degrades to `10.625x` | **Exact scale invariance** |
| **Distributed Roofline** (H100 & B200, $EP=8..64$) | `DM-Sinkhorn-MoE` ($T=2$) is **`2.42x-5.84x` faster (H100)** and **`3.23x-6.63x` faster (B200)** than Cold $T=20$, and `1.40x-1.97x` faster than Unbalanced Top-$k$ at $B_{\text{local}}=256$ | Analytical roofline ($>99.9\%$ $\alpha$-bound) |
| **Graveyard: Linear-Domain Sinkhorn (FP32)** | `breaks_at` $\varepsilon \le 0.10$: `100% NaN`/underflow (vs `0` NaNs for Log-Domain down to $\varepsilon=0.001$) | Fails (`NaN`) |
| **Graveyard: Cold $T=20$ over RDMA ($EP=64$)** | `92.2%` (H100) to `94.4%` (B200) of MoE layer spent in All-Reduce at $B_{\text{local}}=64$ (`6.18x-9.32x` slower than unbalanced Top-$k$); exceeds $T_{\max}=7.18$ (H100) / $4.31$ (B200) at $B_{\text{local}}=256$ | Latency-bound wall |
| **Graveyard: Batch Sinkhorn / Expert-Choice at $B=1$** | Cold Sinkhorn collapses to uniform constant (`max-min = 4.86e-17`, affinity `0.1439`); Expert-Choice routes `32.00` experts/tok (`16x` compute) and drops `4.02%` tokens in batch mode | Breaks causality & $B=1$ |
| **Graveyard: Switch Aux-Loss & Aggressive ALF** | Switch Aux-Loss ($\alpha=0.01..1.0$) induces `cos = -0.991 to -0.998` gradient conflict; ALF ($\gamma \ge 0.5$) oscillates (`L1 swing 0.531-0.880`, imbalance rebounds `1.956x -> 2.469x`) | Gradient conflict / oscillation |
