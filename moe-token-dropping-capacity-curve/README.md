# MoE Capacity-Factor vs Token-Drop-Rate Pareto Curve Under Zipfian Routing Skew

## Problem Statement
Under Zipfian routing skew ($\alpha \in [0.95, 1.35]$), static uniform per-expert capacity $C = \lceil \gamma T k / E \rceil$ creates a severe Pareto bottleneck: $\gamma = 1.25$ drops $\ge 25\%$ of routed assignments on hot experts while wasting slots on cold tail experts, whereas $\gamma = 3.0$ wastes $\ge 66\%$ of compute on zero-padding.

## Algorithms & Baselines
- **Novel Algorithm 1 (`Heterogeneous-Zipf-Capacity-Alloc`):** Exact discrete water-filling of per-expert capacities $C_e$ from EMA load estimates at effective $\gamma = 1.15$, cutting drop rate to `<= 3.0%` with `0` budget conservation error.
- **Novel Algorithm 2 (`Overflow-Reroute-2ndChoice-Pareto`):** Combines heterogeneous capacity ($\gamma = 1.15$) with top-$m$ capacity-aware fallback rerouting, driving token drop rate to `<= 1.0%` and strictly Pareto-dominating uniform capacity.
- **Dead End D1 (`Uniform-Static-Capacity-CF125`):** Falsified by `>= 25%` token drop rate at higher CF (`1.25`).
- **Dead End D2 (`Uniform-OverProvisioned-CF300`):** Falsified by `>= 66%` padding waste at CF `3.00`.
- **Dead End D3 (`Random-Overflow-Drop-CF125`):** Falsified by `>= 30%` routing-mass loss (`>= 1.05x` worse than score-prioritized admission).

## Reproduction
```bash
/usr/bin/lean moe-token-dropping-capacity-curve/proofs.lean
python3 moe-token-dropping-capacity-curve/verify.py
pytest -q moe-token-dropping-capacity-curve/
```
