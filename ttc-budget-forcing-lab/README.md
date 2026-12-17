# Test-Time Compute Allocation Lab (`ttc-budget-forcing-lab/`)

Algorithmic and compute-optimal scaling analysis of test-time compute (TTC) strategies under exact iso-FLOP and iso-latency accounting on an H100-SXM5 FP8 32B serving roofline (`B* = 177.22`).

## Files
- `benchmark.py`: Calibrated 6-step reasoning-tree benchmark (`Easy` $p_0=0.85$, `Medium` $p_0=0.40$, `Hard` $p_0=0.08$ with mid-chain insight bottleneck and Zipf-concentrated distractors), Process Reward Model (PRM) noise/Goodhart bias model with exact ROC-AUC, and KV-cache-shared FLOP/latency accounting.
- `theory.py`: Exact analytical derivations:
  1. s1 Budget Forcing Markov recurrence & exact overthinking cliff $R^*(p_0)$.
  2. Exact quadrature for PRM-Max BoN and parallel-vs-sequential crossover threshold $\Delta_{\text{rev}}^*(p_0, \sigma_{\text{PRM}}, N)$.
  3. Goodhart extreme-value reward-hacking gap under noisy PRMs.
  4. Exact discrete combinatorial Compute-Optimal Allocator (Snell et al. style difficulty-conditioned allocation).
- `algorithms.py`: Vectorized simulators for Majority BoN, PRM-Max BoN, PRM-Weighted BoN, KV-cache-shared PRM-Guided Beam Search, sequential UCB1 MCTS, s1 Budget Forcing, and Confidence-Gated Early-Exit PRM-BoN.
- `sweeps.py`: Full Pareto frontier and 5 stress-test sweeps (runs in ~1.7–3.1s).
- `verify.py` & `tests/test_ttc_lab.py`: Deterministic verification contract and pytest suite (<2s total).
- `claim.json`: Machine-readable verification contract per `knowledge/SCHEMA.md`.

## Reproduction
```bash
python3 verify.py && python3 -m pytest -q
python3 sweeps.py
```

## Key Verified Results (Mixed 50% Easy / 30% Medium / 20% Hard Workload, 7B PRM AUC `0.8906`)
| Method | Mixed Acc | Avg TFLOPs | Max Latency (s) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `BoN-Majority(N=1)` | `0.5568` | `53.70` | `5.53` | Base pass@1 |
| `BoN-Majority(N=16)` | `0.7366` | `612.83` | `5.63` | Wastes `91.24%` Easy FLOPs; Hard collapses to `0.0072` |
| `BoN-PRM-Weighted(N=16)` | `0.8668` | `744.04` | `5.74` | Breaks Hard distractor wall (`0.3564` Hard) |
| `PRM-Beam(B=2, M=4)` | `0.9664` | `380.23` | `5.60` | KV-shared step pruning beats `BoN-PRM-Wt(32)` at `3.87×` fewer FLOPs |
| `PRM-Beam(B=4, M=4)` | `0.9975` | `744.04` | `5.67` | `0.9876` Hard acc, `2.552×` KV cache reduction vs unshared `N=16` |
| `s1-BudgetForcing(R=2)` | `0.6220` | `78.79` | `9.21` | Peaks at `R*=2` on Medium (`0.591`), hurts Easy (`R*=0`) |
| `s1-BudgetForcing(R=6)` | `0.3995` | `129.56` | `16.60` | Overthinking cliff (`-42.6 pp` Easy, `-16.5 pp` Medium from peak) |
| `MCTS(sims=24, roll=2)` | `0.7153` | `584.73` | `69.10` | Sequential UCB1 rollouts cause `12.18×` latency blowup vs Beam |
| **Compute-Optimal Adaptive (`@Maj-4`)** | **`0.8783`** | **`144.65`** | **`5.56`** | Matches `BoN-PRM-Wt(32)` at **`10.17×` fewer FLOPs** (`6.15×` less than `Maj-16` at parity) |
| **Compute-Optimal Adaptive (`@Maj-8`)** | **`0.9826`** | **`308.37`** | **`5.67`** | `Easy: Maj(2)`, `Med: Beam(2,4)`, `Hard: Beam(4,4)` |
