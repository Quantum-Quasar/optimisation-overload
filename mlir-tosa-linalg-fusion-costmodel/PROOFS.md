# Mathematical Proofs — MLIR TOSA/Linalg Fusion Roofline + Register-Pressure Cost Model

All 10 theorems are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `proofs.lean`.

## 1. HBM Traffic Reduction vs. Register-Spill Penalty
Fusing a producer-consumer pair of tensor size $B$ halves HBM traffic from $4B$ to $2B$ (Theorems 1–2), and fusing a length-$n$ chain eliminates $2(n-1)B$ intermediate bytes (Theorem 9). However, once live registers $R_{\text{live}} > 255$, spilled registers $R_{\text{live}} - 255 > 0$ (Theorems 3–4) incur local-memory spill traffic $t_{\text{spill}}$ and collapse warp occupancy (Theorems 5–6).

## 2. Exact Profitability & Zero-Regression Invariant
Fusion strictly improves latency if and only if $t_{\text{spill}} < t_{\text{saved}}$ (Theorem 7). Because `Pareto-Bounded-DP-Fusion-Partitioner` evaluates the singleton unfused cut as a candidate at every DP transition and rejects multi-op spilling groups, its output latency is provably $\le t_{\text{unfused}}$ (Theorem 8), eliminating the regressions exhibited by greedy maximal fusion (Theorem 10).
