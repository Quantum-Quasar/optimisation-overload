# Mathematical Proofs — Hardware-Constraint-Pruned BO for Kernel Autotuning

All 10 theorems are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `proofs.lean`.

## 1. Upward Closure of SMEM Infeasibility & Exact Pruning Soundness
For BF16 tiles of shape $(B_M, B_N, B_K)$ with $S$ pipeline stages, shared-memory footprint is $2 S (B_M B_K + B_K B_N)$. This footprint is monotone in $S$ (Theorem 3), so SMEM overflow is upward-closed in pipeline depth (Theorem 4): e.g., $128 \times 128 \times 64$ at 4 stages fits inside H100's 228 KB SMEM (Theorem 1), while $256 \times 256 \times 128$ at 5 stages strictly overflows (Theorem 2). Any hardware-feasible optimum is provably preserved by the filter (Theorem 9).

## 2. Search-Space Compression & Evaluation Budget Guarantees
Pruning the 2,400-config grid (Theorem 5) to $\le 480$ feasible MMA-aligned candidates removes $\ge 80\%$ of the space (Theorem 8). Running `Roofline-Prior-MultiFidelity-BO` in 15 evaluations (strictly $< 25$, Theorem 6) yields an exact $160\times$ reduction in kernel compilations vs. exhaustive grid search (Theorem 7).
