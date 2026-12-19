# Second-Order Pareto Composition & Sub-Additive Optimization Conflict Algebra (`pareto-composition-conflict-v2`)

**Wave 36 Research Lab** — Formal Lean 4 algebra and exact conflict-matrix branch-and-bound optimizer for composing individually Pareto-optimal LLM systems optimizations under second-order (`I[i,j]`, `E[i,j]`) and third-order (`T3`, `E3`) interference, quality SLO (`Q <= 1.50%`), and shared PCIe Gen5 fabric (`<= 48.0 GB/s`) constraints.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified via `/home/spark/.elan/bin/lean proofs.lean` (**10 pure `Init` theorems**, zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `super_additive_dominates_sum` — Positive synergy (`synergy >= 1`) strictly exceeds naive additive utility.
2. `sub_additive_strictly_below_sum` — Interference penalty strictly lowers composed gain below additive sum.
3. `negative_synergy_worse_than_singleton` — Exact destructive conflict threshold (`penalty > u2 -> (u1 + u2) - penalty < u1`).
4. `destructive_conflict_pareto_dominated` — Two individually Pareto-optimal optimizations form a strictly Pareto-dominated pair under destructive interference.
5. `amdahl_overlap_subadditivity` — Shared-bottleneck overlap (`r1 + r2 > B`) forces `min B (r1 + r2) < r1 + r2`.
6. `conflict_free_composition_monotone` — Adding an optimization with conflict penalty `P_k < u_k` strictly improves utility.
7. `triple_inclusion_exclusion_bound` — Non-negative third-order interference bounds true triple utility below the pairwise quadratic model.
8. `quality_superadditive_infeasibility` — Individually feasible components (`q1, q2 <= Q_max`) violate SLO under error coupling `q1 + q2 + e12 > Q_max`.
9. `exact_branch_and_bound_pruning` — Soundness of upper-bound pruning in the conflict-matrix optimizer.
10. `shared_bottleneck_contention_bound` — Two individually feasible fabric consumers (`b1 + b2 > B_max`) strictly oversubscribe the link.

## Verified Quantitative Results (`sim.py`, 8 Optimizations, 256 Subsets, 156 Feasible)

### Global Optimum vs Naive Stacking
| Strategy | Subset Size | Actual Speedup | Naive Additive Pred. | Sub-Additivity $\rho$ | Quality Loss % | PCIe BW (GB/s) | Feasible? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Conflict-Matrix Optimal (Ours)** | **6 / 8** | **32.46x** | 26.05x | **1.067 (Super-Add.)** | **1.22%** | **34.0** | **Yes** |
| Naive "Enable Everything" | 8 / 8 | 10.49x | 62.80x | 0.568 (Sub-Add.) | 3.20% | 72.0 | No (Q & PCIe) |

- **Optimal 6-Opt Subset**: `FP4-WeightQuant`, `EAGLE3-SpecDec`, `AsymKIVI-INT2`, `Disagg-PrefillDecode`, `JumpFSM-MaskCache`, `Ring-AllReduce-OCS` (drops `SparseAttn-TopK` and `MoE-PCIe-Offload`).
- **Exact Branch-and-Bound Pruning**: Visits **`33 / 256`** nodes (`87.1%` pruned) and matches exhaustive search bit-for-bit.

### Exact Pareto Frontier (`Quality Loss %` vs `Actual Speedup`)
| Quality Loss % | Actual Speedup | $\rho$ | Compatible Subset |
| ---: | ---: | ---: | --- |
| `0.00%` | `7.54x` | `0.953` | `EAGLE3-SpecDec`, `Disagg-PrefillDecode`, `JumpFSM-MaskCache`, `Ring-AllReduce-OCS` |
| `0.45%` | `17.81x` | `1.029` | Above + `FP4-WeightQuant` |
| `1.22%` | `32.46x` | `1.067` | Above + `FP4-WeightQuant` + `AsymKIVI-INT2` |

### Key Pairwise & Triplewise Regimes
- **Top Super-Additive Pair**: `AsymKIVI-INT2 + Disagg-PrefillDecode` -> `3.00x` actual vs `2.41x` naive ($\rho = 1.250$, `Q = 0.55%`).
- **Hard Destructive Conflict**: `Disagg-PrefillDecode + MoE-PCIe-Offload` -> `1.22x` actual vs `1.52x` singleton `Disagg-PrefillDecode` ($\rho = 0.256$, `72.0 > 48.0 GB/s`).
- **Pairwise-Blind Triple Trap**: `FP4-WeightQuant + AsymKIVI-INT2 + SparseAttn-TopK` -> all 3 pairs `<= 1.50%`, yet triple hits `2.90% > 1.50%` (`2.83x` actual vs `3.39x` pairwise-quadratic prediction).
- **FP4 + SpecDec Draft Alignment Crossover**: Flips to negative synergy below **`alpha* = 0.55`**.

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
