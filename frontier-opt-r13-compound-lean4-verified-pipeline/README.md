# Lean 4 Grand Compositional Optimization Pipeline (6 Chained Algebraically Sound Passes)

End-to-end formally verified compiler optimization pipeline in pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`) proving BOTH **bit-exact semantic preservation** (`eval env (pipeline e) = eval env e` for ALL expressions `e` and environments `env`) AND **non-increasing hardware cycle cost** (`cost (pipeline e) ≤ cost e`) across 6 chained passes:

1. **Pass 5 (`pass5_dce`):** Dead-Code / Zero-Branch Elimination (`if c then a else b`, identical branch collapse)
2. **Pass 1 (`pass1_constFold`):** Constant Folding & Algebraic Identity Elimination (`x + 0`, `x * 1`, `x * 0`, `shl`, `fma`)
3. **Pass 4 (`pass4_scaleCancel`):** Diagonal Equivalence Scaling Cancellation (`(x * s) * (s_inv * w) -> x * w`, SmoothQuant/AWQ absorption)
4. **Pass 3 (`pass3_factor`):** Distributive Factoring / Common-Factor Hoisting (`a*c + b*c -> (a + b)*c`)
5. **Pass 2 (`pass2_strengthReduce`):** Strength Reduction (`x * 2 -> x + x` on vars, `x * 2^k -> shl x k`)
6. **Pass 6 (`pass6_fmaHorner`):** Horner Polynomial & Fused-Multiply-Add Canonicalization

## Lean 4 Theorem Inventory (`proofs.lean` — 22 Public Theorems, 0 Warnings)
- **Per-Pass Soundness (6):** `pass1_sound`, `pass2_sound`, `pass3_sound`, `pass4_sound`, `pass5_sound`, `pass6_sound`
- **Per-Pass Cost Monotonicity (6):** `pass1_cost_le`, `pass2_cost_le`, `pass3_cost_le`, `pass4_cost_le`, `pass5_cost_le`, `pass6_cost_le`
- **Grand Compositional Theorems (2):** `grand_pipeline_sound`, `grand_pipeline_cost_le`
- **Strict Kernel Cost Collapse (2):** `pipeline_strict_collapse_kernel1` (`37 -> 6`, **6.17×**), `pipeline_strict_collapse_horner` (`19 -> 8`, **2.38×**)
- **Idempotence, Iteration, Phase Ordering & Speedup Algebra (6):** `pass1_fixed_point_atoms`, `pass5_idempotent`, `pipeline_twice_sound`, `pipeline_twice_cost_le`, `multiplicative_speedup_composition`, `phase_order_factor_before_strength_reduce_wins`

## Verified Cost Collapse (`sim.py`, 1,000 Neural-Kernel IR DAGs × 10 Envs = 10,000 Checks)

| Pipeline Stage | Cumulative Cycle Cost | Cumulative Collapse | Semantic Mismatches |
|---|---:|---:|---:|
| Original Unoptimized IR | 21,602 | 1.00× | — |
| After Pass 5 (DCE) | 17,906 | 1.21× | 0 |
| After Pass 1 (ConstFold) | 12,873 | 1.68× | 0 |
| After Pass 4 (ScaleCancel) | 11,889 | 1.82× | 0 |
| After Pass 3 (Factor) | 9,941 | 2.17× | 0 |
| After Pass 2 (StrengthReduce) | 8,378 | 2.58× | 0 |
| **After Pass 6 (FMA / Horner)** | **6,346** | **3.40×** (**3.69× mul cut**) | **0 / 10,000** |

## Reproducing
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
