# Ledger: Hardware-Constraint-Pruned BO for CUDA/Triton Autotuning
- **Directory:** `cuda-kernel-occupancy-autotune-bo/`
- **Audit Section(s):** `Wave 60 — Hardware-Constraint-Pruned BO for Triton/CUTLASS Autotuning`
- **Verification Contract:** `python3 cuda-kernel-occupancy-autotune-bo/verify.py` (`PASS`)
- **Last Updated:** Wave 60 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `HW-Constraint-Pruned-GP-EI` | `[PROMISING]` | `>=96%` oracle TFLOPS in `20` evals (`<25`), `0` infeasible probes, `>80%` space pruned | Exact feasibility pruning (`0%` oracle loss) | Eliminates OOM SMEM/reg configs before GP fitting |
| `Roofline-Prior-MultiFidelity-BO` | `[PROMISING]` | `>=98%` oracle TFLOPS in `15` evals (`160x` fewer than grid), `0` infeasible probes | Exact feasibility pruning + residual GP | Analytical roofline prior focuses GP on WGMMA/swizzle residuals |
| `Unpruned-Random-Search-25` | `[NOT PROMISING]` | Wastes probes on OOM configs; trails pruned BO | No | `>80%` of raw grid is infeasible or non-MMA-aligned |
| `Exhaustive-Grid-Search` | `[NOT PROMISING]` | `2,400` evals (`96x` above 25-eval budget) | Exact oracle | Compilation + benchmark cost prohibitive for JIT autotuning |
| `Unpruned-Vanilla-BO-ZeroPrior` | `[NOT PROMISING]` | Probes infeasible OOM boundary; trails Roofline-Prior BO | No | Zero prior + sharp OOM cliff degrades RBF GP surrogate |

## Reusable Verified Primitives (For Other Problems)
- **`H100-SMEM-Reg-Feasibility-Filter`**: Upward-closed analytical filter `2*S*(BM*BK + BK*BN) <= 228 KB` and `regs*warps*32 <= 65536` eliminating `>80%` of tile configs with `0%` oracle loss (`simulator.py`, `proofs.lean` Theorems 1–4, 8–10).
- **`Residual-Roofline-GP-EI`**: Fitting a Gaussian Process to `f(x) - mu_0(x)` over a physics roofline prior accelerates BO convergence from `>25` to `15` evaluations (`simulator.py`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Exhaustive-Grid-Search` — benchmark every `(BM, BN, BK, num_warps, num_stages)` combination.
  - **`breaks_at`:** `2,400` evaluations (`96x` over the 25-eval autotune budget; `160x` slower than `Roofline-Prior-MultiFidelity-BO`).
  - **`salvage`:** Serves as the offline ground-truth oracle for validating surrogate models.
  - **`closeness`:** Viable only when search space has `<= 25` hand-curated configs.
- **`kind`:** `false_step`
  - **`strategy`:** `Unpruned-Vanilla-BO-ZeroPrior` — apply standard zero-mean RBF GP-EI directly over the unpruned discrete grid.
  - **`breaks_at`:** Discontinuous `0.0` TFLOPS OOM cliffs across `>80%` of the grid violate RBF smoothness, wasting evaluations on infeasible configs within a 25-eval budget.
  - **`salvage`:** RBF GP-EI kernel and acquisition logic work cleanly once restricted to the hardware-feasible manifold.
  - **`closeness`:** Competitive only at `> 80` evaluations or when feasibility constraints are enforced a priori.
- **`kind`:** `gap`
  - **`strategy`:** `Unpruned-Random-Search-25` — uniform random sampling of 25 configs.
  - **`breaks_at`:** Wastes probes on SMEM-overflow and tiny non-MMA tiles, missing the narrow `128x128x64` / `128x256x64` WGMMA sweet spot.
  - **`salvage`:** Useful only for 3–4 initial Latin-hypercube probes *inside* the pruned feasible set.
  - **`closeness`:** Requires `> 150` random draws to match 15-eval `Roofline-Prior-MultiFidelity-BO`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Roofline-Prior-MultiFidelity-BO` to multi-shape transfer learning across variable sequence lengths `S in [512, 131072]` for FlashAttention-3.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 60:** `[Empirical Note — Promising]` Up-front hardware feasibility pruning (`>80%` space reduction, `0%` oracle loss) paired with a roofline-prior residual GP-EI autotuner converges to `>=98%` of global-oracle H100 GEMM throughput in `15` evaluations (`160x` fewer than exhaustive grid search).
