# Ledger: Layer-Wise & Channel-Wise Mixed-Precision Bit Allocation via Exact Hutchinson Trace Knapsack DP
- **Directory:** `mixed-precision-hessian-bitalloc/`
- **Audit Section(s):** Wave 35 — Mixed-Precision Bit Allocation (2/3/4/6/8-Bit) via Hutchinson Trace & MCKP DP
- **Verification Contract:** `python3 mixed-precision-hessian-bitalloc/verify.py` (`PASS`) + `/usr/bin/lean mixed-precision-hessian-bitalloc/proofs.lean` (`PASS`, 10 theorems, 0 `sorry`) + `pytest -q mixed-precision-hessian-bitalloc/` (`PASS`)
- **Last Updated:** Wave 35 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Exact-Hutchinson-Knapsack-DP`** (Rademacher/Hutch++ Trace + Exact Layer MCKP DP) | `[PROMISING]` | **0.00e+00** gap vs brute force (15,625 states); Hutch++ **624.7x** lower trace err (`0.21` vs `132.39`); **2.75x** lower perturbation vs Uniform-4b (`0.303345` vs `0.833984`) at `4.00` avg bits. | Exact global DP optimum + 10 Lean 4 theorems. | Optimal whenever layer-level quantization granularity is required by GEMM kernels. |
| **`ChannelGroup-Pareto-MCKP`** (Two-Level Layer + 4-Channel-Group Exact MCKP DP) | `[PROMISING]` | **1.95x** lower perturbation than Layer-DP (`0.155484` vs `0.303345`) and **5.36x** lower than Uniform-4b at `4.00` avg bits; beats Uniform-4b even at `3.50` avg bits. | Exact global DP over channel groups + Lean 4 budget-preservation proof. | Optimal when GEMM kernels support per-channel-group mixed precision (e.g., 4 groups/layer). |
| **`Uniform-4Bit-Allocation`** (Dead End D1: Homogeneous 4-Bit) | `[NOT PROMISING]` | **2.75x–5.36x** higher second-order perturbation (`0.833984`) at identical `4.00` avg bits/param. | Exact analytical sum. | Breaks under realistic $10\times$–$100\times$ transformer Hessian trace skew. |
| **`Greedy-Ratio-BitAlloc` & Gaussian Probes** (Dead End D2: Greedy Heuristic + Gaussian Hutchinson) | `[NOT PROMISING]` | Greedy fails exact knapsack counterexample (`170.0` vs `164.0` DP); Gaussian probes suffer `51.7` error on diagonal Hessians vs Rademacher `0.00e+00`. | Exact counterexample verified in Python + Lean 4 Theorem 7. | Breaks at tight discrete bit budgets with heterogeneous layer sizes and diagonal/spiked Hessians. |

## Reusable Verified Primitives (For Other Problems)
- **`Exact Multiple-Choice Knapsack DP Solver` (`solve_mckp_exact_dp`)**: Certified 0-gap discrete bit-allocation solver over arbitrary bit-width sets `{2,3,4,6,8}` and heterogeneous parameter sizes (`mixed-precision-hessian-bitalloc/simulator.py`, `proofs.lean`).
- **`Hutch++ Variance-Reduced Hessian Trace Estimator` (`hutch_plus_plus_trace`)**: Deflated Rademacher trace estimator cutting spiked-Hessian trace error by `624.7x` at identical matvec budget.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** `Uniform-4Bit-Allocation` — assign 4 bits uniformly to every layer and channel group.
  - **`breaks_at`:** Under heterogeneous attention/FFN Hessian traces (`3.5` to `120.0`) and 76% outlier channel skew, uniform 4-bit incurs `0.833984` perturbation — **2.75x worse** than Layer-DP and **5.36x worse** than Channel-DP at identical `4.00` avg bits/param.
  - **`salvage`:** Uniform 4-bit remains a valid feasible initialization point (`uniform_4bit_feasible` in `proofs.lean`) and upper bound for DP pruning.
  - **`closeness`:** Only optimal when all layers and channels have strictly equal Hessian trace per parameter.

- **`kind`:** `counterexample`
  - **`strategy`:** `Greedy-Ratio-BitAlloc` — greedily upgrade whichever layer offers the largest marginal perturbation drop per extra bit, and estimate Hessian traces with Gaussian probes.
  - **`breaks_at`:** On sizes `[5, 3, 3]` with budget `28` bit-units, greedy commits 5 units to layer 0 (ratio `10.0`, gain `50`), stranding 1 unusable unit and stopping at cost `170.0` vs Exact DP's `164.0` (`[2, 3, 3]`, gain `56`). Separately, Gaussian Hutchinson probes suffer `51.7` mean error on diagonal Hessians where Rademacher has exact `0.00e+00` error.
  - **`salvage`:** Marginal gain-per-bit sorting can warm-start branch-and-bound upper bounds, and Rademacher probes (`z in {-1,+1}`) eliminate diagonal variance completely.
  - **`closeness`:** Greedy is exact only when all layers have identical parameter counts ($N_i = N$) and strictly convex marginal distortion curves.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Incorporate mixed-precision dequantization kernel latency directly into a bi-objective Pareto MCKP DP (perturbation vs decode latency).
- [ ] Extend `ChannelGroup-Pareto-MCKP` to joint weight + KV-cache bit allocation under a single HBM capacity constraint.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 35 / Mixed-Precision Hessian Knapsack DP:** `[Empirical Note — Promising]` `Exact-Hutchinson-Knapsack-DP` and `ChannelGroup-Pareto-MCKP` (`mixed-precision-hessian-bitalloc/`) achieve `0.00e+00` optimality gap vs brute force, `624.7x` lower spiked Hessian trace error via Hutch++, and **2.75x / 5.36x** lower quantization perturbation than Uniform-4Bit at `4.00` avg bits/param (10 pure Lean 4.36.0 theorems).
- **Wave 35 / Mixed-Precision Hessian Knapsack DP:** `[Empirical Note — Not Promising / Falsified]` Uniform 4-bit wastes `2.75x–5.36x` perturbation under Hessian skew, Greedy-Ratio fails discrete knapsack boundaries (`170.0` vs `164.0`), and Gaussian Hutchinson probes incur `51.7` diagonal error vs Rademacher `0.00e+00`.
