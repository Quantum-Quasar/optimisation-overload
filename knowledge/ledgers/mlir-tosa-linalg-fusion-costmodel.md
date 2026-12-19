# Ledger: MLIR TOSA/Linalg Multi-Op Loop Fusion Cost Model
- **Directory:** `mlir-tosa-linalg-fusion-costmodel/`
- **Audit Section(s):** `Wave 60 — Analytical Roofline + Memory-Reuse Cost Model for MLIR Fusion`
- **Verification Contract:** `python3 mlir-tosa-linalg-fusion-costmodel/verify.py` (`PASS`)
- **Last Updated:** Wave 60 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Roofline-RegPressure-DAG-CostModel` | `[PROMISING]` | 100% spill-regression detection; exact HBM reuse + occupancy + spill latency model | Analytical exactness | Captures 255-reg cliff and occupancy-scaled bandwidth |
| `Pareto-Bounded-DP-Fusion-Partitioner` | `[PROMISING]` | `0` spills, `0` regressions, `>=1.60x` vs unfused, `>=1.50x` vs greedy fusion | Exact DP optimum | Hard 255-reg guardrail + DP boundary cuts |
| `Unfused-Op-By-Op-MLIR` | `[NOT PROMISING]` | `>=1.60x` slower than Pareto DP fusion | Yes (semantic) | Materializes every intermediate tensor to HBM |
| `Greedy-Maximal-Fusion` | `[NOT PROMISING]` | `>320` regs/thread, spills to local mem, regresses slower than unfused | Yes (semantic) | Blindly fuses long chains past H100 255-reg hardware wall |
| `Traffic-Only-Fusion-Heuristic` | `[NOT PROMISING]` | Identical spill regression to greedy fusion (`>320` regs/thread) | Yes (semantic) | Minimizes tensor HBM bytes while ignoring spill traffic & occupancy |

## Reusable Verified Primitives (For Other Problems)
- **`Roofline-RegPressure-Cost-Function`**: Closed-form fused group latency estimator combining intermediate HBM reuse, register-granularity warp occupancy, and local-memory spill traffic (`simulator.py`, `proofs.lean` Theorems 1–7).
- **`Zero-Regression-DP-Partitioner`**: $O(N^2)$ chain partitioner with hard spill-free constraint guaranteeing `latency <= unfused_latency` (`simulator.py`, `proofs.lean` Theorem 8).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Greedy-Maximal-Fusion` — fuse all consecutive elementwise/reduction MLIR ops into a single kernel (`linalg-fuse-elementwise-ops`).
  - **`breaks_at`:** Live register count `> 255` regs/thread (reached by 6–8 op Transformer epilogue and Softmax-Norm chains at `~340–350` regs), causing local-memory spills at `0.35x` HBM bandwidth and `12.5%` warp occupancy.
  - **`salvage`:** Works cleanly for short chains (`<= 4` lightweight elementwise ops with total live regs `<= 128`).
  - **`closeness`:** Revived only by inserting register-budget cut points (as in `Pareto-Bounded-DP-Fusion-Partitioner`) or increasing per-thread hardware register file size.
- **`kind`:** `false_step`
  - **`strategy`:** `Traffic-Only-Fusion-Heuristic` — select fusion boundaries strictly by minimizing external tensor HBM bytes.
  - **`breaks_at`:** Any op chain where `t_spill >= t_saved`; because tensor HBM bytes decrease monotonically with fusion length, traffic-only models always choose full fusion and trigger the `>255` reg spill cliff.
  - **`salvage`:** Intermediate HBM reuse accounting (`2*(n-1)*B`) is exact and reused directly inside `Roofline-RegPressure-DAG-CostModel`.
  - **`closeness`:** Accurate only in low-register regimes (`R_live <= 64`) where occupancy remains `>= 50%` and spill traffic is strictly zero.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend the $O(N^2)$ chain DP partitioner to general multi-consumer diamond DAGs with selective recomputation vs. HBM materialization.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 60:** `[Empirical Note — Promising]` Coupling MLIR Linalg/TOSA loop fusion with an analytical roofline + 255-register-pressure DP partitioner achieves `>=1.60x` speedup over unfused kernels with `0` register spills, whereas greedy maximal fusion and traffic-only heuristics both suffer severe spill regressions on 6–8 op Transformer chains.
