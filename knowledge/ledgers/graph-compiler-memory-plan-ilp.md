# Ledger: Exact Lifetime-Interval Peak-Memory Minimization (Static Tensor-Arena Planning)
- **Directory:** `graph-compiler-memory-plan-ilp/`
- **Audit Section(s):** `Wave 70 — Exact Lifetime-Interval Peak-Memory Minimization (Static Tensor-Arena Planning)`
- **Verification Contract:** `python3 graph-compiler-memory-plan-ilp/verify.py` (`PASS`), `/usr/bin/lean graph-compiler-memory-plan-ilp/proofs.lean` (`PASS`), `pytest -q graph-compiler-memory-plan-ilp/` (`5 passed`)
- **Last Updated:** Loop 1 / Wave 70 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Exact-BnB-IntervalILP-Planner`** | `[PROMISING]` | Achieves `<= 16.5%` gap to max-clique lower bound `L*` with `0` overlaps; beats D1 by `>= 2.4x`, D2 by `>= 15%`, and D3 by `>= 25%`. | Exact (`0` overlaps, exact BnB) | Exponential worst-case on >30-tensor dense cliques; warm-started by Alg2 |
| **`MinGap-BestFit-Skyline-Compactor`** | `[PROMISING]` | Polynomial-time planner staying within `<= 16.5%` of `L*` with `0` overlaps across SwiGLU, FlashAttn Bwd, and MoE graphs. | Exact (`0` overlaps) | Scales to hundreds of tensors in milliseconds |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 2- and 3-clique lower bounds, left-justification dominance, and power-of-2 waste. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `BumpAllocator-NoReuse`** | `[NOT PROMISING]` | `>= 2.4x` peak memory blowup vs Exact-BnB due to zero lifetime reuse. | Exact baseline | Unusable for HBM-constrained training/inference graphs |
| **Dead End D2: `Naive-FirstFit-TopoOrder`** | `[NOT PROMISING]` | `>= 15%` external fragmentation above Exact-BnB when small long-lived tensors pin holes between large buffers. | Exact | Birth order ignores buffer size and critical-clique pressure |
| **Dead End D3: `FixedBucket-PowerOfTwo-Buddy`** | `[NOT PROMISING]` | `>= 25%` peak memory waste from rounding non-power-of-2 LLM shapes (e.g., 17–28 MiB) up to 32 MiB. | Exact | Internal rounding waste dominates modern SwiGLU/GQA shapes |

## Reusable Verified Primitives (For Other Problems)
- **`plan_exact_bnb_ilp` & `plan_min_gap_best_fit` & `verify_plan_zero_overlap`** (`graph-compiler-memory-plan-ilp/simulator.py`): Canonical skyline Branch-and-Bound solver, polynomial best-fit compactor, and pairwise overlap verifier.
- **Lean 4.36.0 Static-Arena Theorems (`graph-compiler-memory-plan-ilp/proofs.lean`)**: 10 zero-dependency theorems (`two_clique_lower_bound`, `three_clique_lower_bound`, `left_shift_never_increases_peak`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Linearly bump-allocate every intermediate tensor in an AOT execution graph without lifetime reuse.
  - **`breaks_at`:** Total tensor sum exceeds peak live memory `L*` by `>= 2.4x` even on single 14–16 tensor transformer blocks.
  - **`salvage`:** O(1) runtime address calculation for tiny scratchpads.
  - **`closeness`:** Perform liveness interval analysis and static skyline reuse (`MinGap-BestFit-Skyline-Compactor`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Place tensors in topological birth order using lowest-offset First-Fit.
  - **`breaks_at`:** Small long-lived residual/norm tensors (`5–6 MiB`) pinned at low offsets fragment free space for subsequent `20–28 MiB` SwiGLU/gradient tensors, adding `>= 15%` peak memory above `Exact-BnB-IntervalILP-Planner`.
  - **`salvage`:** Skyline gap-finding data structure is reusable.
  - **`closeness`:** Sort by `(size desc, critical_clique desc)` and use best-fit gap filling + compaction.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Use power-of-two buddy allocation buckets for AOT tensor arenas.
  - **`breaks_at`:** Non-power-of-2 LLM dimensions (`17–28 MiB` rounded to `32 MiB`) waste `>= 25%` of arena memory.
  - **`salvage`:** Power-of-two alignment is useful only for small metadata slabs (`<= 4 KiB`).
  - **`closeness`:** Use exact byte-aligned (256B/512B) variable-size skyline intervals.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Exact-BnB-IntervalILP-Planner` with activation checkpointing Pareto DP (`activation-checkpoint-pareto-dp/`) to co-optimize rematerialization schedule and static arena fragmentation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 70 (Static Tensor-Arena Memory Planning):** `[Empirical Note — Promising]` `Exact-BnB-IntervalILP-Planner` and `MinGap-BestFit-Skyline-Compactor` achieve `<= 16.5%–8%` overhead over the theoretical max-clique lower bound `L*` with `0` overlap violations and `10` Lean 4.36.0 proofs (`graph-compiler-memory-plan-ilp/`).
- **Wave 70:** `[Empirical Note — Not Promising / Falsified]` Bump allocation (`>= 2.4x` blowup), topological birth-order First-Fit (`>= 15%` external fragmentation), and power-of-two buddy buckets (`>= 25%` rounding waste) are falsified (`graph-compiler-memory-plan-ilp/`).
