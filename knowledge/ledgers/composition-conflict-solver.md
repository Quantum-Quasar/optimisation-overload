# Ledger: Formal Composition Conflict Solver (`StackCSP-Pareto`)
- **Directory:** `composition-conflict-solver/`
- **Audit Section(s):** Cross-Cutting Synthesis (Formal Constraint-Satisfaction & Pareto-Optimal Stack Solver over `knowledge/COMPOSITION.md` C1–C18 Across 5 Hardware Tiers)
- **Verification Contract:** `python3 composition-conflict-solver/verify.py` (`PASS`)
- **Last Updated:** Loop 10 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`StackCSP-Pareto`** (Branch-and-Bound + Conflict-Clause Pruning + Optimistic Pareto Dominance + Sub-Additive Amdahl) | `[PROMISING]` | Exact `100%` Pareto frontier parity vs. brute-force oracle across all 5 hardware tiers (`0` missed points, `0` C1–C18 violations, `0` OOM); prunes `83,088 -> 864` nodes (`96.17×` reduction, `33×–343×` wall-clock speedup, `0.37–4.91 ms/tier`); delivers `3.40×–5.92×` Amdahl speedup (`9.60×` on 1G WAN) while exposing `184×–2,384×` naive multiplicative overprediction | Exact (`0` missed Pareto points vs. brute force; `0` violations; 7 Lean 4.36.0 core theorems) | Exact for finite discrete category catalogs (`K <= 12`, `|D_i| <= 10`); exponential worst-case if conflict clauses are sparse and all candidates are mutually non-dominated |
| **18-Guardrail Formal Hypergraph (`C1–C18`) + Lean 4 Proof Suite** | `[PROMISING]` | `18/18` Collision Guardrails (`C1–C18`) formally encoded and individually triggered on adversarial stacks; `7` core theorems (`10` declarations) machine-checked in pure Lean 4.36.0 core (`0 sorry`, `0 custom axioms`) | Exact (formal proof + deterministic audit) | Requires monotone encoding for partial-assignment conflict clauses (completion-dependent constraints deferred to leaves) |
| **Collision-Aware Greedy-Feasible Composer** | `[MIXED]` | Avoids guardrail violations when feasible and matches max-throughput Pareto corner on uncoupled tiers, but is strictly Pareto-dominated by `StackCSP-Pareto` under coupled Hopper register budgets (`168` regs): `1.200×` vs. `1.928×` Amdahl (**`1.607×`** worse on throughput, `$/1M`, and `J/tok` simultaneously) | Approximate / order-dependent | Fails whenever early category greediness consumes tight shared register/HBM/power headroom needed by a higher-leverage downstream stage |
| **Naive Greedy Top-1 Per-Category Composer** | `[NOT PROMISING]` | Fails **5/5 hardware tiers** with severe C1–C18 collisions: Tier 1 (`C2/C5/C7/C8/C13`, `slo=0.05`), Tier 2 (`C1/C2/C12/C13/C18`, `acc=0.22`), Tier 3 (`C6/C11/C12/C17/C18+POWER_CAP`, `slo=0.025`), Tier 4 (`C9/C11/C14/C15`, `ETTR=0.022`), Tier 5 (`C9/C10/C14/C15`, `ETTR=0.022`) | Infeasible (`0%` valid stacks across 5 tiers) | Ignores cross-lab interference hyperedges, hardware cliffs (`168` regs, `228 KB` SMEM, `B*=3.74`), and accuracy/SLO floors |

## Reusable Verified Primitives (For Other Problems)
- **`StackCSP-Pareto` Branch-and-Bound Engine (`composition-conflict-solver/solver.py`)**: Generalizable multi-objective CSP+Pareto solver combining monotone conflict-clause cuts, suffix resource lower bounds, and suffix optimistic Pareto dominance pruning (`96.17×` node reduction with exact brute-force completeness).
- **`C1–C18` Formal Guardrail Predicate Library (`check_guardrails` in `solver.py`)**: Machine-checkable formalization of all 18 destructive collision guardrails from `knowledge/COMPOSITION.md` with partial-assignment monotonicity for eager search pruning.
- **Lean 4.36.0 CSP & Pareto Core Proof Library (`composition-conflict-solver/proofs.lean`)**: Pure `Init` formal proofs of `conflict_clause_soundness`, `resource_cap_monotonicity`, `pareto_dominance_irrefl`, `pareto_dominance_trans`, `optimistic_bound_pruning_completeness`, `amdahl_bottleneck_dominance`, `greedy_vs_csp_separation`, `greedy_feasible_pareto_suboptimality`, and `guardrail_coverage_soundness` (`0 sorry`, `0 custom axioms`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Unconstrained Greedy Top-1 Per-Category Stack Composition (independently selecting the highest single-category speedup from the 58-lab catalog).
  - **`breaks_at`:** Fails on **5/5 hardware tiers** immediately: violates `C1` (`212 > 168` regs on H100), `C2` (`25.1×` MSE blowup on $\pm 12\sigma$), `C6` (`86.2×` Wafer-SRAM cost / `88.65%` post-hoc Monarch error), `C9` (`2.16%` ETTR + `35.4%` grad underflow), `C11` (`0.2%–17.1%` static PD diurnal SLO), `C12` (`B*(64)=3.74` SpecDec regression), `C14` (`rel_err=8.009` BF16 Coupled-Newton), `C15` (`5.64 dB` Hop-Ring-INT4), `C17` (`256 > 228 KB` SMEM spill), and `C18` (`78.0%` cascading DAG errors).
  - **`salvage`:** Per-category speedup ranking remains useful purely as a **branch-ordering heuristic** inside `StackCSP-Pareto` (placing safe high-gain candidates first tightens the incumbent Pareto frontier early for dominance pruning).
  - **`closeness`:** Works only when all categories are completely decoupled (zero shared HBM/register/SMEM/power budgets and zero cross-lab collision hyperedges).
- **`kind`:** `counterexample`
  - **`strategy`:** Collision-Aware Greedy-Feasible Composition (selecting the highest-speedup locally feasible technique in fixed category order).
  - **`breaks_at`:** Coupled resource-budget cliffs such as Hopper `168` regs/thread (`156 + 48 = 204 > 168`): greedy-feasible commits `156` regs in Category 1 (`1.50×`), locking out Category 2's `48`-reg (`3.20×`) optimization and stalling at `1.200×` Amdahl (`120.0 tok/s`, `\$8.10/1M`, `5.33 J/tok`) vs. `StackCSP-Pareto`'s `116+48=164` regs (`1.928×` Amdahl, `192.8 tok/s`, `\$5.04/1M`, `3.32 J/tok` — `1.607×` strictly dominated on all 3 objectives).
  - **`salvage`:** Serves as a fast warm-start incumbent generator to seed `StackCSP-Pareto`'s initial Pareto frontier before branch-and-bound pruning.
  - **`closeness`:** Recovers the max-throughput Pareto corner only when the bottleneck category is ordered first and no non-trivial energy/cost vs. throughput trade-off exists.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `StackCSP-Pareto` to continuous-discrete MINLP co-optimization (jointly tuning continuous DVFS clock $f_D$, PD split ratio $\rho$, and retry budget $b$ alongside discrete technique selection).
- [ ] Auto-ingest new lab `claim.json` contracts directly into the technique hypergraph so future Waves 15+ automatically re-solve all 5 hardware tiers.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Synthesis (`StackCSP-Pareto`):** `[Empirical Note — Promising]` Encoding all 58 labs and all 18 collision guardrails (`C1–C18`) as a formal hardware-resource hypergraph CSP + 3-objective Pareto problem (`StackCSP-Pareto`) solves exact conflict-free Pareto frontiers across all 5 hardware tiers (`Edge CPU`, `1× H100`, `8× H100/B200 Rack`, `128×/16K× B200 Cluster`, `4× 256 H100 Geo-WAN`) with `0` missed Pareto points vs. brute force, `96.17×` node pruning (`83,088 -> 864`), `0` guardrail violations, and `7` machine-checked Lean 4.36.0 core proofs (`0 sorry`, `0 custom axioms`), whereas naive greedy top-1 selection triggers fatal `C1–C18` collisions on `5/5` tiers.
