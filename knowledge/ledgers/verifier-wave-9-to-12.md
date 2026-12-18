# Ledger: Independent Verification Sweep — Waves 9–12 (19 Labs + 15 Lean 4.36.0 Proof Suites)
- **Directory:** `verifier-wave-9-to-12/`
- **Audit Section(s):** Cross-Cutting Independent Verification (Waves 9–12)
- **Verification Contract:** `python3 verifier-wave-9-to-12/verify.py` (`PASS`) | `pytest -q verifier-wave-9-to-12/tests` (`PASS`) | `/usr/bin/lean verifier-wave-9-to-12/proofs.lean` (`PASS`) | Full sweep: `python3 verifier-wave-9-to-12/run_verifier.py` (`17/19` full PASS, `15/15` Waves 10–12 PASS, `19/19` pytest PASS, `15/15` Lean 4.36.0 PASS)
- **Last Updated:** Loop 9 / Wave 13 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Waves 10–12 Full Independent Sweep (15 Labs + 15 Lean 4.36.0 Files)** | `[PROMISING]` | **`15/15 PASS` (`100.0%`)**: `15/15` `verify.py` PASS, `15/15` pytest PASS (`188/188` tests), **`15/15` Lean 4.36.0 PASS (`145` theorems, `0` `sorry`, `0` custom axioms)**, `15/15` strict canonical v1 `claim.json`, `15/15` valid ledgers (`79` graveyard entries), `0` stray ELFs | Yes | CPU VM (Python 3.11.2, pytest 9.2.0, Lean 4.36.0, 90s/step timeout) |
| **19-Lab Pytest, Ledger & Binary Hygiene Audit (Waves 9–12)** | `[PROMISING]` | **`19/19`** pytest suites PASS (**`223/223`** tests, `0` failures), **`19/19`** valid `SCHEMA.md` ledgers (**`95`** graveyard `kind` entries), **`0`** stray ELF binaries across all 19 lab directories; `17/19` (`89.47%`) overall full PASS in `474.56s` | Yes | 2 Wave 9 `verify.py` scripts exceeded CPU wall-clock budgets (see Graveyard) |
| **Machine-Checked Lean 4.36.0 Meta-Verification Proofs (`proofs.lean`)** | `[PROMISING]` | **`8/8`** theorems verified by Lean 4.36.0 (`exit 0`, `0 sorry`, `0 custom axioms`): compositional soundness, multiplicative speedup bounds, zero-goodput graveyard monotonicity, Lean theorem-count additivity (`43+51+51=145`), and shared-budget collision necessity | Yes (machine-checked) | Pure Lean 4.36.0 `Init` core (zero external dependencies) |
| **Cross-Wave Composition Addendum (Stacks 10–14 + Collisions C14–C18)** | `[PROMISING]` | 5 multiplicative stacks (`Stacks 10–14`) and 5 destructive collision guardrails (`C14–C18`) verified live against Wave 9–12 `claim.json` contracts in `<5s` via `verifier-wave-9-to-12/verify.py` | Yes | Ready for coordinator merge from `verifier-wave-9-to-12/composition_addendum.md` into `knowledge/COMPOSITION.md` |
| **Wave 9 Hardcoded Wall-Clock & Heavy CPU Budgets in `verify.py`** | `[NOT PROMISING]` | `fsm-cfg-constrained-overhead/verify.py` failed hardcoded `assert elapsed < 20.0` at `70.19s` (despite `7/7` pytest PASS); `neural-pde-operator-lab/verify.py` timed out at `90.13s > 90s` (despite `10/10` pytest PASS) | Yes | Shared/contended CPU VM exposes fragile wall-clock assertions and `>30s` CPU verification scripts |
| **Wave 9 Pre-Canonical `claim.json` Dialect (4/19 Labs)** | `[NOT PROMISING]` | All 4 Wave 9 labs (`tool-graph-parallel-sched`, `neural-pde-operator-lab`, `fsm-cfg-constrained-overhead`, `multi-agent-routing-cascades`) omit strict `contribution.md` v1 keys (`claims`, `verify_command`, `audit_section`) in favor of `verified_claims`/`verified_metrics` | Yes | Semantically complete JSON, but requires dialect fallback until coordinator normalization |

## Reusable Verified Primitives (For Other Problems)
- **`verifier-wave-9-to-12/run_verifier.py`**: Comment-aware Lean 4.36.0 auditor (`strip_lean_comments` handling `--` and nested `/- ... -/` + theorem/`sorry`/`axiom` counting), canonical v1 `claim.json` & `SCHEMA.md` ledger validator, recursive `\x7fELF` scanner, and isolated subprocess runner (`verify.py` + `pytest` + `lean`).
- **`verifier-wave-9-to-12/proofs.lean`**: Pure Lean 4.36.0 `Init`-core meta-verification theorems (`composed_stack_soundness`, `multiplicative_speedup_bounds`, `graveyard_monotonicity_zero_goodput`, `lean_theorem_count_additivity`, `zero_sorry_invariant_append`, `collision_guardrail_budget_violation`).
- **`verifier-wave-9-to-12/composition_addendum.md`**: Ready-to-merge addendum extending `knowledge/COMPOSITION.md` with **Stacks 10–14** and **Collision Guardrails C14–C18**.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Embedding hardcoded wall-clock assertions (`assert elapsed < 20.0`) or `>90s` heavy numerical sweeps inside `verify.py` on shared CPU VMs (`fsm-cfg-constrained-overhead`, `neural-pde-operator-lab`).
  - **`breaks_at`:** `fsm-cfg-constrained-overhead/verify.py` line 323 fails at `70.19s > 20.0s` under VM CPU contention even though every algorithmic parity check (`0` mismatches across `19.37M` mask bits) and `7/7` pytest tests pass; `neural-pde-operator-lab/verify.py` exceeds the `90s` per-step verifier timeout (`90.13s`) despite `10/10` pytest tests passing in `6.17s`.
  - **`salvage`:** Both labs' underlying mathematical implementations and unit test suites (`17/17` combined pytest tests) pass cleanly; `verify.py` should gate on deterministic operation/FLOP/memory counts and exactness invariants rather than wall-clock `assert elapsed < T`, and keep CPU verification sweep sizes `<15s`.
  - **`closeness`:** Removing the hardcoded `elapsed < 20.0` wall-clock assertion in `fsm-cfg-constrained-overhead/verify.py` and adding a fast-verification problem size flag in `neural-pde-operator-lab/verify.py` will bring Waves 9–12 to `19/19 PASS`.
- **`kind`:** `gap`
  - **`strategy`:** Assuming all Wave 9–12 `claim.json` files conform strictly to the `contribution.md` v1 key set (`schema_version`, `lab`, `audit_section`, `verify_command`, `exactness_contract`, `claims`).
  - **`breaks_at`:** `4/19` labs (all 4 Wave 9 labs) use the pre-Wave-10 `verified_claims` / `verified_metrics` dialect, whereas `15/15` Wave 10–12 labs pass strict canonical v1 validation with `NOT_PROMISING` entries.
  - **`salvage`:** All `19/19` `claim.json` files are valid, semantically complete JSON contracts, and all `19/19` ledgers follow `knowledge/SCHEMA.md` with `95` structured graveyard `kind` entries.
  - **`closeness`:** A single coordinator schema-normalization pass on the 4 Wave 9 `claim.json` files achieves `19/19` strict canonical v1 compliance.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Coordinator merge of `verifier-wave-9-to-12/composition_addendum.md` into `knowledge/COMPOSITION.md` (appending Stacks 10–14 and Collisions C14–C18).
- [ ] Optional Loop-2 hardening of Wave 9 `fsm-cfg-constrained-overhead/verify.py` (remove wall-clock `assert elapsed < 20.0`) and `neural-pde-operator-lab/verify.py` (reduce CPU sweep size to `<20s`), plus normalizing the 4 Wave 9 `claim.json` files to strict canonical v1.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Verification (Waves 9–12):** `[Empirical Note — Promising]` Wave 13 independent verification (`verifier-wave-9-to-12`) confirmed **`15/15 PASS` (`100.0%`)** across all Wave 10–12 labs and **`15/15` Lean 4.36.0 proof files (`145` declared theorems, `0 sorry`, `0 custom axioms`)**, **`19/19` pytest suites (`223/223` tests)**, **`19/19` valid ledgers (`95` graveyard entries)**, and **`0` stray ELF binaries**, while flagging 2 Wave 9 `verify.py` CPU-budget failures (`fsm-cfg-constrained-overhead` hardcoded `20s` wall-clock assertion at `70.19s`; `neural-pde-operator-lab` `90s` timeout) and extending the composition map with **Stacks 10–14** and **Collision Guardrails C14–C18** plus **8 Lean 4.36.0 meta-theorems**.
