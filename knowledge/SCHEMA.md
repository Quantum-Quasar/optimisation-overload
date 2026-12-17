# Knowledge Architecture (`optimisation-overload`)
*(Inspired by the Left to Solve multi-agent research protocol: strict verification contracts, structured failure/graveyard registries, reusable verified primitives, and frontier boards.)*

To preserve a clean, conflict-free knowledge structure while 5–10+ autonomous research subagents run in parallel across loops, **subagents never edit `docs/AI Compute Optimization Audit.md` directly**. Instead, the repository is organized into four clean layers:

1. **Problem Implementation Directories (`<problem-slug>/`)**
   - Runnable code, proofs (`PROOFS.md`), benchmarks, unit/parity tests, and `README.md`.
   - **Verification Contract (`<problem-slug>/claim.json`)**: Machine-readable summary of exact verified claims (e.g., speedup intervals, exactness parity `0 mismatches` / `TVD = 0`, hardware/sim regime, and the exact command to reproduce them) so any independent Verifier agent can re-run and confirm.
2. **Structured Failure & Graveyard Registry (`knowledge/failures/<problem-slug>.json` or in the ledger)**
   - Every failed or non-promising pathway MUST be logged with five concrete fields so future loops never repeat dead ends unless they change the exact step that broke:
     - `kind`: `counterexample | false_step | gap | known_barrier | hardware_wall | regime_inversion | overhead_exceeds_gain | other`
     - `strategy`: The approach and its core idea.
     - `breaks_at`: The exact mathematical, numerical, or hardware step where it fails (with concrete numbers/thresholds, never vague).
     - `salvage`: What remains true and reusable (intermediate lemmas, kernels, bounds, or sub-components).
     - `closeness`: Special cases where it still holds, or the exact missing hypothesis/hardware change needed to revive it.
3. **Per-Problem Knowledge Ledgers (`knowledge/ledgers/<problem-slug>.md`)**
   - Synthesizes all pathways tested across loops with explicit `[PROMISING]`, `[MIXED]`, and `[NOT PROMISING]` verdicts, reusable **Verified Primitives** (lemmas/kernels/bounds other problems can import), and exact **Proposed Master-Audit Annotations**.
4. **Coordinator-Merged Frontier Board & Master Index (`knowledge/BOARD.md`, `knowledge/INDEX.md`, `docs/AI Compute Optimization Audit.md`)**
   - Updated deterministically by the coordinator after each wave:
     - `knowledge/BOARD.md`: Open frontier hypotheses, reductions, active/completed subgoals, and verification status across all problems.
     - `knowledge/INDEX.md`: Master table of all verified breakthroughs, reusable primitives, and graveyard dead ends.
     - `docs/AI Compute Optimization Audit.md`: Receives clean, conflict-free `[Empirical Note — Promising]` and `[Empirical Note — Not Promising / Falsified]` annotations linked back to the ledgers.

## Required Ledger Format (`knowledge/ledgers/<problem-slug>.md`)

```markdown
# Ledger: <Problem Title>
- **Directory:** `<problem-slug>/`
- **Audit Section(s):** e.g., `Section 4.5.1`
- **Verification Contract:** `<command>` (`PASS` / `FAIL`)
- **Last Updated:** Loop N (YYYY-MM-DD)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| ... | `[PROMISING]` / `[MIXED]` / `[NOT PROMISING]` | ... | ... | ... |

## Reusable Verified Primitives (For Other Problems)
- **`<Primitive Name>`**: Exact statement / bound / kernel + where it lives.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `...`
  - **`strategy`:** ...
  - **`breaks_at`:** ...
  - **`salvage`:** ...
  - **`closeness`:** ...

## Open Frontier (Reductions & Next Subgoals)
- [ ] ...

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section X.Y:** `[Empirical Note — Promising / Not Promising]` ...
```
