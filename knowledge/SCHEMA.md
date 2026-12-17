# Knowledge Ledger Schema (`optimisation-overload`)

To preserve clean knowledge structure while multiple autonomous research subagents run in parallel across loops, **subagents never edit `docs/AI Compute Optimization Audit.md` directly**. Instead:

1. Each problem owns a dedicated implementation directory `<problem-slug>/` (code, benchmarks, proofs, unit tests, `README.md`).
2. Each subagent writes or appends to its structured ledger at `knowledge/ledgers/<problem-slug>.md` using the schema below.
3. At each loop commit, the coordinator merges all ledgers into `knowledge/INDEX.md` and applies conflict-free `[Empirical Note — Promising]` / `[Empirical Note — Not Promising / Falsified]` annotations to `docs/AI Compute Optimization Audit.md`.

## Required Ledger Format (`knowledge/ledgers/<problem-slug>.md`)

```markdown
# Ledger: <Problem Title>
- **Directory:** `<problem-slug>/`
- **Audit Section(s):** e.g., `Section 4.5.1`
- **Last Updated:** Loop N (YYYY-MM-DD)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| ... | `[PROMISING]` / `[MIXED]` / `[NOT PROMISING]` | ... | ... | ... |

## Promising Pathways (Verified)
- ...

## Dead Ends & Non-Promising Pathways (Do Not Repeat Without Changing Premise)
- ...

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section X.Y:** `[Empirical Note — Promising / Not Promising]` ...
```
