# Independent Verification Sweep — Waves 9–12 (`verifier-wave-9-to-12/`)

Wave 13 (Loop 9/10, Independent Verifier Wave 3) verification harness, Lean 4.36.0 meta-proof suite, and cross-wave composition/collision auditor covering all **19 labs created or upgraded in Waves 9–12** (including **all 15 Lean 4.36.0 proof files** from Waves 10–12).

## Headline Verification Summary (2026-12-18)

| Wave | Labs | Full PASS | `verify.py` PASS | `pytest` Suites (Tests) | Lean 4.36.0 PASS (Theorems) | Ledger Graveyard | Stray ELFs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wave 9** | 4 | **2/4** | 2/4 | **4/4** (35/35) | N/A | 16 | 0 |
| **Wave 10 (Loop-2 + Lean 4)** | 5 | **5/5** | 5/5 | **5/5** (105/105) | **5/5** (43 thms, 0 `sorry`) | 36 | 0 |
| **Wave 11 (Systems + Lean 4)** | 5 | **5/5** | 5/5 | **5/5** (42/42) | **5/5** (51 thms, 0 `sorry`) | 20 | 0 |
| **Wave 12 (Math/Algo + Lean 4)** | 5 | **5/5** | 5/5 | **5/5** (41/41) | **5/5** (51 thms, 0 `sorry`) | 23 | 0 |
| **Total (Waves 9–12)** | **19** | **17/19 (89.5%)** | **17/19** | **19/19 (223/223)** | **15/15 (145 thms, 0 `sorry`, 0 axioms)** | **95** | **0** |

**Wave 9 `verify.py` Audit Findings (2 CPU-Budget Failures, 0 Algorithmic Failures):**
- `fsm-cfg-constrained-overhead`: Passed `7/7` pytest tests (`26.61s`) and all mathematical parity checks inside `verify.py`, but failed a hardcoded wall-clock assertion (`assert elapsed < 20.0`, measured `70.19s` on shared CPU VM).
- `neural-pde-operator-lab`: Passed `10/10` pytest tests (`6.17s`), but `verify.py` exceeded the `90s` per-step timeout (`90.13s`).
- All 4 Wave 9 labs use the pre-Wave-10 `verified_claims`/`verified_metrics` `claim.json` dialect (valid JSON and semantically complete), while **15/15** Wave 10–12 labs strictly conform to `contribution.md` canonical v1 (`schema_version`, `lab`, `audit_section`, `verify_command`, `exactness_contract`, `claims`).

## Contents

- `run_verifier.py`: Automated independent verification runner auditing all 19 labs (`claim.json` v1 compliance, ledger structure & graveyard counts, `verify.py`, `pytest`, `/usr/bin/lean` with comment-stripped theorem/`sorry`/`axiom` checks, and recursive `\x7fELF` binary scan) and writing `verification_report.json`.
- `verify.py`: Fast (`<25s`, ~2s typical) self-verifier validating all deliverables, `verification_report.json` integrity, `proofs.lean`, and live quantitative invariants for **Stacks 10–14** and **Collision Guardrails C14–C18**.
- `proofs.lean` & `PROOFS.md`: 8 machine-checked Lean 4.36.0 meta-theorems (`0 sorry`, `0 custom axioms`) formalizing compositional stack soundness, multiplicative speedup bounds, graveyard zero-goodput monotonicity, Lean theorem-count additivity, and shared-budget collision necessity.
- `composition_addendum.md`: Ready-to-merge addendum for `knowledge/COMPOSITION.md` adding **Stacks 10–14** and **Collision Guardrails C14–C18**.
- `tests/test_verifier.py`: Unit and invariant test suite (`pytest`).
- `claim.json`: Strict canonical v1 verification contract.

## Reproduction Commands

```bash
# 1. Fast self-verifier + Lean 4 meta-proofs + live Stacks 10-14 / C14-C18 audit (<5s)
python3 verifier-wave-9-to-12/verify.py

# 2. Unit tests
pytest -q verifier-wave-9-to-12/tests

# 3. Machine-checked Lean 4.36.0 meta-proofs
/usr/bin/lean verifier-wave-9-to-12/proofs.lean

# 4. Full 19-lab isolated verification sweep (~475s)
python3 verifier-wave-9-to-12/run_verifier.py
```
