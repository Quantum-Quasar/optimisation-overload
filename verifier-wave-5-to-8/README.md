# Independent Verification Sweep — Waves 4–8 (`verifier-wave-5-to-8/`)

Independent verification harness and cross-wave composition/collision auditor covering all **25 labs from Waves 4–8 (Labs #14–38)** in `optimisation-overload`.

## Contents

- `run_verifier.py`: Validates `claim.json` schema completeness, required files (`README.md`, `claim.json`, `verify.py`, `knowledge/ledgers/<slug>.md`), and stray ELF binaries across all 25 labs; runs each lab's verification contract in an isolated subprocess (90s/lab timeout; checks `cross-problem-verifier` non-recursively via `composition_audit.py` + saved report integrity); writes `verification_report.json`.
- `verify.py`: Fast (`<1s`) contract & quantitative composition verifier auditing `verification_report.json` (25/25 PASS, 0 stray ELFs) and asserting all live numerical invariants for **Stacks 4–9** and **Collisions C6–C13** directly against the 25 labs' `claim.json` files.
- `verification_report.json`: Machine-readable report of the latest 25-lab sweep (`25/25 PASS`, `112.48s` total, `0` failures, `0` timeouts, `0` stray ELFs).
- `COMPOSITION_ADDENDUM.md`: Cross-wave composition addendum extending `knowledge/COMPOSITION.md` with **Stacks 4–9** and destructive collision guardrails **C6–C13**.
- `claim.json`: Canonical v1 verification contract for this verifier.

## Quick Reproduction

```bash
# 1. Fast contract & cross-wave composition invariant audit (<1s)
python3 verifier-wave-5-to-8/verify.py

# 2. Full 25-lab isolated subprocess verification sweep (~112s)
python3 verifier-wave-5-to-8/run_verifier.py
```

Set `VERIFY_TIMEOUT_SEC=90` (default) to adjust the per-lab timeout.
