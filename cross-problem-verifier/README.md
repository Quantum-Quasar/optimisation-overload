# Cross-Problem Verifier & Composition Auditor (`cross-problem-verifier/`)

Independent verification harness and quantitative cross-problem composition auditor for the 13 completed research labs in `optimisation-overload`.

## Contents

- `run_verification.py`: Discovers and executes each of the 13 completed labs' verification contracts (`claim.json` or fallback test discovery) with per-command timeouts, validates `claim.json` schemas and ledger presence, flags hardware/runtime caveats transparently, and writes `verification_report.json`.
- `verification_report.json`: Machine-readable report of the latest independent verification pass across all 13 labs, including exact runtimes, parsed metrics, flags, and pre-backfill audit findings.
- `composition_audit.py`: Reads verified `claim.json` contracts across all 13 labs and quantitatively audits 3 synergistic multi-lab stacks (Inference Decode, Pre-Training, Agentic/RLVR) and 5 destructive resource/algorithmic collisions (`C1–C5`), backing `knowledge/COMPOSITION.md`.
- `claim.json`: Machine-readable verification contract for this verifier directory.

## Quick Reproduction

```bash
# 1. Run quantitative cross-problem composition & collision checks (<1s)
python3 cross-problem-verifier/composition_audit.py

# 2. Run independent verification across all 13 completed labs (~3.5 min total)
python3 cross-problem-verifier/run_verification.py
```

Set `VERIFY_TIMEOUT_SEC=120` (default) to adjust per-command timeouts. Note that `hybrid-wand-bounds/test_exactness.py` evaluates 30,240+ exact top-$k$ queries in Python and takes `~79–95s` on a 2-vCPU KVM VM.
