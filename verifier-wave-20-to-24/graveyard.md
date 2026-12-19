# Graveyard: Flawed Audit Practices Avoided (`verifier-wave-20-to-24`)

Every flawed verification pattern below was empirically reproduced or encountered during multi-wave sweeps and explicitly eliminated in `audit.py`.

## 1. Raw Regex Matching Lean 4 Comments (`sorry` / `Mathlib` / `axiom` False Positives)
- **`kind`:** `false_step`
- **`strategy`:** Running `grep -E "sorry|import Mathlib|^axiom"` directly on raw `proofs.lean` text without stripping `--` line comments and nested `/- ... -/` block comments.
- **`breaks_at`:** Any `proofs.lean` header docstring stating `"ZERO sorry, ZERO import Mathlib, ZERO custom axioms"` triggers an immediate 100% false-positive rejection even when the compiled file has zero admitted goals or external imports.
- **`salvage`:** A single-pass state-machine lexer (`strip_lean_comments`) tracking string literals and nested `/- ... -/` depth preserves line numbers while stripping all comments before regex inspection.
- **`closeness`:** Fixed directly in `audit.py::strip_lean_comments` and unit-tested in `test_comment_stripping_prevents_false_positives`.

## 2. Filename-Unstripped `file | grep -i ELF` Binary Scanning
- **`kind`:** `counterexample`
- **`strategy`:** Running `find <lab> -type f -exec file {} + | grep -iE "ELF|shared object"` without stripping the `<filename>:` prefix emitted by `file`.
- **`breaks_at`:** Any directory or filename containing the substring `"elf"` (e.g., `self-speculative-layer-skipping/`) produces a 100% false-positive ELF failure on every plain-text Python, Markdown, and Lean file inside it.
- **`salvage`:** Splitting each `file` line on `:` and inspecting only the file-type description — cross-checked against the 4-byte `\x7fELF` magic header — preserves 100% true-positive binary detection with 0 filename false positives.
- **`closeness`:** Fixed in `audit.py::scan_stray_elf_binaries`.

## 3. Unbounded Parallel `verify.py` Subprocess Oversubscription
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Launching 8+ heavy NumPy/BLAS + Lean `verify.py` scripts concurrently without pinning BLAS threads (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) or throttling verify-script concurrency.
- **`breaks_at`:** At `max_workers=8` with unpinned BLAS threads across Waves 20–24, CPU oversubscription stretches `kv-cache-lowrank-eigen-compress`, `bitnet-158-training-dynamics`, and `silent-data-corruption-checksum` past `20s..35s`, causing false-negative timeouts and tripping internal `<20s` wall-clock assertions (even though `bitnet-158-training-dynamics/verify.py` finishes in `3.57s` uncontended).
- **`salvage`:** Two-phase scheduling (Phase 1: parallel static scans + Lean compilation across 8 workers; Phase 2: throttled `verify_workers=4` with `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` / `PYTHONDONTWRITEBYTECODE=1`) achieves **25/25 PASS in ~37s** with zero contention failures.
- **`closeness`:** Directly implemented in `audit.py::run_wave_20_24_audit`.

## 4. Trusting Stale Summaries or Single-Schema Graveyard Paths
- **`kind`:** `gap`
- **`strategy`:** Copying prior wave counts from `README.md`/`claim.json` without re-executing `lean` and `verify.py`, or assuming every lab stores its graveyard at `<lab>/graveyard.md`.
- **`breaks_at`:** Waves 20–21 (10/25 labs) store structured graveyards in `knowledge/ledgers/<lab>.md`, while Waves 22–24 (15/25 labs) store them in `<lab>/graveyard.md` — a rigid single-path check falsely fails 40% of Waves 20–24, and trusting stale summaries misses regressions introduced by later environment changes.
- **`salvage`:** Live execution of both `/home/spark/.elan/bin/lean proofs.lean` and `python3 <lab>/verify.py` paired with dual-path graveyard resolution (`<lab>/graveyard.md` or `knowledge/ledgers/<lab>.md`) verifies ground truth on every run.
- **`closeness`:** Implemented in `audit.py::audit_single_lab`.
