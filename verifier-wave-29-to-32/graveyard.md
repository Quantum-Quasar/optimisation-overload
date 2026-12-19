# Audit Graveyard — Flawed Verification Practices Avoided (`verifier-wave-29-to-32`)

The following four audit anti-patterns were explicitly rejected and engineered out of `audit.py` and `verify.py`.

## 1. `[NOT PROMISING]` Raw Regex Scanning Without Stripping Nested Lean 4 Comments
- **Failure Mode:** Running `re.findall(r"\bsorry\b|\baxiom\b|import Mathlib", raw_source)` directly on `proofs.lean` flags header comments such as `-- ZERO sorry, ZERO import Mathlib, ZERO custom axioms` as violations, causing widespread false failures across clean labs.
- **Breaks At:** Any `proofs.lean` with a single-line `--` or nested `/- /- ... -/ -/` doc-comment documenting its own zero-sorry guarantee.
- **Mitigation Adopted:** `strip_lean_comments()` in `audit.py` tracks string literals and arbitrary nesting depth of `/- ... -/` block comments before counting `sorry`, `import Mathlib`, `axiom`, and `theorem` declarations.

## 2. `[NOT PROMISING]` Substring Matching `file` Output Without Stripping the Path Prefix
- **Failure Mode:** Running `file <path>` and matching `ELF` across the full stdout line triggers false positives whenever a directory or filename contains the substring `elf` (e.g., `self-*` labs or helper files).
- **Breaks At:** Any path whose basename or parent directory contains `elf` (case-insensitive).
- **Mitigation Adopted:** `scan_stray_elf_binaries()` splits each `file --` output line on the first `:` to inspect only the magic description, and cross-checks raw `\x7fELF` 4-byte file headers directly.

## 3. `[NOT PROMISING]` Recursive Meta-Verifier Re-Execution (`O(N^2)` Audit Cascade)
- **Failure Mode:** Blindly executing `python3 verifier-wave-25-to-28/verify.py` inside `verifier-wave-29-to-32/audit.py` re-runs all 20 Wave 25–28 labs inside the Wave 29–32 sweep, compounding wall-clock latency across meta-verifier generations without adding new coverage.
- **Breaks At:** Depth $\ge 2$ meta-verifier chains (total runtime grows quadratically and risks timeout when paired with compute-heavy labs like `mup-maximal-update-param-transfer`).
- **Mitigation Adopted:** For `verifier-wave-25-to-28`, `audit.py` still runs a live `lean proofs.lean` compilation, doc check, and zero-ELF scan, while validating its persisted `audit_report.json` schema and conservation totals via `validate_nested_meta_report()`.

## 4. `[NOT PROMISING]` Unthrottled Parallel `verify.py` Execution With Default BLAS Threading
- **Failure Mode:** Launching all 19 `verify.py` scripts simultaneously with default OpenBLAS/OMP thread pools (`N_workers × N_cores` threads) causes severe CPU oversubscription and tail-latency spikes on matrix/optimizer labs (e.g., `mup-maximal-update-param-transfer`, `adamw-8bit-blockwise-quant-state`).
- **Breaks At:** `verify_workers >= 8` with unbounded `OPENBLAS_NUM_THREADS` on shared multi-core runners, pushing individual script runtimes past `35s` timeouts.
- **Mitigation Adopted:** Two-phase scheduling (`max_workers=8` for Phase 1 static/ELF/Lean checks; `verify_workers=4` with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, and `PYTHONDONTWRITEBYTECODE=1` for Phase 2).
