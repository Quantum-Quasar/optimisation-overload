# Graveyard: Flawed Audit Practices Avoided (`verifier-wave-25-to-28`)

Every flawed verification pattern below was explicitly avoided in `audit.py`.

## 1. Recursive Re-Execution of Nested Meta-Verifiers (`O(N^2)` Audit Blowup)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Blindly executing `python3 verifier-wave-20-to-24/verify.py` inside the Wave 25–28 sweep, which in turn re-runs all 25 Wave 20–24 labs (including `verifier-wave-17-to-19/verify.py`, which re-runs 15 Wave 17–19 labs).
- **`breaks_at`:** Nested verifier depth `>= 2` — re-executing `verifier-wave-20-to-24/verify.py` alone adds `~36s` of redundant wall-clock time and pushes the Wave 25–28 sweep over its `<45s` budget while risking CPU oversubscription.
- **`salvage`:** Compile `verifier-wave-20-to-24/proofs.lean` live and validate its structured `verifier-wave-20-to-24/audit_report.json` witness (formalized in `proofs.lean::nested_meta_verifier_soundness`), keeping the full 20-lab sweep at `~25s`.
- **`closeness`:** Implemented in `audit.py::validate_nested_meta_report`.

## 2. Raw Regex Matching Lean 4 Comments (`sorry` / `Mathlib` / `axiom` False Positives)
- **`kind`:** `false_step`
- **`strategy`:** Scanning raw `proofs.lean` text for `sorry`, `import Mathlib`, or `axiom` without stripping `--` line comments and nested `/- ... -/` block comments.
- **`breaks_at`:** Any file whose header docstring declares `"ZERO sorry, ZERO import Mathlib, ZERO custom axioms"` fails with a 100% false-positive rate despite compiling cleanly.
- **`salvage`:** Single-pass comment-stripping lexer (`strip_lean_comments`) preserving strings and nested block-comment depth before running line-anchored regex checks.
- **`closeness`:** Implemented in `audit.py::strip_lean_comments` and verified in `test_comment_stripping_prevents_false_positives`.

## 3. Filename-Unstripped `file | grep -i ELF` Binary Scanning
- **`kind`:** `counterexample`
- **`strategy`:** Running `file <path> | grep -iE "ELF|shared object"` without stripping the `<filename>:` prefix.
- **`breaks_at`:** Any path containing the substring `"elf"` (such as `self-speculative-layer-skipping/`) triggers 100% false-positive ELF rejections on plain-text source files.
- **`salvage`:** Split `file` output on `:` to inspect only the description string, cross-checked against the 4-byte `\x7fELF` magic header.
- **`closeness`:** Implemented in `audit.py::scan_stray_elf_binaries`.

## 4. Unthrottled Parallel Subprocess Execution Without BLAS Thread Pinning
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Launching 8+ concurrent NumPy/BLAS + Lean `verify.py` subprocesses with default multi-threaded OpenBLAS/OMP settings.
- **`breaks_at`:** Concurrent thread oversubscription stretches fast `3s` verification scripts past `20s..35s`, causing spurious timeout failures on labs with internal wall-clock assertions.
- **`salvage`:** Two-phase scheduling (Phase 1: parallel static checks + Lean 4 compilation across 8 workers; Phase 2: throttled `verify_workers=4` with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`).
- **`closeness`:** Implemented in `audit.py::run_wave_25_28_audit`.
