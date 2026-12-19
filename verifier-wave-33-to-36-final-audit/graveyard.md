# Graveyard: Rejected & Failed Meta-Auditor Designs

---

## 1. `Raw-Regex-Unstripped-Audit` (Scanning Raw `proofs.lean` Without Comment Stripping)
- **Design:** Run `grep -E "sorry|Mathlib|axiom"` directly on raw `proofs.lean` files.
- **Failure Mode:** **100% false-positive failure rate** across Waves 33–35 (`14/14` labs falsely flagged as failing!) because every lab's header comment explicitly documents `"Zero Mathlib, zero sorry, zero custom axioms"`.
- **Fix:** Strip nested/block `/- ... -/` and line `-- ...` comments before scanning (`strip_lean_comments` in `sim.py`), verified by `test_comment_stripper_ignores_docstrings_and_catches_real_violations`.

## 2. `Cached-JSON-Only-Audit` (Trusting Prior `audit_report.json` Without Live `lean` Compilation)
- **Design:** Parse stale summary JSON/README tables instead of invoking `/home/spark/.elan/bin/lean` live on each `proofs.lean`.
- **Failure Mode:** Misses post-hoc edits, syntax regressions, or silent Lean toolchain incompatibilities (`single_lab_regression_detected` in `proofs.lean` cannot trigger without live re-execution).
- **Fix:** Compile all 14 Wave 33–35 `proofs.lean` files live via `/home/spark/.elan/bin/lean` using a 4-worker thread pool (`~5–7s` wall time).

## 3. `Extension-Only-ELF-Scan` (Checking Filenames Instead of Magic Bytes)
- **Design:** Flag stray binaries only by checking extensions like `.o`, `.so`, or `.out`.
- **Failure Mode:** Completely misses extensionless compiled binaries (e.g., `gcc main.c -o bench`) or Lean native executables.
- **Fix:** Read the first 4 bytes of every regular file and check for exact ELF magic `\x7fELF` (`count_stray_elfs` in `sim.py`, verified by `test_elf_detector_catches_elf_magic_and_ignores_text`).

## 4. `Sequential-Single-Thread-Full-Repo-Compile` (Serially Compiling All 135+ Labs in `verify.py`)
- **Design:** Invoke `/home/spark/.elan/bin/lean` sequentially on all 135+ historical labs inside every `verify.py` run.
- **Failure Mode:** Exceeds `160–220s` CPU wall time, blowing past the `<20s` verification budget and timing out CI/pytest suites.
- **Fix:** Run live parallel Lean 4 compilation on all 14 Wave 33–35 target labs (`~5–7s`) + fast static purity, theorem-count, test-coverage, and ELF-magic scan across all `135` repository labs (`<0.4s`).
