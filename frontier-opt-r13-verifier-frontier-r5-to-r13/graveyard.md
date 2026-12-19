# Graveyard: Rejected Naive Meta-Verifier & Repository Audit Designs

This file documents three meta-verification pitfalls that cause false positives, missed binary pollution, or flaky CI runs when auditing large Lean 4 + Python research repositories.

## 1. `[NOT PROMISING]` Naive Regex Purity Scanning Without Lean 4 Comment Stripping
- **Idea:** Run `grep -E "sorry|axiom|Mathlib" proofs.lean` directly on raw source files.
- **Exact Failure Mode:** Nearly every lab documents its hygiene guarantee in its file header comment (`/- ... ZERO import Mathlib, ZERO sorry, ZERO custom axiom ... -/`), causing a naive regex scanner to report **100% false-positive purity failures** across all 90 Round 5–13 labs! Even worse, simple non-nested regexes (`/-.*?-/` with `DOTALL`) break on Lean 4's **nested** block comments (`/- outer /- inner -/ sorry -/`).
- **Mitigation:** `sim.strip_lean_comments` uses a deterministic character-level state machine tracking nested `block_depth`, line comments `--`, and string literals `"..."`, verified directly by unit tests in `test_meta_verifier_r5_r13.py`.

## 2. `[NOT PROMISING]` Skipping Binary Magic-Byte Scans (`\x7fELF`)
- **Idea:** Rely only on filename extensions (`.o`, `.so`, `.out`) or `.gitignore` to verify repository cleanliness.
- **Exact Failure Mode:** Extensionless compiled C/Rust/Lean binaries (`./bench`, `./a.out` renamed, or stray compiler outputs) slip past extension filters and bloat repositories by megabytes.
- **Mitigation:** `sim.find_elf_binaries` reads the 4-byte magic header (`b"\x7fELF"`) of every non-`.git` file, certifying **`0` stray ELF binaries** across all 265 Lean labs and the entire repository.

## 3. `[NOT PROMISING]` Re-Running All 90 Full Lean + Pytest Suites Under Parallel CPU Contention
- **Idea:** Have the meta-verifier invoke `lean` + `pytest` serially or in parallel across all 90 labs inside `verify.py` (`90 x ~6s = ~9 minutes` serialized, or severe CPU thrashing and wall-clock benchmark flakiness when run concurrently with other agents).
- **Exact Failure Mode:** Wall-clock timing assertions in individual labs become noisy under 10-way parallel CPU contention, and meta-verification exceeds the `< 10s` fast-audit budget.
- **Mitigation:** Each round lab compiles its own `proofs.lean` and passes its own `verify.py` + `pytest` independently; the meta-verifier compiles its own `proofs.lean` (`< 1s`) and performs an exhaustive, deterministic static purity, theorem-count, structure, and ELF audit across all 90 R5–R13 labs and all 265 repository Lean labs in **`< 2 seconds`**.
