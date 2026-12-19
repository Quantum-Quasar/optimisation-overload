# Audit Graveyard — `[NOT PROMISING]` Meta-Verification Practices Avoided

## 1. `[NOT PROMISING]` Invoking Lab `verify.py` Scripts From Repo Root Instead of Lab Directory
- **Failure Mode:** Some self-contained labs invoke `lean proofs.lean` using a relative path inside `verify.py`. Running `subprocess.run([sys.executable, str(verify_path)], cwd=repo_root)` causes false failures (`frontier-opt-r1-alphaevolve-48mult-matmul` and `frontier-opt-r3-rope-relative-angle-folding`) even though both pass in ~1.1s from their own directory.
- **Breaks At:** Any lab whose `verify.py` references `proofs.lean` or local fixtures via relative paths.
- **Mitigation Adopted:** `run_lab_verify()` sets `cwd=str(repo_root / lab)` for every audited lab.

## 2. `[NOT PROMISING]` Scanning Sibling In-Flight Round 4 Directories During Parallel Execution
- **Failure Mode:** During Round 4 parallel execution, sibling `frontier-opt-r4-*` agents may be mid-write (e.g., partial `proofs.lean` or temporary files), causing non-deterministic race failures if a repo-wide scanner treats in-flight sibling directories as completed labs.
- **Breaks At:** Concurrent multi-agent waves writing to the same repository root.
- **Mitigation Adopted:** `scan_repo_wide_integrity()` audits all completed labs (Waves 1–33 + Frontier Rounds 1–3 + this verifier itself) while excluding sibling in-flight `frontier-opt-r4-*` directories.

## 3. `[NOT PROMISING]` Raw Regex Scanning Without Nested Lean 4 Comment Stripping
- **Failure Mode:** Matching `sorry`, `Mathlib`, or `axiom` on raw `proofs.lean` text flags header docstrings such as `-- ZERO sorry, ZERO import Mathlib, ZERO custom axioms` as violations.
- **Breaks At:** Any lab documenting its own formal purity guarantees in `--` or nested `/- ... -/` comments.
- **Mitigation Adopted:** `strip_lean_comments()` strips line comments and arbitrarily nested block comments while preserving string literals.

## 4. `[NOT PROMISING]` Unthrottled Parallel Execution With Default BLAS Thread Pools
- **Failure Mode:** Running 30 `verify.py` scripts simultaneously with unbounded OpenBLAS/OMP threads triggers severe CPU contention and timeouts on heavy linear-algebra labs (`frontier-opt-r1-monarch-fwht-structured-matmul`, `frontier-opt-r2-oss-e8-lattice-vector-quant`, `frontier-opt-r2-oss-modded-nanogpt-unet-skip`).
- **Breaks At:** `verify_workers >= 8` without single-threaded BLAS pinning.
- **Mitigation Adopted:** Two-phase scheduling (`max_workers=8` for Lean/static checks; `verify_workers=4` with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`, and `timeout_sec=60.0`).
