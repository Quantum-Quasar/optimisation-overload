"""Verification suite for Granlund-Montgomery / Barrett DivMod (`frontier-opt-r6-oss-inductor-barrett-divmod`).

Verifies:
  1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly, >= 10 theorems,
     ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.
  2. Exhaustive bit-exact equivalence across ALL `n in [0, 2^20)` for all 9 canonical tensor strides
     (`d = 3, 7, 12, 48, 96, 128, 384, 1024, 128256` -> 9,437,184 `(n, d)` pairs, 0 errors).
  3. 4D tensor index unraveling bit-exactness (0 mismatches) + 5.5x latency / 8.0x SM throughput speedup.
  4. Graveyard FP32 reciprocal failure at `n = 16,777,202`.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    CANONICAL_STRIDES,
    EXHAUSTIVE_N_LIMIT,
    demonstrate_naive_fp32_reciprocal_failure,
    exhaustive_verify_divisors,
    verify_4d_tensor_unravel,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def verify_lean_proofs() -> int:
    lean_file = ROOT / "proofs.lean"
    assert lean_file.exists(), "proofs.lean missing"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden `sorry` found in proofs.lean"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom `axiom` found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(lean_file)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_barrett_claims() -> tuple[int, float, float]:
    results = exhaustive_verify_divisors(CANONICAL_STRIDES, EXHAUSTIVE_N_LIMIT)
    assert len(results) == len(CANONICAL_STRIDES)
    total_pairs = 0
    for r in results:
        assert r.q_mismatches == 0, f"Quotient mismatch for d={r.d}"
        assert r.r_mismatches == 0, f"Remainder mismatch for d={r.d}"
        total_pairs += r.n_tested

    u = verify_4d_tensor_unravel((8, 12, 48, 96))
    assert u.mismatches == 0
    assert u.latency_speedup_x >= 5.0
    assert u.throughput_speedup_x >= 7.5

    bad_n = demonstrate_naive_fp32_reciprocal_failure(d=3)
    assert bad_n == 16777202, f"Expected FP32 failure at 16777202, got {bad_n}"

    return total_pairs, u.latency_speedup_x, u.throughput_speedup_x


def main() -> int:
    n_theorems = verify_lean_proofs()
    total_pairs, lat_spd, thr_spd = verify_barrett_claims()
    print(
        f"PASS: {n_theorems} Lean 4 theorems verified | "
        f"{total_pairs:,d} exhaustive (n, d) divmods verified (0 errors) | "
        f"4D unravel: {lat_spd:.2f}x latency speedup, {thr_spd:.2f}x SM throughput speedup"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
