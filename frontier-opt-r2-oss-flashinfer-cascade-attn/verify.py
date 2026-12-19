"""Verification suite for FlashInfer Cascade Attention (`frontier-opt-r2-oss-flashinfer-cascade-attn`).

Verifies:
  1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly, >= 8 theorems,
     ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.
  2. Exact FP64 numerical equivalence (`< 1e-12`) for 2-level & 3-level Cascade Attention
     and left/right associative merge order, plus `-inf` empty-state NaN guard.
  3. Exact KV HBM traffic reduction (up to 26.4x total / 128x shared-prefix at B=128)
     and H100 SXM decode attention latency speedup across B=1..128.
  4. Graveyard failure thresholds (B=1 merge-overhead slowdown, G=B 3-level slowdown).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import run_batch_sweep, verify_numerical_equivalence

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
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(lean_file)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_cascade_claims() -> tuple[dict[str, float], dict[str, float]]:
    eq = verify_numerical_equivalence(seed=42)
    assert eq["max_err_2level_out"] < 1e-12
    assert eq["max_err_2level_lse"] < 1e-12
    assert eq["max_err_3level_out"] < 1e-12
    assert eq["max_err_3level_lse"] < 1e-12
    assert eq["max_err_assoc_lr"] < 1e-12
    assert eq["empty_guard_ok"] == 1.0

    sweep = run_batch_sweep()
    b1 = sweep[0]
    b4 = sweep[2]
    b128 = sweep[-1]

    # Graveyard check: at B=1, cascade is slower than standard due to merge kernel overhead
    assert b1.batch_size == 1 and b1.cas2_speedup_x < 1.0 and b1.cas3_speedup_x < 1.0
    # Graveyard check: at B=4 with G=4 groups (1 query/group), 3-level is slower than standard
    assert b4.batch_size == 4 and b4.cas3_speedup_x < 1.0

    # High-batch headline check (B=128)
    assert b128.batch_size == 128
    assert b128.cas2_hbm_reduction_x >= 25.0
    assert b128.cas2_speedup_x >= 20.0
    assert b128.cas3_hbm_reduction_x >= 20.0
    assert b128.cas3_speedup_x >= 15.0

    perf = {
        "b128_cas2_hbm_red": b128.cas2_hbm_reduction_x,
        "b128_cas2_speedup": b128.cas2_speedup_x,
        "b128_cas3_hbm_red": b128.cas3_hbm_reduction_x,
        "b128_cas3_speedup": b128.cas3_speedup_x,
    }
    return eq, perf


def main() -> int:
    n_theorems = verify_lean_proofs()
    eq, perf = verify_cascade_claims()
    print(
        f"PASS: {n_theorems} Lean 4 theorems verified | "
        f"FP64 max err (2L={eq['max_err_2level_out']:.2e}, 3L={eq['max_err_3level_out']:.2e}) | "
        f"B=128 2L: {perf['b128_cas2_hbm_red']:.2f}x HBM red, {perf['b128_cas2_speedup']:.2f}x speedup | "
        f"3L: {perf['b128_cas3_hbm_red']:.2f}x HBM red, {perf['b128_cas3_speedup']:.2f}x speedup"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
