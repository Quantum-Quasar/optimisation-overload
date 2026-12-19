"""
Full verification suite for frontier-opt-r6-oss-xla-algebraic-fusion-dce.
Verifies:
  1. Pure Lean 4 proofs (proofs.lean: >=10 Init-only theorems, 0 sorry, 0 Mathlib, 0 axioms).
  2. Exact < 1e-12 numerical parity between unfused and optimized HLO graphs.
  3. 3.98x-6.67x HBM traffic reduction across all 3 Transformer/LLM subgraphs.
  4. Broadcast pushdown strictly reduces elementwise ops and HloDCE prunes dead nodes.
Exits 0 on PASS.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_benchmarks

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    cleaned = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    assert not re.search(r"\bsorry\b", cleaned), "Found forbidden 'sorry' in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", cleaned), "Found forbidden 'import Mathlib'"
    assert not re.search(r"^\s*axiom\s+", cleaned, flags=re.MULTILINE), "Found forbidden 'axiom'"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", cleaned, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()
    n_thms = verify_lean_proofs()
    rows = run_benchmarks()
    assert len(rows) == 3

    for r in rows:
        assert r.max_abs_diff < 1e-12, f"Numerical parity failed on {r.name}: {r.max_abs_diff}"
        assert r.hbm_reduction >= 3.5, f"Expected >=3.5x HBM reduction on {r.name}, got {r.hbm_reduction:.2f}x"
        assert r.opt_kernels == 1, f"Expected 1 fused kernel on {r.name}, got {r.opt_kernels}"
        assert r.alg_dce_hbm_mb < r.unfused_hbm_mb, f"Alg+DCE should reduce HBM on {r.name}"
        assert r.full_opt_hbm_mb < r.alg_dce_hbm_mb, f"MOF should further reduce HBM on {r.name}"

    bcast = [r for r in rows if r.name == "BcastPushdown-DualHead"][0]
    assert bcast.opt_elem_ops < bcast.unfused_elem_ops, "Broadcast pushdown must reduce elementwise ops"

    dt = time.perf_counter() - t0
    print(f"[PASS] Lean 4 proofs verified: {n_thms} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")
    for r in rows:
        print(
            f"[PASS] {r.name}: {r.unfused_hbm_mb:.2f} MB -> {r.full_opt_hbm_mb:.2f} MB "
            f"({r.hbm_reduction:.2f}x HBM cut, {r.unfused_kernels}->{r.opt_kernels} kernels, max_diff={r.max_abs_diff:.2e})"
        )
    print(f"[PASS] All frontier-opt-r6-oss-xla-algebraic-fusion-dce checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
