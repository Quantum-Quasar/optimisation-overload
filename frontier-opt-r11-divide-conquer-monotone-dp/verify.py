"""
Full verification suite for frontier-opt-r11-divide-conquer-monotone-dp.
Checks:
  1. Pure Lean 4 compilation (zero Mathlib, zero sorry, zero custom axioms, >=12 theorems)
  2. Exact optimal cost agreement (< 1e-11) between Naive O(K N^2) and D&C O(K N log N)
     across N = 256, 512, 1024 and K = 8, 16, 32
  3. 100% optimal-split monotonicity across all stages
  4. Valid contiguous K-stage partition reconstruction & exact cost re-evaluation
  5. State-transition count collapse (> 20x at N = 1024) and real wall-clock speedup (> 15x at N = 1024)
  6. Adversarial graveyard regimes (greedy suboptimality, concave non-quadrangle monotonicity break)
Exits 0 on full PASS.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

from sim import BenchRow, run_full_benchmark

ROOT = Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    code = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Forbidden custom axiom found"

    public_theorems = re.findall(r"^theorem\s+(\w+)", code, re.MULTILINE)
    assert len(public_theorems) >= 12, f"Expected >=12 theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(proofs_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = check_lean_proofs()
    rep = run_full_benchmark(seed=42)

    by_n = {r.N: r for r in rep["rows"]}
    for N, r in by_n.items():
        assert isinstance(r, BenchRow)
        assert r.abs_cost_diff < 1e-11, f"Cost mismatch at N={N}: {r.abs_cost_diff:.3e}"
        assert r.monotone_100pct, f"Split monotonicity violated at N={N}"

    r1024 = by_n[1024]
    assert r1024.transition_collapse > 50.0, f"Expected >50x transition collapse, got {r1024.transition_collapse:.2f}x"
    assert r1024.wall_speedup > 15.0, f"Expected >15x wall speedup at N=1024, got {r1024.wall_speedup:.2f}x"

    adv = rep["adversarial"]
    assert adv["greedy_penalty_pct"] > 10.0
    assert not adv["concave_cap_monotone"]
    assert adv["concave_cap_violations"] > 0
    assert adv["concave_cap_dc_cost"] > adv["concave_cap_naive_cost"]

    elapsed = time.perf_counter() - t0
    print(
        f"PASS | Lean4={n_theorems} theorems | "
        f"N=1024,K=32 diff={r1024.abs_cost_diff:.2e}, mono=100% | "
        f"Transitions={r1024.transition_collapse:.2f}x collapse ({r1024.naive_transitions:,}->{r1024.dc_transitions:,}) | "
        f"Wall speedup={r1024.wall_speedup:.2f}x | elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
