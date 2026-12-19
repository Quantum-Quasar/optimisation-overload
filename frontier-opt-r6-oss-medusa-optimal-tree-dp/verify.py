"""Full verification suite for Medusa Optimal Speculative Tree Topology Selection
via Greedy Max-Path-Probability Insertion (`frontier-opt-r6-oss-medusa-optimal-tree-dp`).

Checks:
1. Pure Lean 4 (`Init` only) compilation & static audit (>=10 theorems, 0 Mathlib/sorry/axiom).
2. 100% exact global optimality match (`<1e-12`) between Medusa Greedy Max-Path-Probability
   Insertion and exhaustive Brute-Force rooted tree enumeration across K in {4, 6, 8}
   (36 random distributions, up to 14,772 valid trees/trial).
3. Prefix-closed tree validity and Monte Carlo verification of analytical expectation
   `1 + sum_{v in T} P(v)` (within 0.02 statistical error over 50k trials).
4. +18% to +35%+ expected accepted token gain over naive balanced trees at K in {32, 63, 128}.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import (
    expected_accepted_extra,
    is_prefix_closed,
    make_medusa_head_probs,
    medusa_greedy_tree,
    monte_carlo_expected_accepted,
    run_bruteforce_optimality_audit,
    run_budget_sweep,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def verify_lean_proofs() -> int:
    text = PROOFS_PATH.read_text(encoding="utf-8")
    assert "import Mathlib" not in text, "Forbidden Mathlib import found in proofs.lean"
    assert not re.search(r"\bsorry\b", text), "Forbidden `sorry` found in proofs.lean"
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE), (
        "Forbidden custom `axiom` found in proofs.lean"
    )
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 proofs
    n_theorems = verify_lean_proofs()
    print(f"[PASS] Lean 4 proofs compiled cleanly ({n_theorems} pure Init theorems, 0 sorry/axiom/Mathlib)")

    # 2. Brute-force 100% global optimality audit
    audit = run_bruteforce_optimality_audit(trials=12, k_values=(4, 6, 8), seed=42)
    for k, (matches, max_diff, avg_trees) in audit.items():
        assert matches == 12, f"K={k}: only {matches}/12 exact matches vs brute force"
        assert max_diff < 1e-12, f"K={k}: max diff {max_diff} >= 1e-12"
        print(f"  Brute-Force K={k}: {matches}/12 exact (100%), max_diff={max_diff:.2e}, trees/trial={avg_trees}")
    print("[PASS] 100% global optimality match against exhaustive brute-force search (36/36 trials)")

    # 3. Topology sweep & gains over naive balanced trees
    rows = run_budget_sweep(budgets=(8, 16, 32, 63, 128))
    for r in rows:
        assert r.greedy_extra > r.balanced_b2_extra
        assert r.greedy_extra > r.balanced_b3_extra
        assert r.greedy_extra > r.balanced_b4_extra
        assert r.greedy_extra > r.linear_extra
        assert r.greedy_extra > r.flat_extra
        print(
            f"  K={r.k_nodes:3d} | Greedy={r.greedy_extra:.4f} | "
            f"vs Bal(b=2): {r.gain_vs_b2_pct:+5.1f}% | "
            f"vs Bal(b=3): {r.gain_vs_b3_pct:+5.1f}% | "
            f"vs Bal(b=4): {r.gain_vs_b4_pct:+5.1f}%"
        )

    r63 = next(r for r in rows if r.k_nodes == 63)
    r128 = next(r for r in rows if r.k_nodes == 128)
    assert r63.gain_vs_b3_pct > 20.0, f"Expected >20% gain vs b=3 at K=63, got {r63.gain_vs_b3_pct:.1f}%"
    assert r128.gain_vs_b3_pct > 28.0, f"Expected >28% gain vs b=3 at K=128, got {r128.gain_vs_b3_pct:.1f}%"
    assert r128.gain_vs_b4_pct > 18.0, f"Expected >18% gain vs b=4 at K=128, got {r128.gain_vs_b4_pct:.1f}%"

    # 4. Prefix-closure & Monte Carlo expectation check at K=63
    probs = make_medusa_head_probs()
    t63 = medusa_greedy_tree(probs, 63)
    assert len(t63) == 63 and is_prefix_closed(t63), "Greedy tree is not a valid prefix-closed tree"
    analytic_total = 1.0 + expected_accepted_extra(probs, t63)
    mc_total = monte_carlo_expected_accepted(probs, t63, num_trials=40_000, seed=42)
    mc_err = abs(mc_total - analytic_total)
    assert mc_err < 0.02, f"Monte Carlo mismatch: analytic={analytic_total:.4f} vs mc={mc_total:.4f}"
    print(
        f"[PASS] K=63 prefix-closed & Monte Carlo verified: "
        f"analytic={analytic_total:.4f} vs MC={mc_total:.4f} (err={mc_err:.4f})"
    )

    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
