#!/usr/bin/env python3
"""
Standalone verification suite for Fiedler Laplacian Eigenvector Spectral Graph Bisection.
Verifies:
  1. Pure Lean 4 Init proofs (no Mathlib, no sorry, no custom axioms, >= 12 theorems).
  2. Exact Laplacian quadratic-form identity |x^T L x - 4 * cut(S, V \ S)| < 1e-11.
  3. Fiedler vector orthogonality |v_2^T 1| / sqrt(N) < 1e-12 and lambda_2 > 0 on connected graphs.
  4. Cheeger inequality: lambda_2(L_sym) / 2 <= phi(S_sweep) <= sqrt(2 * lambda_2(L_sym)).
  5. >= 3x inter-GPU communication-cut reduction vs contiguous and random baselines across all
     N = 256, 1024 SBM and 2D mesh computation graphs (k = 2, 4, 8 GPUs).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import time

from sim import run_benchmark

LEAN_BIN = "/home/spark/.elan/bin/lean"
ROOT = pathlib.Path(__file__).resolve().parent


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")

    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    no_comments = re.sub(r"--.*", "", no_block)

    assert "import Mathlib" not in no_comments, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", no_comments), "sorry forbidden"
    assert not re.search(r"\baxiom\b", no_comments), "custom axiom forbidden"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", no_comments, flags=re.M)
    assert len(theorems) >= 12, f"Expected >= 12 public theorems, found {len(theorems)}"

    res = subprocess.run(
        [LEAN_BIN, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean compilation failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def main() -> None:
    t0 = time.perf_counter()

    n_thms = check_lean_proofs()
    print(f"[PASS] Lean 4 proofs verified ({n_thms} public Init theorems, 0 sorry, 0 custom axioms)")

    rows = run_benchmark()
    assert len(rows) == 10

    min_vs_contig = min(r.red_vs_contig for r in rows)
    max_vs_contig = max(r.red_vs_contig for r in rows)
    min_vs_random = min(r.red_vs_random for r in rows)
    max_vs_random = max(r.red_vs_random for r in rows)
    max_quad_err = max(r.quad_err for r in rows)
    max_orth_err = max(r.orth_err for r in rows)

    for r in rows:
        assert r.lam2_unnorm > 0.0, f"Expected lambda_2 > 0 on connected {r.graph_name}"
        assert r.quad_err < 1e-11, f"Quad-form 4*cut mismatch: {r.quad_err}"
        assert r.orth_err < 1e-12, f"Fiedler orthogonality error: {r.orth_err}"
        assert r.cheeger_lb - 1e-9 <= r.phi_sweep <= r.cheeger_ub + 1e-9, (
            f"Cheeger bound violated on {r.graph_name}: {r.cheeger_lb} <= {r.phi_sweep} <= {r.cheeger_ub}"
        )
        assert r.red_vs_contig >= 3.0, f"Cut reduction vs contig < 3x on {r.graph_name}: {r.red_vs_contig:.2f}x"
        assert r.red_vs_random >= 3.0, f"Cut reduction vs random < 3x on {r.graph_name}: {r.red_vs_random:.2f}x"

    print(
        f"[PASS] Algebraic invariants: max |x^T L x - 4*cut| = {max_quad_err:.3e} (<1e-11), "
        f"max |v2^T 1|/sqrt(N) = {max_orth_err:.3e} (<1e-12), Cheeger bound OK on 10/10"
    )
    print(
        f"[PASS] Inter-GPU cut reduction across N=256..1024 (k=2,4,8): "
        f"{min_vs_contig:.2f}x-{max_vs_contig:.2f}x vs Contiguous, "
        f"{min_vs_random:.2f}x-{max_vs_random:.2f}x vs Random"
    )
    print(f"[PASS] All verification gates passed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
