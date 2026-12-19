"""
Verification suite for frontier-opt-r5-block-lanczos-krylov-eigh.
Checks:
  Gate 1: Exact top-k eigenvalue parity (< 1e-12) vs full np.linalg.eigh across N=256..2048
          and orthogonality preservation ||Q^T Q - I||_F < 1e-12
  Gate 2: 10x-100x dense FLOP reduction (and >500x HVP FLOP reduction) + real wall-clock speedup
  Gate 3: Vanilla Lanczos pathology (loss of orthogonality > 1.0 & ghost eigenvalues >= 1)
          and Kaniel-Paige-Saad exponential convergence
  Gate 4: Pure Lean 4 core formal proofs (>= 10 theorems, 0 sorry, 0 axioms, no Mathlib)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import sim


def strip_lean_comments(src: str) -> str:
    out = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


def verify_lean_proofs(lean_path: str) -> int:
    with open(lean_path, "r", encoding="utf-8") as f:
        code = strip_lean_comments(f.read())

    for forbidden in ("import Mathlib", "sorry", "axiom "):
        assert forbidden not in code, f"Forbidden token found in proofs.lean: {forbidden!r}"

    theorems = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", code)
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    lean_bin = "/home/spark/.elan/bin/lean"
    proc = subprocess.run(
        [lean_bin, lean_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verification: frontier-opt-r5-block-lanczos-krylov-eigh ===")

    res = sim.run_benchmark(seed=2026)

    # Gate 1: Exact < 1e-12 top-k parity & orthogonality across N=256..2048
    max_rel_err = max(r["rel_err_vs_eigh"] for r in res["scaling"])
    max_ortho_err = max(r["ortho_err"] for r in res["scaling"])
    assert max_rel_err < 1e-12, f"Top-k rel error exceeded 1e-12: {max_rel_err}"
    assert max_ortho_err < 1e-12, f"Orthogonality error exceeded 1e-12: {max_ortho_err}"
    print(
        f"[PASS] Gate 1 (Exact Parity & Orthogonality): "
        f"max_rel_err={max_rel_err:.2e} (<1e-12), max_ortho_err={max_ortho_err:.2e} across N=256..2048"
    )

    # Gate 2: FLOP reduction & real CPU wall-clock speedup
    row_512 = [r for r in res["scaling"] if r["N"] == 512][0]
    row_2048 = [r for r in res["scaling"] if r["N"] == 2048][0]
    assert row_512["dense_flop_reduction"] > 10.0
    assert row_2048["dense_flop_reduction"] > 50.0
    assert row_2048["hvp_flop_reduction"] > 500.0
    assert row_2048["wall_speedup"] > 5.0
    assert res["matrix_free_hvp"]["max_rel_residual"] < 1e-6
    print(
        f"[PASS] Gate 2 (FLOP & Wall-Clock Speedup): "
        f"N=512 dense={row_512['dense_flop_reduction']:.1f}x, "
        f"N=2048 dense={row_2048['dense_flop_reduction']:.1f}x / HVP={row_2048['hvp_flop_reduction']:.1f}x, "
        f"wall={row_2048['wall_speedup']:.1f}x ({row_2048['eigh_ms']:.1f}ms -> {row_2048['block_lanczos_ms']:.1f}ms)"
    )

    # Gate 3: Vanilla Lanczos pathology & KPS exponential convergence
    vp = res["vanilla_pathology"]
    kps = res["kps_trace"]
    assert vp["ortho_err"] > 1.0, f"Expected vanilla ortho loss > 1.0, got {vp['ortho_err']}"
    assert vp["ghost_copies_of_lam1"] >= 1, "Expected ghost eigenvalues in vanilla Lanczos"
    assert vp["top_k_rel_err"] > 0.1
    assert kps[0]["max_rel_eig_err"] > 1e-2
    assert kps[-1]["max_rel_eig_err"] < 1e-12
    assert kps[-1]["max_rel_eig_err"] < kps[2]["max_rel_eig_err"] < kps[0]["max_rel_eig_err"]
    print(
        f"[PASS] Gate 3 (Vanilla Pathology & KPS Convergence): "
        f"Vanilla ||Q^T Q - I||={vp['ortho_err']:.2f}, ghosts={vp['ghost_copies_of_lam1']}, "
        f"KPS step 1->7: {kps[0]['max_rel_eig_err']:.2e} -> {kps[-1]['max_rel_eig_err']:.2e}"
    )

    # Gate 4: Pure Lean 4 formal proofs
    here = os.path.dirname(os.path.abspath(__file__))
    n_thm = verify_lean_proofs(os.path.join(here, "proofs.lean"))
    print(f"[PASS] Gate 4 (Lean 4 Proofs): {n_thm} theorems verified via /home/spark/.elan/bin/lean (0 sorry, 0 axioms)")

    elapsed = time.perf_counter() - t0
    print(f"\nALL GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
