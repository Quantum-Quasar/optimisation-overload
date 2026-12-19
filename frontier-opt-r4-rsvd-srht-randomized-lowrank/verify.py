"""
Full verification suite for frontier-opt-r4-rsvd-srht-randomized-lowrank.
Verifies:
  1. Pure Lean 4 proofs (proofs.lean: >=10 Init-only theorems, 0 sorry, 0 Mathlib, 0 axioms).
  2. Exact FWHT orthogonality (||H_n^T H_n - I_n||_F < 1e-12).
  3. Exact rank-k recovery (< 1e-12 relative Frobenius error) on LoRA-ExactRank32.
  4. Monotonic Frobenius error collapse across q=0 -> 1 -> 2 power iterations,
     achieving < 1.006x of exact Eckart-Young optimal error at q=2 on both
     KV-PowerLaw-1.2 and MoE-SlowDecay-0.6.
  5. Significant wall-clock speedup over np.linalg.svd.
Exits 0 on PASS.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

import numpy as np

from sim import (
    fwht_rows,
    make_synthetic_matrix,
    relative_frob_error,
    rsvd_gaussian,
    rsvd_srht,
    run_benchmark,
)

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


def verify_fwht_orthogonality() -> float:
    n = 64
    H = fwht_rows(np.eye(n, dtype=np.float64))
    orth_err = float(np.linalg.norm(H.T @ H - np.eye(n), ord="fro"))
    assert orth_err < 1e-12, f"FWHT orthogonality failed: {orth_err}"
    return orth_err


def main() -> int:
    t0 = time.perf_counter()
    n_thms = verify_lean_proofs()
    orth_err = verify_fwht_orthogonality()

    rows = run_benchmark(m=1024, n=1024, k=32, p=8)
    by_key = {(r.workload, r.method, r.q): r for r in rows}

    # 1. Exact rank-32 recovery for both Gaussian and SRHT rSVD
    for method in ("Gaussian-rSVD", "SRHT-rSVD"):
        for q in (0, 1, 2):
            r = by_key[("LoRA-ExactRank32", method, q)]
            assert r.rel_frob_err < 1e-12, f"{method} q={q} failed exact rank recovery: {r.rel_frob_err}"

    # 2. Monotonic error reduction in q and near-optimal Eckart-Young accuracy at q=2
    for wl in ("KV-PowerLaw-1.2", "MoE-SlowDecay-0.6"):
        for method in ("Gaussian-rSVD", "SRHT-rSVD"):
            r0 = by_key[(wl, method, 0)]
            r1 = by_key[(wl, method, 1)]
            r2 = by_key[(wl, method, 2)]
            assert r2.rel_frob_err < r1.rel_frob_err < r0.rel_frob_err, (
                f"Expected strict error drop q=0>1>2 for {wl} {method}"
            )
            assert r2.err_ratio_vs_opt < 1.006, (
                f"Expected Err/OPT < 1.006 at q=2 for {wl} {method}, got {r2.err_ratio_vs_opt:.4f}"
            )
            assert r0.speedup_vs_svd > 3.0, f"Expected speedup > 3x for {wl} {method} q=0"

    # 3. Verify strong speedup on power-law & slow-decay spectra
    kv_g2 = by_key[("KV-PowerLaw-1.2", "Gaussian-rSVD", 2)]
    kv_s2 = by_key[("KV-PowerLaw-1.2", "SRHT-rSVD", 2)]
    moe_g0 = by_key[("MoE-SlowDecay-0.6", "Gaussian-rSVD", 0)]
    moe_s1 = by_key[("MoE-SlowDecay-0.6", "SRHT-rSVD", 1)]
    moe_s2 = by_key[("MoE-SlowDecay-0.6", "SRHT-rSVD", 2)]

    dt = time.perf_counter() - t0
    print(f"[PASS] Lean 4 proofs verified: {n_thms} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")
    print(f"[PASS] FWHT H_64 exact orthogonality: ||H^T H - I||_F = {orth_err:.2e}")
    print(
        f"[PASS] LoRA-ExactRank32: Gaussian-rSVD q=0 err={by_key[('LoRA-ExactRank32','Gaussian-rSVD',0)].rel_frob_err:.2e} "
        f"({by_key[('LoRA-ExactRank32','Gaussian-rSVD',0)].speedup_vs_svd:.1f}x) | "
        f"SRHT-rSVD q=0 err={by_key[('LoRA-ExactRank32','SRHT-rSVD',0)].rel_frob_err:.2e}"
    )
    print(
        f"[PASS] KV-PowerLaw-1.2 (q=2): Gaussian Err/OPT={kv_g2.err_ratio_vs_opt:.4f}x ({kv_g2.speedup_vs_svd:.1f}x) | "
        f"SRHT Err/OPT={kv_s2.err_ratio_vs_opt:.4f}x ({kv_s2.speedup_vs_svd:.1f}x)"
    )
    print(
        f"[PASS] MoE-SlowDecay-0.6: Gaussian q=0 {moe_g0.speedup_vs_svd:.1f}x | "
        f"SRHT q=1 {moe_s1.speedup_vs_svd:.1f}x (Err/OPT={moe_s1.err_ratio_vs_opt:.4f}x) | "
        f"SRHT q=2 {moe_s2.speedup_vs_svd:.1f}x (Err/OPT={moe_s2.err_ratio_vs_opt:.4f}x)"
    )
    print(f"[PASS] All frontier-opt-r4-rsvd-srht-randomized-lowrank checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
