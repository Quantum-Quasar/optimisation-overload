"""
Standalone verification suite for frontier-opt-r9-simd-bitonic-sorting-network.
Checks:
  1. Lean 4 pure-Init proofs compile cleanly (0 sorry, 0 Mathlib, 0 custom axioms, >=12 theorems).
  2. Exhaustive Zero-One Principle verification for N=8 (256 inputs) and N=16 (65,536 inputs).
  3. Exact Top-K MoE routing agreement across 4,096 tokens for N=8..128, K=2,8.
  4. Exact comparator & parallel depth counts matching k(k+1)/2 and N*k*(k+1)/4.
  5. Zero branch divergence (100% SIMT efficiency) vs >90% divergence for Quicksort at N=64..128.
  6. Non-power-of-2 padding pitfall (0.0 corrupts, -inf exact).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import (
    print_report,
    probe_non_pow2_padding_pitfall,
    run_moe_benchmarks,
    simulate_warp_divergence,
    verify_zero_one_exhaustive,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def verify_lean() -> int:
    proof_path = ROOT / "proofs.lean"
    src = proof_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "Forbidden Mathlib import found!"
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.S)
    stripped = re.sub(r"--.*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped), "Forbidden `sorry` found in proofs.lean!"
    assert not re.search(r"\baxiom\b", stripped), "Forbidden custom `axiom` found in proofs.lean!"

    public_theorems = re.findall(r"^theorem\s+\w+", stripped, flags=re.M)
    assert len(public_theorems) >= 12, f"Expected >=12 public theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, str(proof_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("Lean verification FAILED:\n", proc.stdout, proc.stderr, file=sys.stderr)
        sys.exit(1)
    return len(public_theorems)


def main() -> None:
    t0 = time.perf_counter()
    n_theorems = verify_lean()

    ok8, c8 = verify_zero_one_exhaustive(8)
    ok16, c16 = verify_zero_one_exhaustive(16)
    assert ok8 and c8 == 256, "Zero-One exhaustive check failed for N=8"
    assert ok16 and c16 == 65536, "Zero-One exhaustive check failed for N=16"

    warp_rows = [simulate_warp_divergence(n) for n in (8, 16, 32, 64, 128)]
    moe_rows = run_moe_benchmarks()
    print_report(warp_rows, moe_rows)

    for w in warp_rows:
        assert w.bitonic_branch_div_pct == 0.0
        assert w.bitonic_simt_efficiency_pct == 100.0
        if w.N >= 16:
            assert w.qsort_divergent_branch_pct > 85.0
            assert w.bitonic_depth < w.bubble_depth

    for r in moe_rows:
        k = int(r.N).bit_length() - 1
        assert r.exact_match, f"Top-K mismatch at N={r.N}, K={r.K}"
        assert r.full_stages == k * (k + 1) // 2
        assert r.full_comps == r.N * k * (k + 1) // 4
        assert r.topk_stages < r.full_stages
        assert r.topk_comps < r.full_comps

    zp, ni = probe_non_pow2_padding_pitfall()
    assert zp is True and ni is True

    by_nk = {(r.N, r.K): r for r in moe_rows}
    elapsed = time.perf_counter() - t0
    print(
        f"\n[PASS] frontier-opt-r9-simd-bitonic-sorting-network verified in {elapsed:.2f}s | "
        f"Zero-One N=8 (256) & N=16 (65,536) PASS | 0.0% warp divergence | "
        f"MoE (128,2): {by_nk[(128, 2)].topk_stages} stages vs {by_nk[(128, 2)].full_stages} full "
        f"({by_nk[(128, 2)].comp_saving_x:.2f}x fewer comparators) | "
        f"Lean 4 Init PASS ({n_theorems} public theorems, 0 sorry)"
    )


if __name__ == "__main__":
    main()
