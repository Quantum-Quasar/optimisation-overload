"""
Standalone verification script for Knuth-Yao Quadrangle Inequality Speedup (O(N^3) -> O(N^2)).

Verifies:
  1. proofs.lean purity (no sorry, no custom axiom, no Mathlib, >= 12 theorems)
  2. Bit-exact cost equivalence (diff == 0) across OBST, Chunk-Merge, and Quadratic Segmentation
  3. 100% opt-monotonicity and 100% Quadrangle Inequality satisfaction on dp tables
  4. > 30x inner-loop comparison reduction and > 10x wall-clock speedup at N = 400
  5. Concrete Matrix Chain Multiplication counterexample proving QI is required
"""

from __future__ import annotations

import pathlib
import re
import sys

from sim import (
    chunk_merge_knuth_yao,
    chunk_merge_naive,
    generate_weights,
    mcm_naive_vs_knuth_counterexample,
    obst_knuth_yao,
    obst_naive,
    quadratic_seg_knuth_yao,
    quadratic_seg_naive,
    verify_dp_quadrangle,
    verify_opt_monotonicity,
)


def check_lean_purity() -> int:
    lean_path = pathlib.Path(__file__).with_name("proofs.lean")
    raw = lean_path.read_text(encoding="utf-8")
    # Strip block comments and line comments before purity checks
    no_block = re.sub(r"/-.*?-/", "", raw, flags=re.DOTALL)
    code_lines = [line for line in no_block.splitlines() if not line.lstrip().startswith("--")]
    code_only = "\n".join(code_lines)

    assert "sorry" not in code_only, "proofs.lean must not contain sorry"
    assert "axiom " not in code_only, "proofs.lean must not declare custom axioms"
    assert "import Mathlib" not in code_only, "proofs.lean must be Init-only (no Mathlib)"

    theorems = re.findall(r"^\s*theorem\s+\w+", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"
    return len(theorems)


def main() -> int:
    n_theorems = check_lean_purity()
    print(f"[PASS] proofs.lean purity verified: {n_theorems} theorems, Init-only, zero sorry/axioms")

    # 1. Exactness, monotonicity, operation collapse, and speedup across N = 100, 200, 400
    for name, naive_fn, ky_fn, min_len in [
        ("OBST", obst_naive, obst_knuth_yao, 2),
        ("Chunk-Merge", chunk_merge_naive, chunk_merge_knuth_yao, 3),
        ("Convex-Quad-Seg", quadratic_seg_naive, quadratic_seg_knuth_yao, 3),
    ]:
        for n in (100, 200, 400):
            weights = generate_weights(n, seed=100 + n)
            res_n = naive_fn(weights)
            res_k = ky_fn(weights)

            assert res_n.cost == res_k.cost, f"{name} N={n}: cost mismatch {res_n.cost} vs {res_k.cost}"

            passed_m, total_m = verify_opt_monotonicity(res_k.opt, n, min_len=min_len)
            assert passed_m == total_m and total_m > 0, (
                f"{name} N={n}: monotonicity failed ({passed_m}/{total_m})"
            )

            # Telescoping upper bound: total comparisons <= 2 * N^2
            assert res_k.comparisons <= 2 * n * n, (
                f"{name} N={n}: comparisons {res_k.comparisons} exceeded 2*N^2={2*n*n}"
            )

            comp_ratio = res_n.comparisons / res_k.comparisons
            speedup = res_n.elapsed_sec / max(res_k.elapsed_sec, 1e-9)
            if n == 400:
                assert comp_ratio > 30.0, f"{name} N=400: comp ratio {comp_ratio:.2f}x <= 30x"
                assert speedup > 10.0, f"{name} N=400: wall-clock speedup {speedup:.2f}x <= 10x"
                print(
                    f"[PASS] {name:15s} N=400: diff=0, mono=100% ({total_m:,d} cells), "
                    f"comps={comp_ratio:.2f}x ({res_n.comparisons:,d}->{res_k.comparisons:,d}), "
                    f"wall-clock={speedup:.2f}x"
                )

    # 2. Exhaustive Quadrangle Inequality check on dp table for N = 50
    for name, ky_fn in [
        ("OBST", obst_knuth_yao),
        ("Chunk-Merge", chunk_merge_knuth_yao),
        ("Convex-Quad-Seg", quadratic_seg_knuth_yao),
    ]:
        w50 = generate_weights(50, seed=777)
        res = ky_fn(w50)
        passed_q, total_q = verify_dp_quadrangle(res.dp, 50, sample_stride=1)
        assert passed_q == total_q and total_q > 0, (
            f"{name} N=50: dp quadrangle inequality failed ({passed_q}/{total_q})"
        )
        print(f"[PASS] {name:15s} N=50 exhaustive QI check: {passed_q:,d}/{total_q:,d} (100.0%)")

    # 3. Matrix Chain Multiplication counterexample (proving QI is required)
    dims_ce = [42, 32, 26, 14, 16, 3, 4]
    naive_mcm, ky_mcm, viols = mcm_naive_vs_knuth_counterexample(dims_ce)
    assert ky_mcm > naive_mcm and viols > 0, (
        f"Expected MCM QI counterexample to fail Knuth-Yao, got naive={naive_mcm}, ky={ky_mcm}, viols={viols}"
    )
    print(
        f"[PASS] MCM QI-violation counterexample verified: "
        f"naive={naive_mcm:,d} vs blind-KY={ky_mcm:,d} (+{ky_mcm - naive_mcm:,d} error, {viols} violations)"
    )

    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
