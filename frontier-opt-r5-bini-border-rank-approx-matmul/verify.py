"""Full deterministic verification suite for frontier-opt-r5-bini-border-rank-approx-matmul."""

from __future__ import annotations

import os
import subprocess
import sys
import time

from sim import run_benchmark


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying frontier-opt-r5-bini-border-rank-approx-matmul ===")

    res = run_benchmark(seed=2026)

    # 1. Verify exact multiplication counts (10 < 11 < 12 and 1000 < 1728)
    assert res["mults_223_naive"] == 12
    assert res["mults_223_bini"] == 10
    assert res["mults_12x12_naive"] == 1728
    assert res["mults_12x12_bini"] == 1000
    print("[PASS] Exact mult counts: 2x2x3 Bini=10 < Exact=11 < Naive=12 (-16.67%); 12x12x12 Bini=1,000 < Naive=1,728 (-42.13%)")

    # 2. Verify exponents: log_12(1000) < log_2(7) < log_12(1331) < 3
    exp = res["exponents"]
    assert abs(exp["bini_border_rank10"] - 2.779886) < 1e-4
    assert exp["bini_border_rank10"] < exp["strassen"] < exp["exact_rank11_223"] < exp["naive"]
    print(
        f"[PASS] Exponents: Bini-10={exp['bini_border_rank10']:.5f} < Strassen={exp['strassen']:.5f} "
        f"< ExactRank11={exp['exact_rank11_223']:.5f} < Naive=3.00000"
    )

    # 3. Verify O(eps) linear scaling on 2x2x3 and Richardson cancellation to < 1e-13
    s223 = res["sweep_223"]
    ratio_decade = s223[1e-2]["bini_rel_err"] / s223[1e-3]["bini_rel_err"]
    assert abs(ratio_decade - 10.0) < 1e-3, f"Expected exact 10x O(eps) slope, got {ratio_decade}"
    assert s223[1e-2]["richardson_rel_err"] < 1e-12
    assert s223[1e-2]["antithetic_rel_err"] < 1e-13
    print(
        f"[PASS] 2x2x3 O(eps) & Richardson: decade ratio={ratio_decade:.4f}x; "
        f"eps=1e-2 Bini={s223[1e-2]['bini_rel_err']:.2e} -> Richardson={s223[1e-2]['richardson_rel_err']:.2e}, "
        f"Antithetic={s223[1e-2]['antithetic_rel_err']:.2e}"
    )

    # 4. Verify multi-level 12x12x12 O(eps) -> O(eps^2) cancellation
    s12 = res["sweep_12x12"]
    assert s12[1e-2]["richardson_rel_err"] < s12[1e-2]["bini_rel_err"] / 100.0
    assert s12[1e-3]["antithetic_rel_err"] < s12[1e-3]["bini_rel_err"] / 500.0
    quad_ratio = s12[1e-2]["antithetic_rel_err"] / s12[1e-3]["antithetic_rel_err"]
    assert 90.0 < quad_ratio < 110.0, f"Expected ~100x O(eps^2) drop, got {quad_ratio:.2f}"
    print(
        f"[PASS] 12x12x12 multi-level O(eps^2): eps=1e-2->1e-3 antithetic drop={quad_ratio:.1f}x "
        f"({s12[1e-2]['antithetic_rel_err']:.2e} -> {s12[1e-3]['antithetic_rel_err']:.2e})"
    )

    # 5. Verify graveyard failure modes
    assert res["graveyard_catastrophic_eps14_err"] > 1e-3
    assert res["graveyard_fp32_eps6_err"] > 1e-2
    print(
        f"[PASS] Graveyard probes: FP64 eps=1e-14 cancellation err={res['graveyard_catastrophic_eps14_err']:.2e}; "
        f"FP32 eps=1e-6 err={res['graveyard_fp32_eps6_err']:.2e}"
    )

    # 6. Verify Lean 4 formal proofs
    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        lean_bin = "/home/spark/.elan/bin/lean"
    assert os.path.exists(lean_bin), "Lean 4 binary not found!"
    proc = subprocess.run([lean_bin, "proofs.lean"], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    with open("proofs.lean") as f:
        lean_src = f.read()
    code_only = "\n".join(
        ln for ln in lean_src.splitlines() if not ln.strip().startswith(("--", "/-", "Pure Lean"))
    )
    assert "sorry" not in code_only and "axiom " not in code_only and "import Mathlib" not in code_only
    thm_count = lean_src.count("theorem ")
    assert thm_count >= 10, f"Expected >=10 Lean theorems, found {thm_count}"
    print(f"[PASS] Lean 4 proofs: PASS ({thm_count} theorems verified, 0 sorry, 0 axioms)")

    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
