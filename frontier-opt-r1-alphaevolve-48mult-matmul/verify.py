"""Full deterministic verification suite for frontier-opt-r1-alphaevolve-48mult-matmul."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

from alphaevolve_444_data import verify_exact_integer_tensor
from sim import (
    ALPHAEVOLVE_CSE_ADDS_4X4,
    ALPHAEVOLVE_RAW_ADDS_4X4,
    exact_op_counts_4k,
    run_benchmark,
)


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying frontier-opt-r1-alphaevolve-48mult-matmul ===")

    # 1. Exact integer Gaussian tensor verification
    assert verify_exact_integer_tensor(), "Exact int64 Gaussian tensor verification failed!"
    print("[PASS] Exact int64 Gaussian tensor: (2U) (x) (2V) (x) (2W) == 8 * T_<4,4,4>")

    # 2. Run full deterministic benchmark
    res = run_benchmark(seed=2026)

    # 3. Verify exact numerical parity (< 1e-12) across n=4 and n=16 complex matrices
    for n in (4, 16):
        p = res["parity"][n]
        for name, err in p.items():
            assert err < 1e-12, f"Parity failure at n={n} for {name}: err={err}"
    print(
        f"[PASS] Exact complex parity (<1e-12): n=4 ae48_cse={res['parity'][4]['alphaevolve_cse_max_err']:.2e}, "
        f"n=16 ae48_cse={res['parity'][16]['alphaevolve_cse_max_err']:.2e}, "
        f"wino_cse={res['parity'][16]['winograd_cse_max_err']:.2e}"
    )

    # 4. Verify live operation counts match exact closed-form recurrences
    for k, n in ((1, 4), (2, 16)):
        expected = exact_op_counts_4k(k)
        live = res["live_counts"][n]
        for algo in ("naive_64", "strassen_49", "winograd_cse_49", "alphaevolve_48_raw", "alphaevolve_48_cse"):
            assert live[algo] == expected[algo], (
                f"Op-count mismatch at n={n} for {algo}: live={live[algo]} vs expected={expected[algo]}"
            )
    assert res["live_counts"][4]["alphaevolve_48_cse"]["mults"] == 48
    assert res["live_counts"][4]["strassen_49"]["mults"] == 49
    assert res["live_counts"][4]["naive_64"]["mults"] == 64
    assert res["live_counts"][4]["winograd_cse_49"]["adds"] == 165
    assert res["live_counts"][4]["strassen_49"]["adds"] == 198
    assert ALPHAEVOLVE_CSE_ADDS_4X4 < ALPHAEVOLVE_RAW_ADDS_4X4
    cse_pct = res["cse_summary"]["alphaevolve_4x4_cse_reduction_pct"]
    assert cse_pct > 50.0, f"Expected >50% CSE reduction on AlphaEvolve adds, got {cse_pct:.2f}%"
    print(
        f"[PASS] Exact op counts & CSE: 4x4 mults 48 < 49 < 64 (-25.0% vs naive); "
        f"Wino-CSE 2x2 adds 18->15 (-16.67%); AE-48 CSE adds {ALPHAEVOLVE_RAW_ADDS_4X4}->{ALPHAEVOLVE_CSE_ADDS_4X4} (-{cse_pct:.2f}%)"
    )

    # 5. Verify asymptotic exponents & n=4096 scaling
    exp = res["exponents"]
    assert abs(exp["alphaevolve_48"] - 2.79248125) < 1e-6
    assert abs(exp["strassen_winograd"] - 2.80735492) < 1e-6
    assert exp["alphaevolve_48"] < exp["strassen_winograd"] < exp["naive"]
    s4096 = res["scaling_4096"]
    assert s4096["alphaevolve_48_cse"]["mults"] < s4096["strassen_49"]["mults"] < s4096["naive_64"]["mults"]
    print(
        f"[PASS] Exponents & n=4096 scaling: log_4(48)={exp['alphaevolve_48']:.5f} < "
        f"log_2(7)={exp['strassen_winograd']:.5f} < 3.0; "
        f"n=4096 mults AE48={s4096['alphaevolve_48_cse']['mults']:,} (-11.64% vs Strassen, -82.20% vs Naive)"
    )

    # 6. Verify adversarial stability & graveyard mod-2 failure
    assert res["ill_conditioned_1e6"]["alphaevolve_48_rel_err"] < 1e-13
    assert res["mod2_lifted_err"] > 1.0
    print(
        f"[PASS] Stability & graveyard: kappa=1e6 rel_err={res['ill_conditioned_1e6']['alphaevolve_48_rel_err']:.2e}; "
        f"mod-2 lifted failure err={res['mod2_lifted_err']:.2f}"
    )

    # 7. Verify Lean 4 formal proofs
    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        lean_bin = "/home/spark/.elan/bin/lean"
    assert os.path.exists(lean_bin), "Lean 4 binary not found!"
    proc = subprocess.run([lean_bin, "proofs.lean"], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    with open("proofs.lean") as f:
        lean_src = f.read()
    code_lines = [ln for ln in lean_src.splitlines() if not ln.strip().startswith(("--", "/-", "Pure Lean"))]
    code_only = "\n".join(code_lines)
    assert "sorry" not in code_only and "axiom " not in code_only and "import Mathlib" not in code_only
    thm_count = lean_src.count("theorem ")
    assert thm_count >= 8, f"Expected >=8 Lean theorems, found {thm_count}"
    print(f"[PASS] Lean 4 proofs: PASS ({thm_count} theorems verified, 0 sorry, 0 axioms)")

    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
