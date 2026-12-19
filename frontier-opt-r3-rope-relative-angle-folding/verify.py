"""Full deterministic verification suite for frontier-opt-r3-rope-relative-angle-folding."""

from __future__ import annotations

import os
import subprocess
import sys
import time

from sim import run_benchmark


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying frontier-opt-r3-rope-relative-angle-folding ===")

    res = run_benchmark(seed=2026)

    # 1. Verify Chebyshev trig-recurrence transcendental elimination & < 1e-12 accuracy
    for S in (256, 1024, 4096):
        st = res["trig_stats"][S]
        assert st["cheb_calls"] == 128
        assert st["reduction_x"] == float(S)
        assert st["reinsch_fp64_max_err"] < 1e-12, f"Reinsch err at S={S}: {st['reinsch_fp64_max_err']}"
        assert st["reinsch_fp64_max_err"] < st["naive_cheb_fp64_max_err"]
        assert st["graveyard_fp32_drift"] > 1e-3
    st4k = res["trig_stats"][4096]
    print(
        f"[PASS] Reinsch-Chebyshev (S=4096, d=128): {st4k['naive_calls']:,} -> {st4k['cheb_calls']} transcendentals "
        f"({st4k['reduction_x']:.0f}x fewer / -{st4k['reduction_pct']:.3f}%), "
        f"max_err={st4k['reinsch_fp64_max_err']:.2e} ({st4k['reinsch_accuracy_gain_x']:.0f}x better than naive Chebyshev)"
    )

    # 2. Verify exact relative-angle folding attention & prefix-shift invariance (< 1e-12)
    assert res["full_att_max_err"] < 1e-12, f"Full att err: {res['full_att_max_err']}"
    assert res["prefix_shift_max_err"] < 1e-12, f"Prefix shift err: {res['prefix_shift_max_err']}"
    assert res["decode_4k_max_err"] < 1e-11, f"Decode 4k err: {res['decode_4k_max_err']}"
    print(
        f"[PASS] Relative-angle folding parity: 128x128 att={res['full_att_max_err']:.2e}, "
        f"prefix-shift(+512)={res['prefix_shift_max_err']:.2e} (0 KV re-rotations vs {res['naive_prefix_rerot_flops_32heads']:,} FLOPs/32h), "
        f"decode(4K)={res['decode_4k_max_err']:.2e}"
    )

    # 3. Verify graveyard failure modes
    assert res["graveyard_bad_sign_err"] > 10.0
    print(
        f"[PASS] Graveyard probes: FP32 un-anchored drift at 4K={st4k['graveyard_fp32_drift']:.2e}; "
        f"unsigned sin(|n-m|) bug err={res['graveyard_bad_sign_err']:.2f}"
    )

    # 4. Verify Lean 4 formal proofs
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
