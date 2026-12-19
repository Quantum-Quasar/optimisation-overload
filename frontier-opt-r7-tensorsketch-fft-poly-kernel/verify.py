"""
Verification suite for frontier-opt-r7-tensorsketch-fft-poly-kernel.
Checks:
  Gate 1: Exact < 1e-12 numerical equivalence between explicit CS(x (x) y) and FFT TensorSketch
          for both p=2 (d=256..2048) and p=3 (d=32)
  Gate 2: Unbiased polynomial kernel estimation E[<TS(x), TS(y)>] = (<x, y>)^p (z < 3.0)
          and O(1/D) variance decay across D in {128, 512, 2048}
  Gate 3: O(d^2) -> O(D log D) FLOP reduction (>100x at d=2048), memory collapse (2048x),
          and massive real CPU wall-clock speedup (>100x at d=2048)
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
    print("=== Verification: frontier-opt-r7-tensorsketch-fft-poly-kernel ===")

    res = sim.run_benchmark(seed=2026)

    # Gate 1: Exact < 1e-12 numerical equivalence
    ep = res["exact_parity"]
    max_scale_err = max(r["max_abs_err"] for r in res["scaling_p2"])
    assert ep["p2_d256_D512_max_abs_err"] < 1e-12
    assert ep["p3_d32_D256_max_abs_err"] < 1e-12
    assert max_scale_err < 1e-12
    print(
        f"[PASS] Gate 1 (Exact FFT Equivalence): "
        f"p=2={ep['p2_d256_D512_max_abs_err']:.2e}, p=3={ep['p3_d32_D256_max_abs_err']:.2e}, "
        f"d=256..2048 max={max_scale_err:.2e} (<1e-12)"
    )

    # Gate 2: Unbiased inner-product estimation & O(1/D) variance decay
    ub = res["unbiased"]
    assert ub["p=2"]["rel_bias"] < 0.02 and ub["p=2"]["z_score"] < 3.0
    assert ub["p=3"]["rel_bias"] < 0.03 and ub["p=3"]["z_score"] < 3.0
    vp = ub["variance_p2"]
    assert vp["D=128"] > 3.0 * vp["D=512"]
    assert vp["D=512"] > 3.0 * vp["D=2048"]
    print(
        f"[PASS] Gate 2 (Unbiasedness & O(1/D) Variance): "
        f"p=2 bias={ub['p=2']['rel_bias']*100:.2f}% (z={ub['p=2']['z_score']:.2f}), "
        f"p=3 bias={ub['p=3']['rel_bias']*100:.2f}% (z={ub['p=3']['z_score']:.2f}), "
        f"Var(128->2048)={vp['D=128']:.2f}->{vp['D=2048']:.3f}"
    )

    # Gate 3: FLOP, memory, and real wall-clock collapse
    r2048 = [r for r in res["scaling_p2"] if r["d"] == 2048][0]
    p3c = res["p3_d512_D1024_collapse"]
    assert r2048["flop_reduction"] > 100.0
    assert abs(r2048["memory_reduction"] - 2048.0) < 1e-6
    assert r2048["wall_speedup"] > 100.0
    assert p3c["flop_reduction"] > 3000.0
    print(
        f"[PASS] Gate 3 (O(d^2)->O(D log D) Collapse): "
        f"d=2048 FLOP={r2048['flop_reduction']:.1f}x, Mem={r2048['memory_reduction']:.0f}x, "
        f"Wall={r2048['wall_speedup']:.1f}x ({r2048['explicit_ms']:.2f}ms -> {r2048['fft_ts_ms']:.4f}ms); "
        f"p=3 FLOP={p3c['flop_reduction']:.1f}x"
    )

    # Gate 4: Lean 4 formal proofs
    here = os.path.dirname(os.path.abspath(__file__))
    n_thm = verify_lean_proofs(os.path.join(here, "proofs.lean"))
    print(f"[PASS] Gate 4 (Lean 4 Proofs): {n_thm} theorems verified via /home/spark/.elan/bin/lean (0 sorry, 0 axioms)")

    elapsed = time.perf_counter() - t0
    print(f"\nALL GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
