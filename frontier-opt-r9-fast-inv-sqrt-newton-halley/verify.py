"""
Verification suite for frontier-opt-r9-fast-inv-sqrt-newton-halley.
Checks:
  Gate 1: Lomont 0x5f375a86 + 1-step Newton max error < 0.18% (1.8e-3) across [1e-30, 1e30]
          and strictly beats Quake III 0x5f3759df
  Gate 2: 1-step Halley beats 1-step Newton by > 20x on mean relative error (and > 17x max),
          and 2-step Halley achieves < 1e-6 FP32 error (<= 4 ULP)
  Gate 3: FP64 machine-precision recovery (< 1e-15) across [1e-150, 1e150] (halley3 & newton4)
          and exact Transformer RMSNorm (tokens=2048, hidden=4096) agreement with 0 sqrt/div ops
  Gate 4: Pure Lean 4 core formal proofs (>= 12 theorems, 0 sorry, 0 axioms, no Mathlib)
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
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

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
    print("=== Verification: frontier-opt-r9-fast-inv-sqrt-newton-halley ===")

    res = sim.run_benchmark(seed=2026)
    fp32 = res["fp32"]
    fp64 = res["fp64"]
    rn = res["rmsnorm"]

    # Gate 1: Lomont < 0.18% across [1e-30, 1e30] & beats Quake III
    l_n1 = fp32["lomont_newton1"]["max_rel_err"]
    q_n1 = fp32["quake_newton1"]["max_rel_err"]
    assert l_n1 < 1.8e-3, f"Lomont 1-step Newton exceeded 0.18%: {l_n1}"
    assert l_n1 < q_n1, f"Expected Lomont ({l_n1}) < Quake ({q_n1})"
    print(
        f"[PASS] Gate 1 (Lomont vs Quake FP32 [1e-30, 1e30]): "
        f"Lomont-NR1={l_n1*100:.4f}% (<0.18%) < Quake-NR1={q_n1*100:.4f}%"
    )

    # Gate 2: Halley cubic superiority (> 20x mean accuracy over Newton-1) & < 1e-6 FP32 recovery
    mean_ratio = fp32["lomont_newton1"]["mean_rel_err"] / fp32["lomont_halley1"]["mean_rel_err"]
    max_ratio = fp32["lomont_newton1"]["max_rel_err"] / fp32["lomont_halley1"]["max_rel_err"]
    h2_max = fp32["lomont_halley2"]["max_rel_err"]
    assert mean_ratio > 20.0, f"Expected >20x mean accuracy gain for Halley-1 vs Newton-1, got {mean_ratio:.2f}x"
    assert max_ratio > 17.0
    assert h2_max < 1e-6, f"Expected FP32 Halley-2 < 1e-6, got {h2_max}"
    assert fp32["lomont_halley2"]["max_ulp"] <= 4
    print(
        f"[PASS] Gate 2 (Cubic Halley Advantage): "
        f"Halley-1 vs Newton-1 = {mean_ratio:.1f}x mean ({max_ratio:.1f}x max), "
        f"FP32 Halley-2 max_err={h2_max:.2e} ({fp32['lomont_halley2']['max_ulp']} ULP)"
    )

    # Gate 3: FP64 machine-precision recovery & Transformer RMSNorm exactness
    assert fp64["halley3"]["max_rel_err"] < 1e-15
    assert fp64["newton4"]["max_rel_err"] < 1e-15
    assert fp64["halley2"]["max_rel_err"] < 1e-11
    assert rn["hw_sfu_ops_eliminated"] == 4096
    assert rn["fp32_halley2_rel_l2"] < 1e-6
    assert rn["fp64_halley3_rel_l2"] < 1e-15
    print(
        f"[PASS] Gate 3 (FP64 Recovery & RMSNorm 2048x4096): "
        f"FP64 Halley-3={fp64['halley3']['max_rel_err']:.2e} ({fp64['halley3']['max_ulp']} ULP), "
        f"RMSNorm FP32={rn['fp32_halley2_rel_l2']:.2e}, FP64={rn['fp64_halley3_rel_l2']:.2e}, "
        f"SFU ops eliminated={rn['hw_sfu_ops_eliminated']}"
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
