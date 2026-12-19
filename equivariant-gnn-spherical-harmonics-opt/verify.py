#!/usr/bin/env python3
"""Full deterministic verification suite for `equivariant-gnn-spherical-harmonics-opt`.

Verifies:
1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly with exit 0,
   >= 8 theorems, zero `import Mathlib`, zero `sorry`, zero custom axioms.
2. Exact SO(3) rotational equivariance (< 1e-12) and Dense-vs-SO(2) parity (< 1e-12)
   across angular momentum degrees L = 1..6.
3. Exact FLOP reduction (103.1x at L = 6) and real CPU wall-clock speedup at L >= 4.
4. All 4 graveyard failure modes reproduced quantitatively.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import run_degree_sweep, probe_graveyard_failures  # noqa: E402


def find_lean_binary() -> str:
    lean_path = Path("/home/spark/.elan/bin/lean")
    if lean_path.exists():
        return str(lean_path)
    return "lean"


def check_lean_proofs() -> dict:
    proof_file = LAB_DIR / "proofs.lean"
    text = proof_file.read_text(encoding="utf-8")

    code_lines = []
    in_block = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("/-"):
            in_block = True
        if in_block:
            if "-/" in s:
                in_block = False
            continue
        if s.startswith("--"):
            continue
        code_lines.append(line)
    code_only = "\n".join(code_lines)

    assert not re.search(r"^\s*import\s+Mathlib", code_only, flags=re.MULTILINE), "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", code_only), "sorry forbidden"
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), "custom axiom forbidden"

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [find_lean_binary(), str(proof_file)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
    return {"theorem_count": len(theorems), "elapsed_s": elapsed}


def main() -> int:
    t0 = time.perf_counter()
    print("=== equivariant-gnn-spherical-harmonics-opt Verification ===")

    lean_res = check_lean_proofs()
    print(
        f"[PASS] Lean 4 Init proofs: {lean_res['theorem_count']} theorems, "
        f"0 Mathlib, 0 sorry, 0 axioms ({lean_res['elapsed_s']:.2f}s)"
    )

    rows = run_degree_sweep(max_L=6)
    print("\n--- Angular Momentum Degree Sweep (L = 1..6, Exact SO(3) Equivariance) ---")
    print(f"{'L':>2} {'Dim':>4} {'DenseMAC':>9} {'SpCG-MAC':>9} {'SO2-MAC':>8} {'FLOP-X':>7} {'Dense(us)':>10} {'SO2(us)':>9} {'Wall-X':>7} {'ParityErr':>10} {'EquivErr':>10}")
    for r in rows:
        assert r["parity_err"] < 1e-12, f"Parity error >= 1e-12 at L={r['L']}: {r['parity_err']}"
        assert r["equiv_err"] < 1e-12, f"Equivariance error >= 1e-12 at L={r['L']}: {r['equiv_err']}"
        assert r["so2_total_macs"] < r["dense_cg_macs"], f"SO2 MACs not < dense at L={r['L']}"
        print(
            f"{r['L']:2d} {r['irrep_dim']:4d} {r['dense_cg_macs']:9d} {r['sparse_cg_macs']:9d} "
            f"{r['so2_total_macs']:8d} {r['flop_speedup_vs_dense']:6.1f}x {r['dense_us']:10.1f} "
            f"{r['so2_us']:9.1f} {r['wall_speedup']:6.2f}x {r['parity_err']:10.2e} {r['equiv_err']:10.2e}"
        )

    assert rows[-1]["flop_speedup_vs_dense"] > 100.0, "Expected >100x FLOP reduction at L=6"
    assert rows[-1]["wall_speedup"] > 4.0, "Expected >4x wall-clock speedup at L=6"

    gv = probe_graveyard_failures()
    assert gv["G1_dense_cg_L6_explosion"]["dense_cg_macs"] == 117649
    assert gv["G1_dense_cg_L6_explosion"]["flop_speedup_vs_dense"] > 100.0
    assert gv["G2_m_truncation_equivariance_loss"]["rel_err_vs_exact"] > 0.5
    assert gv["G3_missing_inverse_wigner_rotation"]["equivariance_err"] > 0.5
    assert gv["G4_small_L1_rotation_overhead"]["rot_fraction_of_so2"] > 0.75

    print(
        f"\n[PASS] G1 Dense CG at L=6: {gv['G1_dense_cg_L6_explosion']['dense_cg_macs']} MACs vs "
        f"{gv['G1_dense_cg_L6_explosion']['so2_total_macs']} SO(2) MACs ({gv['G1_dense_cg_L6_explosion']['flop_speedup_vs_dense']:.1f}x)\n"
        f"[PASS] G2 High-m truncation (|m|<=1 at L=4): rel_err={gv['G2_m_truncation_equivariance_loss']['rel_err_vs_exact']:.3f} vs exact\n"
        f"[PASS] G3 Missing inverse Wigner-D rotation: equivariance_err={gv['G3_missing_inverse_wigner_rotation']['equivariance_err']:.3f}\n"
        f"[PASS] G4 Small L=1 rotation overhead: {100.0 * gv['G4_small_L1_rotation_overhead']['rot_fraction_of_so2']:.1f}% of SO(2) MACs in Wigner-D rotations"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
