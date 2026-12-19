#!/usr/bin/env python3
"""Full deterministic verification suite for `frontier-opt-r3-blelloch-affine-scan-ssm`.

Verifies:
1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly with exit 0,
   >= 10 theorems, zero `import Mathlib`, zero `sorry`, zero custom axioms.
2. Scalar GLA sweep across T = 64..65536:
   - Exact numerical equivalence (< 1e-12) between Sequential, Hillis-Steele, and Blelloch
   - Exact work = 2*(T-1) strictly beating Hillis-Steele (7.50x at T=65536)
   - Exact span = 2*log2(T) strictly beating Sequential (2048x at T=65536)
3. Matrix-valued DeltaNet (T=1024, 8x8): < 1e-12 exact equivalence.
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

from sim import run_scalar_sweep, run_deltanet_matrix_check, probe_graveyard_failures  # noqa: E402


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

    public_theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, flags=re.MULTILINE)
    assert len(public_theorems) >= 10, f"Expected >= 10 public theorems, found {len(public_theorems)}"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [find_lean_binary(), str(proof_file)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
    return {"public_theorem_count": len(public_theorems), "elapsed_s": elapsed}


def main() -> int:
    t0 = time.perf_counter()
    print("=== frontier-opt-r3-blelloch-affine-scan-ssm Verification ===")

    lean_res = check_lean_proofs()
    print(
        f"[PASS] Lean 4 Init proofs: {lean_res['public_theorem_count']} public theorems, "
        f"0 Mathlib, 0 sorry, 0 axioms ({lean_res['elapsed_s']:.2f}s)"
    )

    rows = run_scalar_sweep()
    print("\n--- Scalar GLA Affine Scan Sweep (T = 64..65536, D = 16) ---")
    print(f"{'T':>6} {'HS-Work':>9} {'BL-Work':>8} {'Work-X':>7} {'Span-X':>8} {'Seq(ms)':>8} {'HS(ms)':>8} {'BL(ms)':>8} {'Err-BL':>10}")
    for r in rows:
        assert r["err_bl"] < 1e-12, f"Blelloch error >= 1e-12 at T={r['T']}: {r['err_bl']}"
        assert r["err_hs"] < 1e-12, f"Hillis-Steele error >= 1e-12 at T={r['T']}: {r['err_hs']}"
        assert r["bl_work"] == 2 * (r["T"] - 1)
        assert r["bl_work"] < r["hs_work"]
        assert r["bl_span"] < r["seq_span"]
        print(
            f"{r['T']:6d} {r['hs_work']:9d} {r['bl_work']:8d} {r['work_reduction_vs_hs']:6.2f}x "
            f"{r['span_reduction_vs_seq']:7.1f}x {r['seq_ms']:8.2f} {r['hs_ms']:8.2f} {r['bl_ms']:8.2f} {r['err_bl']:10.2e}"
        )

    dn = run_deltanet_matrix_check()
    assert dn["err_bl"] < 1e-12, f"DeltaNet matrix Blelloch error >= 1e-12: {dn['err_bl']}"
    assert dn["err_hs"] < 1e-12, f"DeltaNet matrix HS error >= 1e-12: {dn['err_hs']}"
    print(
        f"\n[PASS] Matrix DeltaNet (T={dn['T']}, {dn['d_mat']}x{dn['d_mat']}): "
        f"err_bl={dn['err_bl']:.2e}, work={dn['bl_work']} vs HS={dn['hs_work']} ({dn['work_reduction_vs_hs']:.2f}x less)"
    )

    gv = probe_graveyard_failures()
    assert gv["G1_hillis_steele_work_explosion"]["redundant_ops_eliminated"] == 851971
    assert gv["G1_hillis_steele_work_explosion"]["work_reduction_x"] > 7.49
    assert gv["G2_sequential_linear_span_wall"]["span_reduction_x"] > 2047.0
    assert gv["G3_commutative_operand_order_bug"]["max_abs_err"] > 1.0
    assert gv["G4_unbounded_decay_overflow"]["produced_nonfinite_overflow"] is True
    print(
        f"[PASS] G1 Hillis-Steele work explosion (T=65536): {gv['G1_hillis_steele_work_explosion']['redundant_ops_eliminated']:,} "
        f"redundant ops eliminated ({gv['G1_hillis_steele_work_explosion']['work_reduction_x']:.2f}x)\n"
        f"[PASS] G2 Sequential span wall (T=65536): {gv['G2_sequential_linear_span_wall']['span_reduction_x']:.1f}x depth reduction\n"
        f"[PASS] G3 Commutative operand-order bug: max_abs_err={gv['G3_commutative_operand_order_bug']['max_abs_err']:.3f} "
        f"(vs exact {gv['G3_commutative_operand_order_bug']['exact_blelloch_err_T1024']:.2e})\n"
        f"[PASS] G4 Unbounded decay (a=1.05, T=16384): non-finite overflow reproduced"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
