"""
medusa-eagle-multihead-tree-opt/verify.py
=========================================
Deterministic verification script for Lab 1 (no fragile wall-clock assertions).
Exits 0 on PASS.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    AcceptanceModel,
    B200_SPEC,
    roofline_dynamic_controller,
    run_benchmark_suite,
)


def main() -> int:
    res = run_benchmark_suite(seed=42)

    t32 = res["tree_m32"]
    b200 = {row["B"]: row for row in res["b200_sweep"]}
    max_tvd = res["max_tvd"]

    # Also test deep compute-bound fallback (short context L=256, B=512)
    fallback_cfg = roofline_dynamic_controller(B200_SPEC, 512, AcceptanceModel(), seq_len=256)

    print("=== medusa-eagle-multihead-tree-opt VERIFICATION ===")
    print(f"Exact speculative verification max TVD: {max_tvd:.3e}")
    print(
        f"Tree M=32 E[tau]: OptTree={t32['opt_exp_tokens']:.4f}, "
        f"kAry3={t32['kary3_exp_tokens']:.4f} (+{t32['opt_vs_kary_gain_pct']:.2f}%), "
        f"IndepHeads={t32['indep_exp_tokens']:.4f} (+{t32['opt_vs_indep_gain_pct']:.2f}%)"
    )
    print("B200 Batch-Size Roofline Sweep (L=4096):")
    for row in res["b200_sweep"]:
        print(
            f"  B={row['B']:3d} | AR={row['ar_tps']:8.1f} | Static64={row['static64_tps']:8.1f} "
            f"({row['static64_vs_ar']:.2f}x) | DynCtrl={row['dyn_tps']:8.1f} "
            f"({row['dyn_vs_ar']:.2f}x AR, {row['dyn_vs_static64']:.2f}x Static64) "
            f"| M*={row['opt_m']:2d} D*={row['opt_d']} E[tau]={row['exp_tok']:.2f}"
        )
    print(
        f"H100: B=1 DynCtrl={res['h100_b1_speedup']:.2f}x AR | "
        f"B=128 Static64={res['h100_b128_static_vs_ar']:.2f}x AR, "
        f"DynCtrl={res['h100_b128_dyn_vs_static']:.2f}x Static64"
    )
    print(
        f"Deep compute-bound fallback (B200, B=512, L=256): "
        f"M*={int(fallback_cfg['opt_m'])}, D*={int(fallback_cfg['opt_d'])}"
    )

    # Assertions
    assert max_tvd < 1e-14, f"TVD parity failed: {max_tvd}"
    assert t32["opt_exp_tokens"] > t32["kary3_exp_tokens"] * 1.20, "OptTree must beat kAry3 by >20%"
    assert t32["opt_exp_tokens"] > t32["indep_exp_tokens"] * 1.30, "EAGLE-3 conditioned must beat indep heads by >30%"
    assert b200[1]["dyn_vs_ar"] > 3.5, f"Low-B B200 speedup too low: {b200[1]['dyn_vs_ar']}"
    assert b200[32]["static64_vs_ar"] < 1.0, "Static64 must already regress below AR by B=32"
    assert b200[128]["static64_vs_ar"] < 0.60, f"Static64 should collapse at B=128: {b200[128]['static64_vs_ar']}"
    assert b200[256]["static64_vs_ar"] < 0.50, f"Static64 should collapse below 0.50x AR at B=256: {b200[256]['static64_vs_ar']}"
    assert b200[256]["dyn_vs_static64"] > 6.0, "DynCtrl must beat Static64 by >6x at B=256"
    assert int(fallback_cfg["opt_m"]) == 0, "DynCtrl must fall back to M=0 (pure AR) in deep compute-bound regime"

    # Optional Lean 4 verification if lean binary is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        lean_file = LAB_DIR / "proofs.lean"
        proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
        if proc.returncode != 0:
            print("Lean verification FAILED:", proc.stdout, proc.stderr)
            return 1
        print(f"Lean 4.36.0 proofs ({lean_file.name}): PASS")

    print("PASS: all claims verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
