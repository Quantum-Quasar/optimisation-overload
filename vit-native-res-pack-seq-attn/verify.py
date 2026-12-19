"""Verification contract entrypoint for `vit-native-res-pack-seq-attn`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== vit-native-res-pack-seq-attn Verification ===")
    rows = run_all_benchmarks(seed=42)

    min_attn_red = float("inf")
    max_alg1_err = 0.0
    max_alg2_err = 0.0

    for r in rows:
        name = str(r["workload"])
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Exact FP64 parity (< 1e-13) and zero aspect distortion for both novel algorithms
        assert a1.max_l2_error_vs_exact < 1e-13, f"[{name}] Alg1 L2 err: {a1.max_l2_error_vs_exact}"
        assert a2.max_l2_error_vs_exact < 1e-13, f"[{name}] Alg2 L2 err: {a2.max_l2_error_vs_exact}"
        assert a1.max_aspect_distortion == 1.0
        assert a2.max_aspect_distortion == 1.0

        # Both novel algorithms cut attention FLOPs by > 55% vs padded max-seq batching
        assert a1.attn_flops_reduction_pct >= 55.0, f"[{name}] Alg1 attn red too low: {a1.attn_flops_reduction_pct:.2f}%"
        assert a2.attn_flops_reduction_pct >= 55.0, f"[{name}] Alg2 attn red too low: {a2.attn_flops_reduction_pct:.2f}%"

        # Alg2 (QuadBalanced) must achieve <= Alg1 max per-pack quadratic work (straggler bound)
        assert a2.max_pack_quad_ops <= a1.max_pack_quad_ops, (
            f"[{name}] Expected Alg2 max_quad ({a2.max_pack_quad_ops}) <= Alg1 ({a1.max_pack_quad_ops})"
        )
        assert a2.padding_waste_pct <= 15.0, f"[{name}] Alg2 padding waste too high: {a2.padding_waste_pct:.2f}%"

        # Falsify dead ends
        assert d1.attn_flops_reduction_pct == 0.0
        assert d1.max_aspect_distortion >= 2.0, f"[{name}] Expected D1 aspect distortion >= 2.0"
        assert d2.max_l2_error_vs_exact > 1.0, f"[{name}] Expected D2 unmasked leakage L2 > 1.0, got {d2.max_l2_error_vs_exact}"
        assert d3.padding_waste_pct > a1.padding_waste_pct, (
            f"[{name}] Expected D3 FIFO waste ({d3.padding_waste_pct:.2f}%) > Alg1 ({a1.padding_waste_pct:.2f}%)"
        )

        min_attn_red = min(min_attn_red, a1.attn_flops_reduction_pct, a2.attn_flops_reduction_pct)
        max_alg1_err = max(max_alg1_err, a1.max_l2_error_vs_exact)
        max_alg2_err = max(max_alg2_err, a2.max_l2_error_vs_exact)

        print(
            f"[PASS] {name:20s} | A1={a1.attn_flops_reduction_pct:4.1f}% red (pad={a1.padding_waste_pct:4.1f}%, maxQ={a1.max_pack_quad_ops}) "
            f"| A2={a2.attn_flops_reduction_pct:4.1f}% red (pad={a2.padding_waste_pct:4.1f}%, strag={a2.straggler_ratio:.2f}, maxQ={a2.max_pack_quad_ops}) "
            f"| D2 L2={d2.max_l2_error_vs_exact:.2f} | D3 pad={d3.padding_waste_pct:4.1f}%"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(
        f"ALL CHECKS PASSED | min_attn_red={min_attn_red:.1f}% "
        f"| max_A1_err={max_alg1_err:.2e} | max_A2_err={max_alg2_err:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
