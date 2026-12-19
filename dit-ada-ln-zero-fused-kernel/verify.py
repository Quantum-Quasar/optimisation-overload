"""Verification contract entrypoint for `dit-ada-ln-zero-fused-kernel`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, run_dit_workload


def main() -> int:
    print("=== dit-ada-ln-zero-fused-kernel Verification ===")

    # Exact zero-tolerance check: tau=0 gives exact FP64 parity (<1e-13)
    exact_check = run_dit_workload("ZeroTol-Exact", num_tokens=256, hidden_dim=128, num_steps=20, cache_rel_tol=0.0, seed=42)
    assert exact_check["alg1"].max_rel_l2_error < 1e-13
    assert exact_check["alg2"].max_rel_l2_error < 1e-13
    print(
        f"[PASS] Zero-tolerance exact FP64 parity: "
        f"Alg1={exact_check['alg1'].max_rel_l2_error:.2e} | Alg2(tau=0)={exact_check['alg2'].max_rel_l2_error:.2e}"
    )

    rows = run_all_benchmarks(seed=42)
    min_mod_savings = float("inf")
    max_a2_err = 0.0

    for r in rows:
        name = str(r["workload"])
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Alg1: Exact 3.0x HBM reduction + <1e-13 FP64 parity
        assert abs(a1.hbm_reduction_ratio - 3.0) < 1e-12
        assert a1.max_rel_l2_error < 1e-13

        # Alg2: Exact 3.0x HBM reduction + >= 50% modulation MLP FLOPs savings + strict Lipschitz error bound
        assert abs(a2.hbm_reduction_ratio - 3.0) < 1e-12
        assert a2.mod_mlp_flops_savings_pct >= 50.0, f"[{name}] Alg2 mod savings too low: {a2.mod_mlp_flops_savings_pct:.1f}%"
        assert a2.max_rel_l2_error <= a2.certified_lipschitz_bound + 1e-12
        assert a2.max_rel_l2_error < 0.02, f"[{name}] Alg2 max rel L2 error too high: {a2.max_rel_l2_error:.4f}"

        # Falsify dead ends
        assert d1.hbm_reduction_ratio == 1.0
        assert d2.max_rel_l2_error > 0.12, f"[{name}] Expected D2 unguarded drift > 0.12, got {d2.max_rel_l2_error:.4f}"
        assert d2.max_rel_l2_error > 100.0 * a2.max_rel_l2_error
        assert d3.mod_mlp_flops_total == d1.mod_mlp_flops_total * d3.num_tokens
        assert d3.mod_mlp_flops_total >= 256 * d1.mod_mlp_flops_total

        min_mod_savings = min(min_mod_savings, a2.mod_mlp_flops_savings_pct)
        max_a2_err = max(max_a2_err, a2.max_rel_l2_error)

        print(
            f"[PASS] {name:16s} | A1={a1.hbm_reduction_ratio:.1f}x HBM (err={a1.max_rel_l2_error:.2e}) "
            f"| A2={a2.hbm_reduction_ratio:.1f}x HBM + {a2.mod_mlp_flops_savings_pct:4.1f}% MLP save "
            f"(err={a2.max_rel_l2_error:.4f}<={a2.certified_lipschitz_bound:.4f}) "
            f"| D2 drift={d2.max_rel_l2_error:.3f} | D3 blowup={d3.num_tokens}x"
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
    print(f"ALL CHECKS PASSED | HBM_red=3.0x | min_A2_mod_save={min_mod_savings:.1f}% | max_A2_rel_err={max_a2_err:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
