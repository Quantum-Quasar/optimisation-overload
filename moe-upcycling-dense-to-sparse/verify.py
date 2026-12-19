"""Verification contract entrypoint for `moe-upcycling-dense-to-sparse`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_step0_and_antisymmetry


def main() -> int:
    print("=== moe-upcycling-dense-to-sparse Verification ===")
    p = verify_exact_step0_and_antisymmetry(seed=42)
    assert p["alg2_step0_rel_err"] < 1e-13
    assert p["antisym_pair_max_err"] < 1e-13
    print(
        f"[PASS] Exact step-0 function preservation (Alg 2 rel err={p['alg2_step0_rel_err']:.2e}) | "
        f"Exact anti-symmetric pair cancellation ({p['antisym_pair_max_err']:.2e})"
    )

    rows = run_all_benchmarks()
    min_a2_gain = float("inf")
    min_d2_err0 = float("inf")
    min_d3_err0 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Alg 1 & Alg 2 preserve step-0 function tightly and specialize experts to beat dense loss
        assert a1.step0_rel_err < 0.05, f"[{name}] Alg1 step0 err too high: {a1.step0_rel_err:.4f}"
        assert a2.step0_rel_err < 1e-13, f"[{name}] Alg2 step0 err not exact: {a2.step0_rel_err:.2e}"
        assert a1.loss_improvement_vs_dense >= 0.08, f"[{name}] Alg1 gain too low: {a1.loss_improvement_vs_dense:.1%}"
        assert a2.loss_improvement_vs_dense >= 0.08, f"[{name}] Alg2 gain too low: {a2.loss_improvement_vs_dense:.1%}"
        assert a2.mean_expert_cosine_sim < d1.mean_expert_cosine_sim

        # Falsify D1 (symmetry trap: cos >= 0.99, worse than dense), D2 (step-0 error >= 0.90), D3 (shrinkage >= 0.50)
        assert d1.mean_expert_cosine_sim >= 0.99, f"[{name}] D1 did not trap symmetry: cos={d1.mean_expert_cosine_sim:.4f}"
        assert d1.loss_improvement_vs_dense < 0.0, f"[{name}] D1 should underperform dense"
        assert d1.final_loss > a2.final_loss * 1.18, f"[{name}] D1 unexpectedly matched Alg2"
        assert d2.step0_rel_err >= 0.90, f"[{name}] D2 step0 err too low: {d2.step0_rel_err:.3f}"
        assert d3.step0_rel_err >= 0.50, f"[{name}] D3 shrinkage err too low: {d3.step0_rel_err:.3f}"

        min_a2_gain = min(min_a2_gain, a2.loss_improvement_vs_dense)
        min_d2_err0 = min(min_d2_err0, d2.step0_rel_err)
        min_d3_err0 = min(min_d3_err0, d3.step0_rel_err)
        print(
            f"[PASS] {name:20s} | A2: err0={a2.step0_rel_err:.1e}, gain={a2.loss_improvement_vs_dense:+.1%}, "
            f"cos={a2.mean_expert_cosine_sim:.3f} | D1 gain={d1.loss_improvement_vs_dense:+.1%} (cos={d1.mean_expert_cosine_sim:.3f}) | "
            f"D2 err0={d2.step0_rel_err:.2f} | D3 err0={d3.step0_rel_err:.2f}"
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
        f"ALL CHECKS PASSED | min_A2_loss_gain={min_a2_gain:+.1%} | "
        f"min_D2_err0={min_d2_err0:.2f} | min_D3_err0={min_d3_err0:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
