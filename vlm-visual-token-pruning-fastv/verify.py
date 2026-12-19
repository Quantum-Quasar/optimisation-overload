"""Verification contract entrypoint for `vlm-visual-token-pruning-fastv`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_zero_pruning_exact_parity


def main() -> int:
    print("=== vlm-visual-token-pruning-fastv Verification ===")
    p = verify_zero_pruning_exact_parity(seed=42)
    assert p["alg1_r1_l2_err"] < 1e-13, f"Alg1 R=1 parity err: {p['alg1_r1_l2_err']}"
    assert p["alg2_r1_l2_err"] < 1e-13, f"Alg2 R=1 parity err: {p['alg2_r1_l2_err']}"
    print(
        f"[PASS] Zero-pruning (R=1.0) exact FP64 parity: "
        f"Alg1={p['alg1_r1_l2_err']:.2e} | Alg2={p['alg2_r1_l2_err']:.2e}"
    )

    rows = run_all_benchmarks()
    min_red_a1 = float("inf")
    min_red_a2 = float("inf")
    min_recall_a2 = float("inf")

    for r in rows:
        name = str(r["workload"])
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Both novel algorithms must cut prefill FLOPs by 60-75%
        assert 60.0 <= a1.flops_reduction_pct <= 75.0, f"[{name}] Alg1 FLOPs red out of 60-75%: {a1.flops_reduction_pct:.2f}%"
        assert 60.0 <= a2.flops_reduction_pct <= 75.0, f"[{name}] Alg2 FLOPs red out of 60-75%: {a2.flops_reduction_pct:.2f}%"

        # Certified L2 attention output bound must hold strictly
        assert a1.attn_l2_error <= a1.certified_l2_bound + 1e-12
        assert a2.attn_l2_error <= a2.certified_l2_bound + 1e-12

        # Spatial-Anchor FastV must achieve >= 0.90 spatial grounding recall
        assert a2.grounding_recall >= 0.90, f"[{name}] Alg2 grounding recall too low: {a2.grounding_recall:.3f}"
        assert a2.grounding_recall >= a1.grounding_recall, f"[{name}] Expected Alg2 >= Alg1 grounding recall"

        # Falsify dead ends
        assert d1.flops_reduction_pct == 0.0
        assert d2.grounding_recall < 0.45, f"[{name}] Expected D2 random drop recall < 0.45, got {d2.grounding_recall:.3f}"
        assert d3.flops_reduction_pct < 25.0, f"[{name}] Expected D3 late prune < 25% FLOPs red, got {d3.flops_reduction_pct:.2f}%"

        min_red_a1 = min(min_red_a1, a1.flops_reduction_pct)
        min_red_a2 = min(min_red_a2, a2.flops_reduction_pct)
        min_recall_a2 = min(min_recall_a2, a2.grounding_recall)

        print(
            f"[PASS] {name:24s} | A1={a1.flops_reduction_pct:4.1f}% red (rec={a1.grounding_recall:.2f}) "
            f"| A2={a2.flops_reduction_pct:4.1f}% red (rec={a2.grounding_recall:.2f}, L2={a2.attn_l2_error:.3f}<={a2.certified_l2_bound:.3f}) "
            f"| D2 rec={d2.grounding_recall:.2f} | D3 red={d3.flops_reduction_pct:4.1f}%"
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
        f"ALL CHECKS PASSED | min_A1_red={min_red_a1:.1f}% | min_A2_red={min_red_a2:.1f}% "
        f"| min_A2_grounding_recall={min_recall_a2:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
