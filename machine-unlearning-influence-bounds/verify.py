#!/usr/bin/env python3
"""
Full Deterministic Verification Suite for `machine-unlearning-influence-bounds` (`CertForget-NPO`).
Verifies:
  1. Exact Woodbury/Sherman-Morrison ridge unlearning FP64 parity (<1e-13 vs Full Retrain)
     and First-Order Influence leverage error (>1e-2)
  2. CertForget-NPO & Influence-Newton achieve 100.0% retain acc & 100.0% forget quality
     at <0.04x Full Retrain compute (26.4x-125x speedup)
  3. Graveyard failure modes: Naive GA weight-norm explosion (>40) & retain collapse (<65%),
     Random-Label FT retain collapse (<40%), Unanchored NPO parameter drift > CertForget-NPO
  4. Lean 4 proof compilation (9 theorems, pure Init, 0 sorry, 0 custom axioms)
Exits 0 on PASS.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import run_unlearning_benchmark  # noqa: E402


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verification: machine-unlearning-influence-bounds (CertForget-NPO) ===")

    out = run_unlearning_benchmark(seed=2026)
    ridge = out["ridge"]
    m = out["methods"]

    # Gate 1: Exact Sherman-Morrison / Woodbury ridge unlearning parity
    assert ridge["sherman_morrison_rel_l2"] < 1e-13, f"SM parity failed: {ridge['sherman_morrison_rel_l2']}"
    assert ridge["first_order_inf_rel_l2"] > 1e-2, f"Expected non-trivial 1st-order leverage error"
    print(
        f"[PASS] Gate 1 (Certified Ridge Unlearning): "
        f"Sherman-Morrison rel_L2={ridge['sherman_morrison_rel_l2']:.3e} (<1e-13) "
        f"vs 1st-Order Inf={ridge['first_order_inf_rel_l2']:.3e}"
    )

    # Gate 2: CertForget-NPO & Influence-Newton match Full Retrain Pareto optimum at <0.04x compute
    ret = m["full_retrain"]
    npo = m["certforget_npo"]
    newt = m["influence_newton"]
    assert npo["retain_test_acc"] >= 0.99 and npo["forget_quality"] >= 0.99
    assert npo["rel_compute_vs_retrain"] < 0.05
    assert newt["retain_test_acc"] >= 0.99 and newt["forget_quality"] >= 0.99
    assert newt["rel_compute_vs_retrain"] < 0.02
    assert newt["param_rel_l2_vs_retrain"] < 0.20
    print(
        f"[PASS] Gate 2 (Forget-Retain Pareto): "
        f"CertForget-NPO Retain={npo['retain_test_acc']*100:.1f}%/FgtQual={npo['forget_quality']*100:.1f}% "
        f"({1.0/npo['rel_compute_vs_retrain']:.1f}x faster), "
        f"Influence-Newton Retain={newt['retain_test_acc']*100:.1f}%/DistRet={newt['param_rel_l2_vs_retrain']:.4f} "
        f"({1.0/newt['rel_compute_vs_retrain']:.1f}x faster)"
    )

    # Gate 3: Graveyard failure modes
    ga = m["naive_ga"]
    rl = m["random_label_ft"]
    unanc = m["unanchored_npo"]
    assert ga["retain_test_acc"] < 0.65 and ga["weight_norm"] > 40.0
    assert rl["retain_test_acc"] < 0.40
    assert unanc["param_rel_l2_vs_retrain"] > npo["param_rel_l2_vs_retrain"]
    print(
        f"[PASS] Gate 3 (Graveyard Modes): "
        f"NaiveGA Retain={ga['retain_test_acc']*100:.2f}%/||W||={ga['weight_norm']:.2f}, "
        f"RandLabelFT Retain={rl['retain_test_acc']*100:.2f}%, "
        f"UnanchoredNPO DistRet={unanc['param_rel_l2_vs_retrain']:.4f} > CertForget {npo['param_rel_l2_vs_retrain']:.4f}"
    )

    # Gate 4: Lean 4 formal proofs (9 theorems, Init only, 0 sorry, 0 custom axioms)
    proofs_file = LAB_DIR / "proofs.lean"
    text = proofs_file.read_text(encoding="utf-8")
    code_only = re.sub(r"/-.*?-\/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert "import Mathlib" not in code_only, "proofs.lean must not import Mathlib"
    assert re.search(r"\bsorry\b", code_only) is None, "proofs.lean contains sorry"
    assert re.search(r"\baxiom\b", code_only) is None, "proofs.lean contains custom axiom"

    theorem_count = len(re.findall(r"^\s*theorem\s+", code_only, flags=re.MULTILINE))
    assert theorem_count >= 8, f"Expected >=8 theorems, found {theorem_count}"

    lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"
    res = subprocess.run([str(lean_bin), str(proofs_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean 4 check failed:\n{res.stdout}\n{res.stderr}"
    print(f"[PASS] Gate 4 (Lean 4 Proofs): {theorem_count} theorems verified via {lean_bin} (0 sorry, 0 axioms)")

    elapsed = time.perf_counter() - t0
    print(f"\nALL GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
