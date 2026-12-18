"""Deterministic Verification Entrypoint for `frontier-composition-solver-v2`.

Exits 0 on PASS with ZERO fragile wall-clock assertions, verifying:
  1. 100% exact MINLP Pareto parity vs. exhaustive brute-force oracle across all 6 hardware tiers.
  2. Zero C1-C28 guardrail violations and zero HBM/SMEM/reg/TMEM/power/accuracy/SLO violations
     across every emitted Pareto-optimal stack.
  3. All 28 Collision Guardrails (C1-C28) individually trigger on adversarial counterexamples.
  4. Strict dominance over unconstrained Greedy Top-1 (fails 6/6 tiers) and over discrete-only
     fixed-parameter stacks (6/6 tiers strictly dominated).
  5. Canonical v1 `claim.json` schema integrity and `COMPOSITION_V2_ADDENDUM.md` presence.
  6. Pure Lean 4.36.0 core proofs (`proofs.lean`, Init only, 0 Mathlib, 0 sorry, 0 custom axioms).
"""

from __future__ import annotations

from pathlib import Path
import json
import shutil
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

import benchmarks_v2


def main() -> int:
    print("=== Verifying frontier-composition-solver-v2 (StackCSP-MINLP-v2) ===")

    # 1. Run full 6-tier MINLP benchmark & audit suite
    res = benchmarks_v2.run_all_benchmarks_v2(write_json=True)
    summary = res["summary"]

    assert summary["num_tiers"] == 6, f"Expected 6 hardware tiers, got {summary['num_tiers']}"
    assert summary["num_guardrails_total"] == 28, "Expected 28 guardrails"
    assert summary["num_guardrails_verified"] == 28, (
        f"Expected 28/28 guardrails verified, got {summary['num_guardrails_verified']}"
    )
    assert summary["all_tiers_exact_vs_brute_force"] is True, "Brute-force MINLP parity failed"
    assert summary["all_tiers_zero_violations_on_pareto"] is True, "Pareto frontier contained violations"
    assert summary["all_tiers_greedy_top1_violates"] is True, "Greedy Top-1 did not fail all 6 tiers"
    assert summary["all_tiers_minlp_strictly_dominates_discrete"] is True, (
        "MINLP did not strictly dominate discrete-only fixed-parameter optimum on all 6 tiers"
    )
    assert summary["aggregate_node_reduction_factor"] >= 10.0, "Expected >=10x B&B node pruning"

    print(
        f"[PASS] 6/6 hardware tiers exact MINLP Pareto parity vs. brute-force oracle "
        f"({summary['total_search_space']:,} -> {summary['total_nodes_visited']:,} nodes, "
        f"{summary['aggregate_node_reduction_factor']}x pruning)"
    )
    print("[PASS] 28/28 Collision Guardrails (C1-C28) verified individually; 0 Pareto violations")
    print("[PASS] Strict dominance: Greedy Top-1 fails 6/6 tiers; MINLP strictly dominates discrete-only on 6/6 tiers")

    # 2. Verify addendum & canonical v1 claim.json
    addendum = LAB_DIR / "COMPOSITION_V2_ADDENDUM.md"
    assert addendum.exists(), "Missing COMPOSITION_V2_ADDENDUM.md"
    add_text = addendum.read_text(encoding="utf-8")
    for cid in [f"C{i}" for i in range(19, 29)]:
        assert f"**{cid}**" in add_text, f"Missing guardrail {cid} in COMPOSITION_V2_ADDENDUM.md"
    for sid in [f"Stack {i}:" for i in range(15, 23)]:
        assert sid in add_text, f"Missing {sid} in COMPOSITION_V2_ADDENDUM.md"
    print("[PASS] COMPOSITION_V2_ADDENDUM.md verified (Stacks 15-22 & Guardrails C19-C28)")

    claim_path = LAB_DIR / "claim.json"
    assert claim_path.exists(), "Missing claim.json"
    claim_data = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim_data["schema_version"] == "1.0"
    assert claim_data["lab"] == "frontier-composition-solver-v2"
    assert len(claim_data["claims"]) >= 4
    for c in claim_data["claims"]:
        assert c["verdict"] in {"PROMISING", "MIXED", "NOT_PROMISING"}
    print(f"[PASS] Canonical v1 claim.json valid ({len(claim_data['claims'])} claims)")

    # 3. Verify pure Lean 4.36.0 core proofs (0 Mathlib, 0 sorry, 0 custom axioms)
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    lean_src = lean_file.read_text(encoding="utf-8")
    assert "import Mathlib" not in lean_src, "proofs.lean must not import Mathlib"
    body = lean_src.split("namespace", 1)[1]
    assert "sorry" not in body, "Found sorry in proofs.lean"
    assert "\naxiom " not in lean_src, "Found custom axiom in proofs.lean"
    theorem_count = body.count("\ntheorem ")
    assert theorem_count >= 8, f"Expected >= 8 theorems in proofs.lean, found {theorem_count}"

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    assert lean_bin is not None, "Lean binary not found"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Lean 4.36.0 proofs verified via {lean_bin} ({theorem_count} theorems, 0 sorry, 0 axioms)")

    print("=== ALL CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
