"""Verification entrypoint for zkml-snark-quantized-inference."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import MLPShape, compute_pareto_frontier  # noqa: E402


def main() -> int:
    res = compute_pareto_frontier(MLPShape(), target_rel_l2_err=0.01, seed=2026)

    best = res["best_pareto_point"]
    l16 = res["lasso_16bit_c2"]
    f3 = res["f3_unscaled_int4"]

    # Algo 1 exact prime-field SNARK witness checks (0 violations)
    assert l16["constraint_violations"] == 0, f"Lasso 16-bit witness violations: {l16}"
    assert best["constraint_violations"] == 0, f"Best Pareto witness violations: {best}"
    assert res["lasso16_vs_f2_table_reduction_x"] == 128.0, "Expected exact 128x table reduction at b=16, c=2"

    # Algo 2 Pareto & prover speedup gates
    assert best["rel_l2_err"] <= 0.01, f"Best Pareto point exceeded 1% err: {best}"
    assert res["best_vs_f1_prover_speedup_x"] >= 8.0, f"Speedup vs F1 too small: {res['best_vs_f1_prover_speedup_x']}"
    assert res["best_vs_f2_prover_speedup_x"] >= 4.0, f"Speedup vs F2 too small: {res['best_vs_f2_prover_speedup_x']}"
    assert len(res["pareto_frontier"]) >= 3, "Pareto frontier should have >= 3 points"

    # F3 falsification gate: aggressive 4-bit quantization destroys inference accuracy
    assert f3["rel_l2_err"] > 0.30, f"F3 int4 error too small: {f3['rel_l2_err']}"

    lean_bin = Path("/usr/bin/lean")
    lean_status = "SKIPPED"
    if lean_bin.exists():
        proc = subprocess.run([str(lean_bin), str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stderr}\n{proc.stdout}"
        lean_status = "PASS"

    summary = {
        "status": "PASS",
        "lean4_status": lean_status,
        "best_bit_width": best["bit_width"],
        "best_limbs": best["limbs"],
        "best_rel_l2_err": best["rel_l2_err"],
        "best_table_rows": best["table_rows"],
        "best_domain_size": best["domain_size"],
        "best_prover_cost": best["prover_cost"],
        "lasso16_rel_l2_err": l16["rel_l2_err"],
        "lasso16_table_rows": l16["table_rows"],
        "lasso16_domain_size": l16["domain_size"],
        "f1_domain_size": res["f1_bit_decomp_16bit"]["domain_size"],
        "f1_prover_cost": res["f1_bit_decomp_16bit"]["prover_cost"],
        "f2_table_rows": res["f2_monolithic_halo2_16bit"]["table_rows"],
        "f2_domain_size": res["f2_monolithic_halo2_16bit"]["domain_size"],
        "f2_prover_cost": res["f2_monolithic_halo2_16bit"]["prover_cost"],
        "f3_int4_rel_l2_err": f3["rel_l2_err"],
        "lasso16_vs_f2_table_reduction_x": res["lasso16_vs_f2_table_reduction_x"],
        "lasso16_vs_f2_prover_speedup_x": res["lasso16_vs_f2_prover_speedup_x"],
        "lasso16_vs_f1_prover_speedup_x": res["lasso16_vs_f1_prover_speedup_x"],
        "best_vs_f1_prover_speedup_x": res["best_vs_f1_prover_speedup_x"],
        "best_vs_f2_prover_speedup_x": res["best_vs_f2_prover_speedup_x"],
        "pareto_frontier_count": len(res["pareto_frontier"]),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
