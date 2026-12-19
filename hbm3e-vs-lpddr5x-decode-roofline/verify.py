"""Full verification suite for `MemTier-DecodeTCO` (`hbm3e-vs-lpddr5x-decode-roofline`).

Verifies:
  1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly, >= 8 theorems,
     ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.
  2. Exact roofline ridge-point & quantization bandwidth-multiplier invariants.
  3. 3-tier interactive SLO crossover matrix across 7B/70B/405B models.
  4. Capacity-wall OOM (GDDR7 on 405B) & bandwidth-wall SLO cliffs (LPDDR5x on 70B INT4).
  5. Mean & max TCO savings vs naive HBM3e-only deployment.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    GDDR7_TIER,
    HBM3E_TIER,
    LPDDR5X_TIER,
    MODEL_7B,
    MODEL_70B,
    MODEL_405B,
    TPOT_SLO_MS,
    evaluate_decode_point,
    fleet_tco_savings_vs_hbm_only,
    run_benchmark_matrix,
    select_optimal_tier,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def verify_lean_proofs() -> int:
    lean_file = ROOT / "proofs.lean"
    assert lean_file.exists(), "proofs.lean missing"
    raw = lean_file.read_text(encoding="utf-8")
    code = _strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden `sorry` found in proofs.lean"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom `axiom` found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(lean_file)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_simulation_claims() -> dict[str, float]:
    # 1. Verify normalized $/TB/s-hr ordering: LPDDR5x < GDDR7 < HBM3e
    assert LPDDR5X_TIER.cost_per_tbs_hour_usd() < GDDR7_TIER.cost_per_tbs_hour_usd()
    assert GDDR7_TIER.cost_per_tbs_hour_usd() < HBM3E_TIER.cost_per_tbs_hour_usd()

    # 2. Verify roofline ridge points (FP8)
    assert abs(HBM3E_TIER.ridge_point_flops_per_byte("fp8") - 562.5) < 1e-6
    assert abs(GDDR7_TIER.ridge_point_flops_per_byte("fp8") - (800000.0 / 1800.0)) < 1e-6
    assert abs(LPDDR5X_TIER.ridge_point_flops_per_byte("fp8") - 312.5) < 1e-6

    # 3. Verify quantization weight-byte reduction multipliers (2x, 4x, 8x)
    for model in (MODEL_7B, MODEL_70B, MODEL_405B):
        w_fp16 = model.weight_bytes_gb("fp16")
        assert abs(w_fp16 / model.weight_bytes_gb("fp8") - 2.0) < 1e-9
        assert abs(w_fp16 / model.weight_bytes_gb("int4") - 4.0) < 1e-9
        assert abs(w_fp16 / model.weight_bytes_gb("int2") - 8.0) < 1e-9

    # 4. Verify 3-tier crossover matrix and win counts
    rows = run_benchmark_matrix(seq_len=4096, require_slo=True)
    assert len(rows) == 14
    summary = fleet_tco_savings_vs_hbm_only(seq_len=4096)
    assert int(summary["lpddr5x_wins"]) == 4
    assert int(summary["gddr7_wins"]) == 6
    assert int(summary["hbm3e_wins"]) == 4
    assert summary["mean_pct_savings_vs_hbm_only"] >= 20.0
    assert summary["max_pct_savings_vs_hbm_only"] >= 45.0

    # 5. Verify specific graveyard cliffs
    # (a) LPDDR5x bandwidth wall on 70B INT4 B=1 (> 50ms SLO)
    lp_70b_i4 = evaluate_decode_point(LPDDR5X_TIER, MODEL_70B, "int4", batch_size=1)
    assert lp_70b_i4.fits_node and not lp_70b_i4.slo_compliant and lp_70b_i4.tpot_ms > TPOT_SLO_MS

    # (b) GDDR7 capacity wall OOM on 405B INT4 B=32 & 405B FP8 B=64
    gd_405b_i4 = evaluate_decode_point(GDDR7_TIER, MODEL_405B, "int4", batch_size=32)
    gd_405b_f8 = evaluate_decode_point(GDDR7_TIER, MODEL_405B, "fp8", batch_size=64)
    assert not gd_405b_i4.fits_node
    assert not gd_405b_f8.fits_node

    # (c) HBM3e beats GDDR7 on 70B INT4 B=128 due to GDDR7 PCIe TP sharding cost
    best_70b_128, evals_70b_128 = select_optimal_tier(MODEL_70B, "int4", batch_size=128)
    assert best_70b_128 is not None and best_70b_128.tier_name == "HBM3e"
    assert evals_70b_128["HBM3e"].cost_per_m_tokens_usd < evals_70b_128["GDDR7"].cost_per_m_tokens_usd

    # (d) LPDDR5x beats both GDDR7 and HBM3e on 7B INT4 B=64 while meeting 50ms SLO
    best_7b_64, evals_7b_64 = select_optimal_tier(MODEL_7B, "int4", batch_size=64)
    assert best_7b_64 is not None and best_7b_64.tier_name == "LPDDR5x"
    assert evals_7b_64["LPDDR5x"].slo_compliant

    return summary


def main() -> int:
    n_theorems = verify_lean_proofs()
    summary = verify_simulation_claims()
    print(
        f"PASS: {n_theorems} Lean 4 theorems verified | "
        f"3-tier wins (LPDDR5x={int(summary['lpddr5x_wins'])}, "
        f"GDDR7={int(summary['gddr7_wins'])}, HBM3e={int(summary['hbm3e_wins'])}) | "
        f"Mean TCO savings vs HBM3e-only: {summary['mean_pct_savings_vs_hbm_only']:.1f}% "
        f"(max {summary['max_pct_savings_vs_hbm_only']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
