#!/usr/bin/env python3
"""Deterministic verification entrypoint for `carbon-aware-geo-training-sched/`.

Runs in <5s on CPU, checks all 4 schedulers, exact lifecycle CO2 accounting,
all 3 graveyard falsification thresholds, canonical claim.json v1 schema,
and machine-checked Lean 4 proofs (`proofs.lean`). Exits 0 on PASS.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from carbon_models import ClusterCarbonConfig, migration_breakeven_delta_ci  # noqa: E402
from schedulers import run_all_benchmarks  # noqa: E402


def _find_lean_binary() -> str | None:
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.exists() and os.access(elan_lean, os.X_OK):
        return str(elan_lean)
    return shutil.which("lean")


def check_breakeven_formula() -> None:
    """Gate 1: Verify exact migration break-even Delta_CI* formula for sync vs async pre-staging."""
    cfg = ClusterCarbonConfig()
    # Sync: 45 kg / (0.5 MWh * 1h) = 90.0 gCO2eq/kWh for 1h dwell
    d_sync_1h = migration_breakeven_delta_ci(cfg.mig_sync_co2_kg, cfg.p_active_kw, dwell_h=1.0)
    # Async: 12 kg / (0.5 MWh * 2h) = 12.0 gCO2eq/kWh for 2h dwell
    d_async_2h = migration_breakeven_delta_ci(cfg.mig_async_co2_kg, cfg.p_active_kw, dwell_h=2.0)
    assert abs(d_sync_1h - 90.0) < 1e-9
    assert abs(d_async_2h - 12.0) < 1e-9
    print(
        f"[PASS] Gate 1: Exact migration break-even Delta_CI* — Sync(1h)={d_sync_1h:.1f} g/kWh "
        f"vs Async(2h)={d_async_2h:.1f} g/kWh (7.5x lower barrier)"
    )


def check_main_comparison_and_graveyard() -> None:
    """Gates 2-4: Verify EmbodiedOpt-CarbonSched & all 3 [NOT PROMISING] graveyard cliffs."""
    res = run_all_benchmarks(seed=42)
    st = res["static_usw"]
    naive = res["naive_chase"]
    tp = res["temporal_pause"]
    dp = res["embodied_opt"]

    # Gate 2: EmbodiedOpt-CarbonSched beats all 3 baselines with 100% SLO compliance
    dp_savings_pct = (st["total_co2_kg"] - dp["total_co2_kg"]) / st["total_co2_kg"] * 100.0
    assert dp["deadline_met"] == 1.0
    assert dp["n_pauses"] == 0.0
    assert dp_savings_pct > 34.0, f"Expected >34% CO2 reduction vs static, got {dp_savings_pct:.2f}%"
    assert dp["total_co2_kg"] < naive["total_co2_kg"] - 800.0
    assert dp["total_co2_kg"] < tp["total_co2_kg"] - 6500.0
    print(
        f"[PASS] Gate 2: EmbodiedOpt-CarbonSched total={dp['total_co2_kg']:.1f} kg "
        f"(-{dp_savings_pct:.2f}% vs Static {st['total_co2_kg']:.1f} kg; "
        f"beats Naive {naive['total_co2_kg']:.1f} kg by {naive['total_co2_kg']-dp['total_co2_kg']:.1f} kg "
        f"and Temporal {tp['total_co2_kg']:.1f} kg by {tp['total_co2_kg']-dp['total_co2_kg']:.1f} kg)"
    )

    # Gate 3a (Graveyard 1): Naive greedy chasing WAN thrash
    mig_ratio = naive["mig_co2_kg"] / max(dp["mig_co2_kg"], 1e-9)
    assert naive["n_migrations"] >= 20
    assert naive["mig_co2_kg"] > 900.0
    assert mig_ratio > 5.0
    print(
        f"[PASS] Gate 3a (Graveyard 1 — Naive WAN thrash): {int(naive['n_migrations'])} blocking migs "
        f"burning {naive['mig_co2_kg']:.1f} kg ({mig_ratio:.2f}x higher than EmbodiedOpt {dp['mig_co2_kg']:.1f} kg)"
    )

    # Gate 3b (Graveyard 2): Pure temporal pausing inflates total CO2 above embodied break-even
    sw = {r["embodied_kg_per_h"]: r for r in res["embodied_sweep"]}
    assert sw[25.0]["temporal_delta_vs_static_pct"] < 0.0
    assert sw[40.0]["temporal_delta_vs_static_pct"] > 1.5
    assert sw[100.0]["temporal_delta_vs_static_pct"] > 12.0
    assert sw[100.0]["dp_savings_vs_static_pct"] > 25.0
    print(
        f"[PASS] Gate 3b (Graveyard 2 — Embodied-carbon pause inflation): Temporal flips from "
        f"{sw[25.0]['temporal_delta_vs_static_pct']:+.2f}% (25 kg/h) to "
        f"{sw[40.0]['temporal_delta_vs_static_pct']:+.2f}% (40 kg/h) and "
        f"{sw[100.0]['temporal_delta_vs_static_pct']:+.2f}% (100 kg/h), while EmbodiedOpt saves "
        f"-{sw[100.0]['dp_savings_vs_static_pct']:.2f}%"
    )

    # Gate 3c (Graveyard 3): Zero-slack / threshold temporal pausing violates deadline SLO
    sl = {int(r["slack_h"]): r for r in res["slack_sweep"]}
    assert sl[0]["temporal_deadline_met"] == 0.0 and sl[0]["temporal_shortfall_h"] > 65.0
    assert sl[48]["temporal_deadline_met"] == 0.0 and sl[48]["temporal_shortfall_h"] > 45.0
    assert sl[0]["dp_deadline_met"] == 1.0 and sl[48]["dp_deadline_met"] == 1.0
    print(
        f"[PASS] Gate 3c (Graveyard 3 — Deadline SLO violation): Threshold temporal misses deadline "
        f"by {sl[0]['temporal_shortfall_h']:.1f}h at 0h slack (SLO=0), while EmbodiedOpt hits SLO=1"
    )


def check_lean_proofs_and_schema() -> None:
    """Gate 5: Verify Lean 4 proofs (0 sorry, 0 axioms, 0 Mathlib) and canonical claim.json schema."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), "Missing proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("--")]
    code_body = "\n".join(code_lines)
    while "/-" in code_body and "-/" in code_body:
        s_idx = code_body.index("/-")
        e_idx = code_body.index("-/", s_idx + 2) + 2
        code_body = code_body[:s_idx] + code_body[e_idx:]

    assert "import Mathlib" not in code_body, "Forbidden import Mathlib found in proofs.lean"
    assert "sorry" not in code_body, "Forbidden `sorry` found in proofs.lean"
    assert "\naxiom " not in ("\n" + code_body), "Forbidden custom `axiom` found in proofs.lean"
    theorem_count = code_body.count("theorem ")
    assert theorem_count >= 6, f"Expected >=6 theorems in proofs.lean, found {theorem_count}"

    lean_bin = _find_lean_binary()
    assert lean_bin is not None, "Lean 4 binary not found ($HOME/.elan/bin/lean or PATH)"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    claim_path = LAB_DIR / "claim.json"
    assert claim_path.exists(), "Missing claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "carbon-aware-geo-training-sched"
    not_promising = [c for c in claim["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3, f"Expected >=3 NOT_PROMISING claims, found {len(not_promising)}"

    print(
        f"[PASS] Gate 5: Lean 4 verified ({theorem_count} pure Init theorems, 0 sorry, 0 axioms) "
        f"& claim.json v1 valid ({len(claim['claims'])} claims, {len(not_promising)} NOT_PROMISING)"
    )


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying carbon-aware-geo-training-sched (Wave 21) ===")
    check_breakeven_formula()
    check_main_comparison_and_graveyard()
    check_lean_proofs_and_schema()
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"Verification exceeded 20s CPU budget: {elapsed:.2f}s"
    print(f"=== ALL GATES PASSED in {elapsed:.2f}s (<20s CPU budget) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
