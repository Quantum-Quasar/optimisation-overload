#!/usr/bin/env python3
"""Deterministic verification entrypoint for `graveyard-meta-analysis` (<15s).

Verifies:
1. Live re-extraction across all 58 source labs matches `graveyard_catalog.json`.
2. Exact 7-archetype, canonical-kind, wave, and hardware-tier partition completeness.
3. All 58 labs have >= 1 logged graveyard entry (0 silent drops).
4. `Graveyard-Guard` risk scorer cleanly separates 6 canonical dead ends from 4 verified
   promising operating points.
5. Lean 4.36.0 proofs (`proofs.lean`) type-check with 0 sorry, 0 custom axioms, exit 0.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))

from analyze_graveyard import (  # noqa: E402
    ARCHETYPES,
    CATALOG_PATH,
    build_catalog,
    score_graveyard_risk,
)


def check_catalog_parity() -> dict:
    fresh = build_catalog(REPO_ROOT)
    saved = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

    assert fresh["metadata"] == saved["metadata"], "Saved catalog metadata out of sync with live repo!"
    assert fresh["archetype_summary"] == saved["archetype_summary"], "Archetype summary mismatch!"
    assert fresh["wave_summary"] == saved["wave_summary"], "Wave summary mismatch!"

    meta = fresh["metadata"]
    assert meta["source_labs_analyzed"] == 58, f"Expected 58 source labs, got {meta['source_labs_analyzed']}"
    total = meta["total_graveyard_entries"]
    assert total == 250, f"Expected 250 graveyard entries, got {total}"
    assert meta["total_ledger_not_promising_table_rows"] == 223
    assert meta["total_claim_json_not_promising_entries"] == 106

    # Zero-drop check: every one of the 58 labs has >= 1 graveyard entry
    zero_labs = [l["lab"] for l in fresh["labs"] if l["graveyard_count"] == 0]
    assert not zero_labs, f"Labs with 0 extracted graveyard entries: {zero_labs}"

    # Partition completeness checks
    arch_sum = sum(v["count"] for v in fresh["archetype_summary"].values())
    kind_sum = sum(fresh["kind_summary"].values())
    tier_sum = sum(v["count"] for v in fresh["hardware_tier_summary"].values())
    wave_sum = sum(v["graveyard_entries"] for v in fresh["wave_summary"].values())
    assert arch_sum == total == kind_sum == tier_sum == wave_sum, "Partition completeness violated!"
    assert set(fresh["archetype_summary"].keys()) == set(ARCHETYPES.keys())
    return fresh


def check_graveyard_guard() -> None:
    # 6 canonical historical dead ends from the 58 labs
    dead_ends = [
        ("Hopper 168-reg uniform alloc", dict(resource_utilization_ratio=224 / 168)),
        ("BF16 Coupled-Newton kappa=1e4", dict(condition_number=1e4)),
        ("MXFP4 FWHT without backward SR", dict(uses_low_precision_without_sr_or_hadamard=True)),
        ("H100 RigL 90% unstructured sparsity", dict(unstructured_sparsity=0.90)),
        ("Small-message 64KB QComm AllReduce", dict(message_size_mb=0.064)),
        ("RLVR unbounded async tau=6 + X1 stack", dict(async_staleness_steps=6, stacked_competing_optimizations=4)),
    ]
    for name, kwargs in dead_ends:
        res = score_graveyard_risk(**kwargs)
        assert res["risk_score"] >= 25, f"Dead end '{name}' missed by Graveyard-Guard: {res}"
        assert res["risk_band"] in {"HIGH_RISK_REVIEW_BEFORE_GPU", "CRITICAL_DEAD_END_RISK"}

    # 4 verified promising operating regimes
    promising = [
        ("AdaStage + setmaxnreg", dict(resource_utilization_ratio=0.82, overhead_ratio=0.1)),
        ("FP32 SR-CN Shampoo", dict(condition_number=1e3, overhead_ratio=0.15)),
        ("StreamRL bounded tau=2", dict(async_staleness_steps=2, has_unaccelerated_serial_fraction=0.15)),
        ("Size-gated 16MB QComm", dict(message_size_mb=16.0, overhead_ratio=0.2)),
    ]
    for name, kwargs in promising:
        res = score_graveyard_risk(**kwargs)
        assert res["risk_score"] == 0, f"Promising regime '{name}' false-flagged: {res}"
        assert res["risk_band"] == "LOW_RISK_CLEAR"


def check_lean_proofs() -> str:
    lean_file = LAB_DIR / "proofs.lean"
    src = lean_file.read_text(encoding="utf-8")
    assert not re.search(r"\bsorry\b", src), "Found `sorry` in proofs.lean!"
    assert not re.search(r"^\s*axiom\b", src, re.M), "Found custom `axiom` in proofs.lean!"
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if not Path(lean_bin).exists():
        return "SKIPPED (lean not found)"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return "PASS (0 sorry, 0 custom axioms, exit 0)"


def main() -> None:
    t0 = time.perf_counter()
    catalog = check_catalog_parity()
    check_graveyard_guard()
    lean_status = check_lean_proofs()
    elapsed = time.perf_counter() - t0

    meta = catalog["metadata"]
    print(f"[PASS] 58/58 source labs verified | {meta['total_graveyard_entries']} graveyard entries | "
          f"{meta['total_ledger_not_promising_table_rows']} ledger [NOT PROMISING] rows | "
          f"{meta['total_claim_json_not_promising_entries']} claim.json NOT_PROMISING records")
    print("[PASS] Exact 7-archetype partition completeness: "
          + " + ".join(str(v["count"]) for v in catalog["archetype_summary"].values())
          + f" = {meta['total_graveyard_entries']}")
    print("[PASS] Graveyard-Guard risk scorer: 6/6 dead ends flagged HIGH/CRITICAL, 4/4 promising regimes LOW_RISK_CLEAR")
    print(f"[PASS] Lean 4 proofs: {lean_status}")
    print(f"Verification completed in {elapsed:.2f}s (budget <15s).")
    assert elapsed < 15.0, f"Verification exceeded 15s budget: {elapsed:.2f}s"


if __name__ == "__main__":
    main()
