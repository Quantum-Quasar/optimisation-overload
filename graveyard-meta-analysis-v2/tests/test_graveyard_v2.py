"""Unit, parity, separation, monotonicity, and Lean 4 tests for `graveyard-meta-analysis-v2`."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))

from analyze_graveyard_v2 import (  # noqa: E402
    ARCHETYPES_V2,
    BENCHMARK_DEAD_ENDS_10,
    BENCHMARK_PROMISING_6,
    CATALOG_PATH,
    LAB_WAVE_MAP,
    build_catalog_v2,
    score_graveyard_risk_v2,
)


def test_108_labs_coverage_and_exact_partition() -> None:
    catalog = build_catalog_v2(REPO_ROOT)
    meta = catalog["metadata"]

    assert len(LAB_WAVE_MAP) == 108
    assert meta["source_labs_analyzed"] == 108
    assert meta["total_graveyard_entries"] == 443
    assert meta["total_ledger_not_promising_table_rows"] == 412
    assert meta["total_claim_json_not_promising_entries"] == 295
    assert meta["archetype_count"] == 9
    assert meta["universal_laws_count"] == 15

    # Every single committed lab must have >= 1 graveyard entry
    assert all(lab["graveyard_count"] >= 1 for lab in catalog["labs"])

    # Exact integer partition completeness across all 4 axes
    total = meta["total_graveyard_entries"]
    assert sum(v["count"] for v in catalog["archetype_summary"].values()) == total
    assert sum(catalog["kind_summary"].values()) == total
    assert sum(v["count"] for v in catalog["hardware_tier_summary"].values()) == total
    assert sum(v["graveyard_entries"] for v in catalog["wave_summary"].values()) == total
    assert set(catalog["archetype_summary"].keys()) == set(ARCHETYPES_V2.keys())


def test_saved_catalog_matches_live_extraction() -> None:
    fresh = build_catalog_v2(REPO_ROOT)
    saved = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert fresh["metadata"] == saved["metadata"]
    assert fresh["archetype_summary"] == saved["archetype_summary"]
    assert fresh["wave_summary"] == saved["wave_summary"]


def test_graveyard_guard_v2_16_case_100pct_separation() -> None:
    assert len(BENCHMARK_DEAD_ENDS_10) == 10
    assert len(BENCHMARK_PROMISING_6) == 6

    for name, kwargs in BENCHMARK_DEAD_ENDS_10:
        res = score_graveyard_risk_v2(**kwargs)
        assert res["risk_score"] >= 25, f"Missed dead end {name}: {res}"
        assert res["risk_band"] in {"HIGH_RISK_REVIEW_BEFORE_GPU", "CRITICAL_DEAD_END_RISK"}

    for name, kwargs in BENCHMARK_PROMISING_6:
        res = score_graveyard_risk_v2(**kwargs)
        assert res["risk_score"] == 0, f"False positive on {name}: {res}"
        assert res["risk_band"] == "LOW_RISK_CLEAR"


def test_all_15_laws_trigger_individually_and_monotonically() -> None:
    law_cases = [
        ("L1_ROOFLINE_INVERSION", dict(overhead_ratio=1.1)),
        ("L2_CONDITIONING_COLLAPSE", dict(condition_number=1e4)),
        ("L3_FP4_NO_SR_HADAMARD", dict(uses_low_precision_without_sr_or_hadamard=True)),
        ("L4_CAPACITY_CLIFF", dict(resource_utilization_ratio=1.2)),
        ("L5_INFORMATION_COMPACTION_CLIFF", dict(compression_or_pruning_ratio=6.0)),
        ("L6_ASYNC_STALENESS_WALL", dict(async_staleness_steps=5)),
        ("L7_QUANTIZED_COMM_CROSSOVER", dict(message_size_mb=0.5)),
        ("L8_UNSTRUCTURED_SPARSITY_TRAP", dict(unstructured_sparsity=0.85)),
        ("L9_DESTRUCTIVE_COMPOSITION", dict(stacked_competing_optimizations=4)),
        ("L10_AMDAHL_SERIAL_CEILING", dict(has_unaccelerated_serial_fraction=0.6)),
        ("L11_THERMAL_POWER_TRANSIENT", dict(thermal_junction_c=86.15)),
        ("L12_PRIVACY_CRYPTO_BOUNCE_BUFFER", dict(tee_bounce_chunk_kb=4.0)),
        ("L13_ONLINE_DRIFT_COLLAPSE", dict(online_drift_instability_index=1.8)),
        ("L14_STORAGE_ZNS_WAF", dict(storage_waf=13.6)),
        ("L15_NON_POW2_SUBPAGE_ALIGNMENT", dict(has_unaligned_non_pow2_packing=True)),
    ]
    for expected_law, kwargs in law_cases:
        res = score_graveyard_risk_v2(**kwargs)
        triggered = {t["law"] for t in res["triggered_laws"]}
        assert expected_law in triggered, f"Expected {expected_law} in {triggered}"
        assert res["risk_score"] >= 20

    # Monotonicity: combining any two triggers never reduces risk score
    r_a = score_graveyard_risk_v2(thermal_junction_c=86.15)
    r_ab = score_graveyard_risk_v2(thermal_junction_c=86.15, tee_bounce_chunk_kb=4.0)
    assert r_ab["risk_score"] >= r_a["risk_score"]
    assert r_ab["risk_band"] == "CRITICAL_DEAD_END_RISK"


def test_canonical_claim_json_and_lean4_proofs() -> None:
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "graveyard-meta-analysis-v2"
    assert len(claim["claims"]) == 5

    lean_file = LAB_DIR / "proofs.lean"
    src = lean_file.read_text(encoding="utf-8")
    assert not re.search(r"\bsorry\b", src)
    assert not re.search(r"^\s*axiom\b", src, re.M)
    assert "import Mathlib" not in src
    theorems = re.findall(r"^\s*theorem\s+\w+", src, re.M)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
