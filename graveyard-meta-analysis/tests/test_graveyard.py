"""Unit, parity, partition-completeness, risk-scorer, and Lean hygiene tests."""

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

from analyze_graveyard import (  # noqa: E402
    ARCHETYPES,
    CATALOG_PATH,
    build_catalog,
    score_graveyard_risk,
)


def test_58_labs_complete_extraction():
    catalog = build_catalog(REPO_ROOT)
    meta = catalog["metadata"]
    assert meta["source_labs_analyzed"] == 58
    assert meta["total_graveyard_entries"] == 250
    assert meta["total_ledger_not_promising_table_rows"] == 223
    assert meta["total_claim_json_not_promising_entries"] == 106
    assert all(lab["graveyard_count"] >= 1 for lab in catalog["labs"])


def test_catalog_json_in_sync():
    fresh = build_catalog(REPO_ROOT)
    saved = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert fresh["metadata"] == saved["metadata"]
    assert fresh["archetype_summary"] == saved["archetype_summary"]
    assert fresh["wave_summary"] == saved["wave_summary"]


def test_partition_completeness_across_all_axes():
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    total = catalog["metadata"]["total_graveyard_entries"]
    assert sum(v["count"] for v in catalog["archetype_summary"].values()) == total
    assert sum(catalog["kind_summary"].values()) == total
    assert sum(v["count"] for v in catalog["hardware_tier_summary"].values()) == total
    assert sum(v["graveyard_entries"] for v in catalog["wave_summary"].values()) == total
    assert set(catalog["archetype_summary"].keys()) == set(ARCHETYPES.keys())


def test_graveyard_guard_all_10_laws():
    assert score_graveyard_risk(overhead_ratio=1.2)["risk_score"] >= 35
    assert score_graveyard_risk(condition_number=1e4)["risk_score"] >= 30
    assert score_graveyard_risk(uses_low_precision_without_sr_or_hadamard=True)["risk_score"] >= 30
    assert score_graveyard_risk(resource_utilization_ratio=1.33)["risk_score"] >= 40
    assert score_graveyard_risk(compression_or_pruning_ratio=5.5)["risk_score"] >= 28
    assert score_graveyard_risk(async_staleness_steps=4)["risk_score"] >= 30
    assert score_graveyard_risk(message_size_mb=1.0)["risk_score"] >= 25
    assert score_graveyard_risk(unstructured_sparsity=0.90)["risk_score"] >= 25
    assert score_graveyard_risk(stacked_competing_optimizations=3)["risk_score"] >= 22
    assert score_graveyard_risk(has_unaccelerated_serial_fraction=0.6)["risk_score"] >= 20

    # Clean operating point triggers 0 laws
    clean = score_graveyard_risk(
        overhead_ratio=0.1,
        condition_number=100.0,
        resource_utilization_ratio=0.75,
        compression_or_pruning_ratio=2.0,
        async_staleness_steps=1,
        message_size_mb=16.0,
        unstructured_sparsity=0.0,
        stacked_competing_optimizations=2,
        has_unaccelerated_serial_fraction=0.1,
    )
    assert clean["risk_score"] == 0
    assert clean["risk_band"] == "LOW_RISK_CLEAR"


def test_claim_json_canonical_v1():
    claim = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "graveyard-meta-analysis"
    assert len(claim["claims"]) >= 5
    for c in claim["claims"]:
        assert {"id", "pathway", "verdict", "metric", "regime"} <= set(c.keys())
        assert c["verdict"] in {"PROMISING", "MIXED", "NOT_PROMISING"}


def test_lean4_proofs_hygiene_and_compile():
    lean_file = LAB_DIR / "proofs.lean"
    src = lean_file.read_text(encoding="utf-8")
    assert not re.search(r"\bsorry\b", src)
    assert not re.search(r"^\s*axiom\b", src, re.M)
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
