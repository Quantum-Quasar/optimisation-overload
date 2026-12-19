"""Unit, SLO-isolation, and graveyard tests for `multi-tenant-slo-gpu-mig-mps`."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from gpu_fabric import default_h100_fabric
from schedulers import (
    DECODE_SLO_MS,
    EMBED_SLO_MS,
    run_dedicated_unshared,
    run_hybmig_mps_gate,
    run_static_mig,
    run_temporal_timeslicing,
    run_uncapped_mps,
)
from workloads import generate_multitenant_trace


def test_mig_7_slice_capacity_conservation():
    f = default_h100_fabric()
    ok1, s1, m1 = f.validate_mig_partition(["3g.40gb", "4g.40gb"])
    assert ok1 and s1 == 7 and m1 == pytest.approx(80.0)

    ok2, s2, m2 = f.validate_mig_partition(["3g.40gb", "2g.20gb", "2g.20gb"])
    assert ok2 and s2 == 7 and m2 == pytest.approx(80.0)

    # Exceeding 7 slices must return invalid
    ok_bad, s_bad, _ = f.validate_mig_partition(["4g.40gb", "4g.40gb"])
    assert ok_bad is False and s_bad == 8


def test_five_way_slo_and_utilization_dominance():
    f = default_h100_fabric()
    trace = generate_multitenant_trace(num_ticks=1000, seed=42)

    ded = run_dedicated_unshared(f, trace)
    ts = run_temporal_timeslicing(f, trace)
    mps = run_uncapped_mps(f, trace)
    smig = run_static_mig(f, trace)
    hyb = run_hybmig_mps_gate(f, trace, enable_admission_gate=True)

    # Only Dedicated, Static-MIG, and HybMIG-MPS-Gate meet all SLOs
    assert ded.all_slos_met is True
    assert smig.all_slos_met is True
    assert hyb.all_slos_met is True
    assert ts.all_slos_met is False
    assert mps.all_slos_met is False

    # HybMIG-MPS-Gate dominates Static-MIG on prefill throughput & utilization at exact Decode parity
    assert hyb.decode_p99_ms == pytest.approx(smig.decode_p99_ms)
    assert hyb.prefill_throughput_req_per_s > 1.6 * smig.prefill_throughput_req_per_s
    assert hyb.effective_gpu_utilization > smig.effective_gpu_utilization
    assert hyb.effective_gpu_utilization > 2.4 * ded.effective_gpu_utilization


def test_graveyard_g1_temporal_and_g2_uncapped_mps():
    f = default_h100_fabric()
    trace = generate_multitenant_trace(num_ticks=1000, seed=42)

    ts = run_temporal_timeslicing(f, trace)
    mps = run_uncapped_mps(f, trace)
    assert ts.decode_p99_ms > DECODE_SLO_MS
    assert ts.decode_slo_attainment < 0.70
    assert mps.decode_p99_ms > DECODE_SLO_MS
    assert mps.decode_slo_attainment < 0.75


def test_graveyard_g3_static_7x1g_fragmentation():
    f = default_h100_fabric()
    res_70b = f.check_model_placement_on_mig(70.0, ["1g.10gb"] * 7)
    res_8b = f.check_model_placement_on_mig(16.0, ["1g.10gb"] * 7)
    res_small = f.check_model_placement_on_mig(8.0, ["1g.10gb"] * 7)

    assert res_70b["fits_in_partition"] is False and res_70b["fits_unpartitioned_gpu"] is True
    assert res_8b["fits_in_partition"] is False and res_8b["fits_unpartitioned_gpu"] is True
    assert res_small["feasible_instances"] == 7


def test_graveyard_g4_ungated_4g_mps_ablation():
    f = default_h100_fabric()
    trace = generate_multitenant_trace(num_ticks=1000, seed=42)

    ungated = run_hybmig_mps_gate(f, trace, enable_admission_gate=False)
    gated = run_hybmig_mps_gate(f, trace, enable_admission_gate=True)

    # Decode stays isolated on 3g in both, but Embedding breaches SLO without gate!
    assert ungated.decode_slo_attainment == 1.0
    assert ungated.embed_p99_ms > EMBED_SLO_MS
    assert ungated.embed_slo_attainment < 0.75
    assert gated.embed_p99_ms <= EMBED_SLO_MS
    assert gated.embed_slo_attainment == 1.0


def test_claim_json_and_lean_hygiene():
    claim = json.loads((LAB_DIR / "claim.json").read_text())
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "multi-tenant-slo-gpu-mig-mps"
    not_promising = [c for c in claim["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3

    lean_raw = (LAB_DIR / "proofs.lean").read_text()
    lean_clean = re.sub(r"/-.*?-/", "", lean_raw, flags=re.S)
    lean_clean = re.sub(r"--.*", "", lean_clean)
    assert "sorry" not in lean_clean
    assert "import Mathlib" not in lean_clean
    assert "axiom " not in lean_clean
    assert len(re.findall(r"\btheorem\s+\w+", lean_clean)) >= 6
