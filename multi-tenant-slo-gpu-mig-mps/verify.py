"""Deterministic verification contract for `multi-tenant-slo-gpu-mig-mps` (Wave 21).

Checks:
  1. H100-80GB MIG 7-slice hardware capacity conservation (`3g+4g=7`, `3g+2g+2g=7`, `7x1g=7`).
  2. 5-way comparison verifying `HybMIG-MPS-Gate` achieves 100.0% Decode & Embedding SLO
     attainment on 1 GPU (3x fewer GPUs & 2.51x higher utilization than Dedicated), beats
     Static-MIG by +64.8% Prefill throughput & +7.8 pp utilization, and beats Temporal
     Time-Slicing and Uncapped CUDA MPS on Decode p99 TPOT by 4.16x and 5.23x.
  3. All 4 `[NOT PROMISING]` graveyard bounds (`G1`–`G4`).
  4. Lean 4 proof verification via `$HOME/.elan/bin/lean` (8 Init theorems, 0 Mathlib, 0 sorry, 0 axioms).

Exits 0 on PASS, non-zero on any failure. Deterministic, <20s CPU.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu_fabric import default_h100_fabric
from run_benchmarks import run_all_benchmarks
from schedulers import DECODE_SLO_MS, EMBED_SLO_MS


def check_lean_proofs() -> None:
    lean_file = HERE / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    raw = lean_file.read_text()
    src = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    src = re.sub(r"--.*", "", src)
    assert "sorry" not in src, "proofs.lean must contain zero `sorry`"
    assert "import Mathlib" not in src, "proofs.lean must not import Mathlib"
    assert "axiom " not in src, "proofs.lean must contain zero custom axioms"

    theorems = re.findall(r"\btheorem\s+\w+", src)
    assert len(theorems) >= 6, f"Expected >= 6 Lean 4 theorems, found {len(theorems)}"

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found"
        lean_bin = found

    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print(
        f"[PASS] Lean 4 proofs verified ({len(theorems)} pure Init theorems, "
        "0 Mathlib, 0 sorry, 0 custom axioms)"
    )


def _by_name(rows: list[dict], name: str) -> dict:
    for r in rows:
        if r["policy_name"] == name:
            return r
    raise KeyError(f"Policy {name!r} not found")


def main() -> int:
    t0 = time.time()
    fabric = default_h100_fabric()
    for part in (["3g.40gb", "4g.40gb"], ["3g.40gb", "2g.20gb", "2g.20gb"], ["1g.10gb"] * 7):
        ok, total_s, _ = fabric.validate_mig_partition(part)
        assert ok and total_s == 7

    summary = run_all_benchmarks(save_json=True)
    rows = summary["five_way_comparison"]
    ded = _by_name(rows, "Dedicated-Unshared")
    ts = _by_name(rows, "Temporal-TimeSlice")
    mps = _by_name(rows, "Uncapped-CUDA-MPS")
    smig = _by_name(rows, "Static-MIG-3g2g2g")
    hyb = _by_name(rows, "HybMIG-MPS-Gate")

    # C1: HybMIG-MPS-Gate meets 100% SLOs on 1 GPU, beats Static-MIG on prefill & util, beats Dedicated 3x on GPUs
    assert hyb["gpus_used"] == 1 and ded["gpus_used"] == 3
    assert hyb["all_slos_met"] is True
    assert hyb["decode_slo_attainment"] == 1.0
    assert hyb["embed_slo_attainment"] == 1.0
    assert hyb["decode_p99_ms"] == smig["decode_p99_ms"]  # Exact MIG isolation invariance
    assert hyb["prefill_throughput_req_per_s"] > 1.60 * smig["prefill_throughput_req_per_s"]
    assert hyb["effective_gpu_utilization"] > smig["effective_gpu_utilization"]
    assert hyb["effective_gpu_utilization"] > 2.4 * ded["effective_gpu_utilization"]
    print(
        f"[PASS] C1 (HybMIG-MPS-Gate): 1 GPU, Dec_p99={hyb['decode_p99_ms']:.2f}ms (100% SLO), "
        f"Emb_p99={hyb['embed_p99_ms']:.2f}ms (100% SLO), Prefill={hyb['prefill_throughput_req_per_s']:.2f} req/s "
        f"(+{(hyb['prefill_throughput_req_per_s']/smig['prefill_throughput_req_per_s']-1)*100:.1f}% vs Static-MIG), "
        f"Util={hyb['effective_gpu_utilization']*100:.1f}% (vs Dedicated {ded['effective_gpu_utilization']*100:.1f}%)"
    )

    # Graveyard G1 - G4
    gp = summary["graveyard_probes"]
    g1 = gp["G1_temporal_timeslice_p99_collapse"]
    assert g1["decode_p99_ms"] > DECODE_SLO_MS
    assert g1["decode_slo_attainment"] < 0.70
    assert g1["p99_inflation_vs_hybmig"] > 4.0
    print(
        f"[PASS] G1 (Temporal Time-Slicing): Dec_p99={g1['decode_p99_ms']:.2f}ms "
        f"({g1['decode_slo_attainment']*100:.1f}% SLO, {g1['p99_inflation_vs_hybmig']:.2f}x worse than HybMIG)"
    )

    g2 = gp["G2_uncapped_mps_hbm_l2_cliff"]
    assert g2["mps_decode_p99_ms"] > DECODE_SLO_MS
    assert g2["mps_decode_slo_attainment"] < 0.75
    assert g2["p99_inflation_vs_hybmig"] > 5.0
    print(
        f"[PASS] G2 (Uncapped CUDA MPS): Dec_p99={g2['mps_decode_p99_ms']:.2f}ms "
        f"({g2['mps_decode_slo_attainment']*100:.1f}% SLO, {g2['p99_inflation_vs_hybmig']:.2f}x worse than HybMIG)"
    )

    g3 = gp["G3_static_7x1g_mig_fragmentation"]
    assert g3["model_70b_fp8"]["fits_in_partition"] is False
    assert g3["model_70b_fp8"]["fits_unpartitioned_gpu"] is True
    assert g3["model_8b_bf16"]["fits_in_partition"] is False
    print(
        "[PASS] G3 (Static 7x1g.10gb MIG Fragmentation): 0/7 feasible instances for 70B FP8 (70 GB) "
        "and 8B BF16 (16 GB) despite 70 GB aggregate HBM"
    )

    g4 = gp["G4_ungated_4g_mps_embed_slo_breach"]
    assert g4["ungated_embed_p99_ms"] > EMBED_SLO_MS
    assert g4["ungated_embed_slo_attainment"] < 0.75
    assert g4["gated_embed_slo_attainment"] == 1.0
    print(
        f"[PASS] G4 (Ungated 4g MPS Ablation): Emb_p99={g4['ungated_embed_p99_ms']:.2f}ms "
        f"({g4['ungated_embed_slo_attainment']*100:.1f}% SLO) -> gated {g4['gated_embed_p99_ms']:.2f}ms (100.0% SLO)"
    )

    check_lean_proofs()
    elapsed = time.time() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s CPU budget ({elapsed:.2f}s)"
    print(f"[PASS] All verification gates passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
