"""Verification entrypoint for gpu-telemetry-anomaly-ebpf-zero."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import run_all


def main() -> int:
    res = run_all()
    oh = res["overhead"]
    loc = res["localization"]

    a1 = oh["algo1_ebpf_sketch"]
    f1 = oh["f1_full_cupti"]
    a2 = loc["algo2_causal_dag"]
    f2 = loc["f2_naive_steptime"]

    # Claim C1: eBPF-RingBuf-CountMin-Sketch achieves < 0.25% step overhead & > 5000x BW reduction
    assert a1.step_overhead_pct < 0.25, f"Algo1 overhead too high: {a1.step_overhead_pct}"
    assert not a1.exceeds_ingest_cap, "Algo1 exceeded control-plane ingest cap"
    assert a1.control_plane_util_pct < 1.0, f"Algo1 CP util too high: {a1.control_plane_util_pct}"
    assert res["bw_reduction_x"] > 5000.0, f"BW reduction too low: {res['bw_reduction_x']}"

    # Dead End F1: Full-CUPTI-Sync-Trace-Ship exceeds 10% overhead and saturates 400 Gbps ingest
    assert f1.step_overhead_pct > 10.0, f"F1 overhead unexpectedly low: {f1.step_overhead_pct}"
    assert f1.exceeds_ingest_cap, "F1 should exceed 400 Gbps ingest capacity"

    # Claim C2: Causal-Collective-DAG-Localizer achieves >= 99% precision/recall and < 1% victim FP
    assert a2.top1_precision_pct >= 99.0, f"Algo2 precision too low: {a2.top1_precision_pct}"
    assert a2.top1_recall_pct >= 99.0, f"Algo2 recall too low: {a2.top1_recall_pct}"
    assert a2.victim_false_positive_rate_pct < 1.0, f"Algo2 victim FP too high: {a2.victim_false_positive_rate_pct}"
    assert a2.rail_fault_accuracy_pct >= 98.0, f"Algo2 rail accuracy too low: {a2.rail_fault_accuracy_pct}"

    # Dead End F2: Naive-StepTime-Outlier-Blame collapses (< 5% precision, > 40% victim FP)
    assert f2.top1_precision_pct < 5.0, f"F2 precision unexpectedly high: {f2.top1_precision_pct}"
    assert f2.victim_false_positive_rate_pct > 40.0, f"F2 victim FP unexpectedly low: {f2.victim_false_positive_rate_pct}"

    # Lean 4 proof check if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proof_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
        proc = subprocess.run([lean_bin, proof_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: gpu-telemetry-anomaly-ebpf-zero")
    print(f"  Algo1 overhead={a1.step_overhead_pct}% cp_bw={a1.control_plane_gbps} Gbps ({res['bw_reduction_x']}x vs F1)")
    print(f"  Algo2 precision={a2.top1_precision_pct}% victim_fp={a2.victim_false_positive_rate_pct}% rail_acc={a2.rail_fault_accuracy_pct}%")
    print(f"  F1 overhead={f1.step_overhead_pct}% cp_bw={f1.control_plane_gbps} Gbps (exceeds_cap={f1.exceeds_ingest_cap})")
    print(f"  F2 precision={f2.top1_precision_pct}% victim_fp={f2.victim_false_positive_rate_pct}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
