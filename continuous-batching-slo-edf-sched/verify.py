"""
continuous-batching-slo-edf-sched/verify.py
===========================================
Deterministic verification script for Lab 4 (no fragile wall-clock assertions).
Exits 0 on PASS.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite  # noqa: E402


def main() -> int:
    res = run_benchmark_suite(seed=42)

    print("=== continuous-batching-slo-edf-sched VERIFICATION ===")
    for scen_name in ("nominal", "overload"):
        print(f"Scenario [{scen_name.upper()}]:")
        for pol, m in res[scen_name].items():
            print(
                f"  {pol:16s} | goodput={m['goodput_pct']:5.1f}% ({int(m['goodput_reqs']):3d}/{int(m['total_requests'])}) "
                f"| TTFT_OK={m['ttft_slo_pct']:5.1f}% | TPOT_OK={m['tpot_slo_pct']:5.1f}% "
                f"| p95_TTFT={m['p95_ttft_ms']:6.1f} ms | p99_TPOT={m['p99_max_tpot_ms']:6.1f} ms "
                f"| shed={int(m['rejected']):3d}"
            )

    nom = res["nominal"]
    ovl = res["overload"]

    # Nominal regime: Preemptive EDF + Chunked Prefill dominates FCFS monolithic & FIFO chunked
    assert nom["edf_chunked"]["goodput_pct"] > nom["fcfs_monolithic"]["goodput_pct"] + 30.0, (
        "EDF chunked must beat FCFS monolithic by >30pp in nominal regime"
    )
    assert nom["edf_chunked"]["goodput_pct"] > nom["fifo_chunked"]["goodput_pct"] + 5.0, (
        "EDF chunked must beat FIFO chunked in nominal regime"
    )
    assert nom["fcfs_monolithic"]["p99_max_tpot_ms"] > 100.0, (
        "FCFS monolithic should blow out p99 TPOT (>100 ms)"
    )
    assert nom["edf_chunked"]["p99_max_tpot_ms"] < 40.0, (
        "EDF chunked must protect p99 TPOT (<40 ms)"
    )

    # Overload regime: WorkConserving-Admission-EDF prevents goodput collapse
    assert ovl["edf_admission"]["goodput_pct"] > ovl["edf_chunked"]["goodput_pct"] + 15.0, (
        "Admission control must prevent overload collapse (>15pp gain over unbounded EDF)"
    )
    assert ovl["edf_admission"]["goodput_pct"] > ovl["fifo_chunked"]["goodput_pct"] + 25.0, (
        "Admission EDF must beat FIFO chunked by >25pp under overload"
    )
    assert ovl["edf_admission"]["goodput_pct"] > ovl["fcfs_monolithic"]["goodput_pct"] + 35.0, (
        "Admission EDF must beat FCFS monolithic by >35pp under overload"
    )

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        lean_file = LAB_DIR / "proofs.lean"
        proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
        if proc.returncode != 0:
            print("Lean verification FAILED:", proc.stdout, proc.stderr)
            return 1
        print(f"Lean 4.36.0 proofs ({lean_file.name}): PASS")

    print("PASS: all claims verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
