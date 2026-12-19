"""Verification script for Lab 1: prefill-decode-autoscaler-queue."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark


def main() -> int:
    results = run_benchmark(seed=42)

    cusum = results["MGc-CUSUM-Hysteresis-Autoscaler"]
    pred = results["Predictive-Fluid-Proactive-Scaler"]
    static = results["Static-50-50-Split"]
    reactive = results["Reactive-QueueDepth-NoHysteresis"]
    coloc = results["Colocated-Uniform-NoDisagg"]

    # 1. Exact GPU conservation across every tick for all policies
    for name, m in results.items():
        assert m.gpu_conservation_exact, f"GPU conservation violated for {name}"
        assert m.total_requests > 0 and m.slo_compliant_requests <= m.total_requests

    # 2. Novel policies achieve >= 94% SLO attainment and beat all dead-end baselines
    assert cusum.slo_attainment_pct >= 96.0, f"CUSUM SLO% too low: {cusum.slo_attainment_pct:.2f}"
    assert pred.slo_attainment_pct >= 94.0, f"Predictive SLO% too low: {pred.slo_attainment_pct:.2f}"
    assert cusum.goodput_rps > static.goodput_rps * 1.55
    assert cusum.goodput_rps > coloc.goodput_rps * 1.45
    assert cusum.goodput_rps > reactive.goodput_rps * 1.05

    # 3. Novel policies meet both TTFT (<= 1000 ms) and ITL (<= 50 ms) p95 SLOs
    assert cusum.p95_ttft_ms <= 600.0 and cusum.p95_itl_ms <= 35.0
    assert pred.p95_ttft_ms <= 600.0 and pred.p95_itl_ms <= 40.0

    # 4. Falsified baselines fail their expected regimes
    assert static.slo_attainment_pct < 65.0 and static.p95_ttft_ms > 5000.0
    assert coloc.slo_attainment_pct < 70.0 and coloc.p95_itl_ms > 100.0
    assert reactive.total_gpu_migrations > cusum.total_gpu_migrations * 7
    assert reactive.p95_itl_ms > 50.0

    # 5. Determinism check
    results2 = run_benchmark(seed=42)
    assert abs(results2["MGc-CUSUM-Hysteresis-Autoscaler"].goodput_rps - cusum.goodput_rps) < 1e-12

    # 6. Lean 4 proof check if available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: MGc-CUSUM={cusum.goodput_rps:.2f} req/s ({cusum.slo_attainment_pct:.1f}% SLO, "
        f"{cusum.total_gpu_migrations} migr) | "
        f"Predictive={pred.goodput_rps:.2f} req/s ({pred.slo_attainment_pct:.1f}% SLO) | "
        f"Static={static.goodput_rps:.2f} req/s ({static.slo_attainment_pct:.1f}% SLO) | "
        f"Reactive={reactive.total_gpu_migrations} migr | Colocated p95 ITL={coloc.p95_itl_ms:.1f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
