"""Verification script for Lab 5: long-prefill-chunk-size-tuner."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import ChunkHWConfig, closed_form_quad_chunk, run_benchmark, step_latency_ms


def main() -> int:
    res = run_benchmark(seed=42)
    quad = res["ClosedForm-PrefixAware-QuadTuner"]
    ridge = res["RidgePinned-SlackAware-Tuner"]
    large = res["Fixed-Large-Chunk-2048"]
    tiny = res["Fixed-Tiny-Chunk-128"]
    atomic = res["NonChunked-Atomic-Prefill"]

    # 1. Exact prefill token conservation for all tuners
    for name, m in res.items():
        assert m.token_conservation_exact, f"Token conservation violated for {name}"

    # 2. Novel tuners achieve 0.0% ITL SLO violations, >=97% TC util, and tight jitter
    assert quad.itl_slo_violation_pct == 0.0 and quad.p99_itl_ms <= 45.0
    assert ridge.itl_slo_violation_pct == 0.0 and ridge.p99_itl_ms <= 45.0
    assert quad.mean_tc_utilization_pct >= 97.0
    assert ridge.mean_tc_utilization_pct >= 97.0
    assert quad.itl_jitter_std_ms < 5.0 and ridge.itl_jitter_std_ms < 4.0

    # 3. Novel tuners beat Fixed-Tiny-128 by >=3.5x on TTFT and TC utilization
    assert tiny.mean_prefill_ttft_ms > quad.mean_prefill_ttft_ms * 3.5
    assert quad.mean_tc_utilization_pct > tiny.mean_tc_utilization_pct * 3.5

    # 4. Falsified baselines fail their documented regimes
    assert large.itl_slo_violation_pct > 90.0 and large.p99_itl_ms > 100.0
    assert tiny.mean_tc_utilization_pct < 30.0
    assert atomic.itl_slo_violation_pct == 100.0 and atomic.p99_itl_ms > 900.0

    # 5. Monotonicity check: closed-form chunk size tapers monotonically as prefix P grows
    cfg = ChunkHWConfig()
    c0 = closed_form_quad_chunk(0, cfg.decode_batch, cfg)
    c12k = closed_form_quad_chunk(12000, cfg.decode_batch, cfg)
    c24k = closed_form_quad_chunk(24000, cfg.decode_batch, cfg)
    assert c0 > c12k > c24k
    for p, c in ((0, c0), (12000, c12k), (24000, c24k)):
        assert step_latency_ms(c, p, cfg.decode_batch, cfg) <= cfg.itl_slo_ms

    # 6. Lean 4 proof check if available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: QuadTuner TTFT={quad.mean_prefill_ttft_ms:.1f}ms (0.0% viol, p99={quad.p99_itl_ms:.1f}ms, TC={quad.mean_tc_utilization_pct:.1f}%) | "
        f"RidgePinned TTFT={ridge.mean_prefill_ttft_ms:.1f}ms (jitter={ridge.itl_jitter_std_ms:.2f}ms, TC={ridge.mean_tc_utilization_pct:.1f}%) | "
        f"Large2048 viol={large.itl_slo_violation_pct:.1f}% | Tiny128 TTFT={tiny.mean_prefill_ttft_ms:.1f}ms | Atomic p99={atomic.p99_itl_ms:.1f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
