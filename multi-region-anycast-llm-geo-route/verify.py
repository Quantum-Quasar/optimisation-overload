"""Verification script for Wave 59 Lab 2: multi-region-anycast-llm-geo-route."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import GeoConfig, run_benchmark


def main() -> int:
    cfg = GeoConfig()
    res = run_benchmark(seed=42, cfg=cfg)
    joint = res["Joint-RTT-Queue-Prefix-Router"]
    po2 = res["Power-of-Two-CacheAware-Anycast"]
    geo = res["Geo-Nearest-BGP-Anycast"]
    lq = res["Global-Least-Queue-NoRTT"]
    sticky = res["Hash-Sticky-Prefix-Only"]

    # 1. Novel algorithms achieve >= 99% SLO attainment and lowest P99 TTFT
    assert joint.slo_attainment_pct >= 99.5
    assert po2.slo_attainment_pct >= 99.5
    assert joint.p99_ttft_ms < 260.0 and po2.p99_ttft_ms < 260.0
    assert joint.prefix_hit_rate_pct > 88.0 and po2.prefix_hit_rate_pct > 88.0

    # 2. Novel algorithms strictly beat all falsified baselines on mean & P99 TTFT
    assert joint.mean_ttft_ms < sticky.mean_ttft_ms * 0.70
    assert joint.mean_ttft_ms < lq.mean_ttft_ms * 0.60
    assert joint.p99_ttft_ms < lq.p99_ttft_ms * 0.65
    assert joint.p99_ttft_ms < sticky.p99_ttft_ms * 0.75

    # 3. Falsified baselines exhibit documented failure modes
    assert geo.slo_attainment_pct < 55.0 and geo.max_region_util_pct > 100.0
    assert lq.mean_wan_rtt_ms > joint.mean_wan_rtt_ms * 2.2
    assert lq.prefix_hit_rate_pct < joint.prefix_hit_rate_pct - 20.0
    assert sticky.mean_wan_rtt_ms > joint.mean_wan_rtt_ms * 2.0

    # 4. Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: Joint={joint.mean_ttft_ms:.1f}ms (p99={joint.p99_ttft_ms:.1f}ms, SLO={joint.slo_attainment_pct:.1f}%, hit={joint.prefix_hit_rate_pct:.1f}%) | "
        f"Po2={po2.mean_ttft_ms:.1f}ms (p99={po2.p99_ttft_ms:.1f}ms) | "
        f"GeoNearest p99={geo.p99_ttft_ms:.1f}ms (SLO={geo.slo_attainment_pct:.1f}%) | "
        f"LeastQ mean={lq.mean_ttft_ms:.1f}ms (hit={lq.prefix_hit_rate_pct:.1f}%) | "
        f"Sticky mean={sticky.mean_ttft_ms:.1f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
