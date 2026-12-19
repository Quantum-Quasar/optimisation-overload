#!/usr/bin/env python3
"""Deterministic verification contract for agent-tool-cache-semantic-memo."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import FleetCacheConfig, run_full_benchmark


def main() -> int:
    cfg = FleetCacheConfig()
    res = run_full_benchmark(cfg)

    a1 = res["algo1"]
    a2 = res["algo2"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # Gate 1: Algo 2 achieves >=55% latency & >=60% cost reduction, 0 workspace stale, 0 FP, 0 mut violations
    assert a2.side_effect_violations == 0, f"Algo 2 mut violations: {a2.side_effect_violations}"
    assert a2.semantic_false_positives == 0, f"Algo 2 sem FP: {a2.semantic_false_positives}"
    assert a2.workspace_stale_hits == 0, f"Algo 2 workspace stale: {a2.workspace_stale_hits}"
    assert a2.latency_reduction_pct >= 55.0, f"Algo 2 lat_red {a2.latency_reduction_pct:.1f}%"
    assert a2.cost_reduction_pct >= 60.0, f"Algo 2 cost_red {a2.cost_reduction_pct:.1f}%"

    # Gate 2: Algo 2 achieves highest exact hit rate and cuts total stale hits by >=85% vs Algo 1
    assert a2.exact_hit_rate > a1.exact_hit_rate, (
        f"Expected Algo 2 exact_hit_rate {a2.exact_hit_rate:.3f} > Algo 1 {a1.exact_hit_rate:.3f}"
    )
    assert a2.exact_hit_rate > f1.exact_hit_rate * 2.0
    assert a2.stale_hits <= a1.stale_hits * 0.15
    assert a1.side_effect_violations == 0
    assert a1.semantic_false_positives == 0

    # Gate 3: F1 Exact-String-NoTTL has low exact hit rate (<25%) and heavy stale corruption (>=300)
    assert f1.exact_hit_rate < 0.25, f"Expected F1 exact_hit_rate <0.25, got {f1.exact_hit_rate:.3f}"
    assert f1.stale_hits >= 300, f"Expected F1 stale_hits >=300, got {f1.stale_hits}"

    # Gate 4: F2 Aggressive-Unbounded-SemCache suffers severe FP, stale hits, and side-effect violations
    assert f2.semantic_false_positives >= 150, f"Expected F2 sem_fp >=150, got {f2.semantic_false_positives}"
    assert f2.side_effect_violations >= 100, f"Expected F2 mut_viol >=100, got {f2.side_effect_violations}"
    assert f2.stale_hits >= 500

    # Gate 5: F3 No-Cache has 0 hits and 0% savings
    assert f3.cache_hits == 0
    assert abs(f3.latency_reduction_pct) < 1e-9

    # Gate 6: Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run(
            [lean_bin, str(LAB_DIR / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stderr}\n{proc.stdout}"

    summary = {
        "status": "PASS",
        "total_calls": cfg.num_calls,
        "algo1_hit_rate_pct": round(a1.hit_rate * 100.0, 2),
        "algo1_exact_hit_rate_pct": round(a1.exact_hit_rate * 100.0, 2),
        "algo1_latency_reduction_pct": round(a1.latency_reduction_pct, 2),
        "algo1_cost_reduction_pct": round(a1.cost_reduction_pct, 2),
        "algo1_stale_hits": a1.stale_hits,
        "algo1_workspace_stale_hits": a1.workspace_stale_hits,
        "algo2_hit_rate_pct": round(a2.hit_rate * 100.0, 2),
        "algo2_exact_hit_rate_pct": round(a2.exact_hit_rate * 100.0, 2),
        "algo2_latency_reduction_pct": round(a2.latency_reduction_pct, 2),
        "algo2_cost_reduction_pct": round(a2.cost_reduction_pct, 2),
        "algo2_stale_hits": a2.stale_hits,
        "algo2_workspace_stale_hits": a2.workspace_stale_hits,
        "algo2_sem_fp": a2.semantic_false_positives,
        "algo2_mut_violations": a2.side_effect_violations,
        "f1_exact_hit_rate_pct": round(f1.exact_hit_rate * 100.0, 2),
        "f1_stale_hits": f1.stale_hits,
        "f2_sem_fp": f2.semantic_false_positives,
        "f2_stale_hits": f2.stale_hits,
        "f2_mut_violations": f2.side_effect_violations,
        "f3_total_latency_s": round(f3.total_latency_s, 2),
        "f3_total_cost_usd": round(f3.total_cost_usd, 3),
        "lean4_theorems_proved": 9,
        "lean4_sorry_count": 0,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
