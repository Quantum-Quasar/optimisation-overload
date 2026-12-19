"""
Verification entrypoint for batch-size-critical-noise-scale.
Deterministic CPU verification (no fragile wall-clock assertions).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all


def main() -> int:
    res = run_all(seed=42)

    mid = res["Fixed-MidBatch-256"]
    algo1 = res["Online-GNS-CritBatch-Controller"]
    algo2 = res["Pareto-Cost-GNS-Controller"]
    f1 = res["MegaBatch-Past-Cliff"]
    f2 = res["TinyBatch-Starved-Throughput"]
    f3 = res["Unsmoothed-SingleStep-GNS"]

    # 1. Both novel controllers reach target cleanly and beat Fixed-MidBatch-256 on Pareto cost
    assert algo1.reached_target and algo2.reached_target
    assert algo1.pareto_cost < mid.pareto_cost, f"Algo 1 Pareto {algo1.pareto_cost} >= mid {mid.pareto_cost}"
    assert algo2.pareto_cost < mid.pareto_cost, f"Algo 2 Pareto {algo2.pareto_cost} >= mid {mid.pareto_cost}"

    # 2. Falsified Dead End F1: MegaBatch crosses sample-efficiency cliff (>3x total examples vs Algo 1)
    assert f1.total_examples > algo1.total_examples * 3.0, (
        f"F1 did not cross sample cliff: {f1.total_examples} vs {algo1.total_examples}"
    )

    # 3. Falsified Dead End F2: TinyBatch starves throughput (>3x wall-clock time vs Algo 1)
    assert f2.total_wall_time_s > algo1.total_wall_time_s * 3.0, (
        f"F2 did not starve throughput: {f2.total_wall_time_s} vs {algo1.total_wall_time_s}"
    )

    # 4. Falsified Dead End F3: Unsmoothed single-step GNS thrashes batch size and degrades Pareto cost
    assert f3.batch_switches > algo1.batch_switches * 3, (
        f"F3 did not thrash: {f3.batch_switches} vs {algo1.batch_switches}"
    )
    assert f3.pareto_cost > algo1.pareto_cost * 1.15, (
        f"F3 Pareto cost not degraded: {f3.pareto_cost} vs {algo1.pareto_cost}"
    )

    summary = {
        "status": "PASS",
        "lab": "batch-size-critical-noise-scale",
        "methods": {
            m: {
                "reached_target": r.reached_target,
                "steps_to_target": r.steps_to_target,
                "total_examples": r.total_examples,
                "total_wall_time_s": round(r.total_wall_time_s, 4),
                "avg_examples_per_sec": round(r.avg_examples_per_sec, 1),
                "pareto_cost": round(r.pareto_cost, 1),
                "batch_switches": r.batch_switches,
                "mean_batch_size": round(r.mean_batch_size, 1),
            }
            for m, r in res.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
