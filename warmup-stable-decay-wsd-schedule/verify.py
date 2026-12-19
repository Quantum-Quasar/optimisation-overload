"""
Verification entrypoint for warmup-stable-decay-wsd-schedule.
Deterministic CPU verification (no fragile wall-clock assertions).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_multi_horizon_benchmark


def main() -> int:
    res = run_multi_horizon_benchmark(horizons=(200, 400, 800, 1600), dim=256, seed=42)

    cos = res["Independent-Cosine-Per-Horizon"]
    algo1 = res["WSD-SqrtDecay-Branch"]
    algo2 = res["WSD-EMA-Hybrid-Cooldown"]
    f1 = res["Constant-LR-NoDecay"]
    f2 = res["Cosine-Rewarm-Continuation"]
    f3 = res["UltraShort-Decay-Cliff"]

    # 1. Both WSD algorithms save >= 37% total compute across 4 geometric horizons
    assert algo1.total_compute_steps == 1880 and algo1.compute_savings_pct >= 37.0
    assert algo2.total_compute_steps == 1810 and algo2.compute_savings_pct >= 39.5
    assert algo2.total_compute_steps < algo1.total_compute_steps < cos.total_compute_steps

    # 2. Both WSD algorithms strictly BEAT Independent Cosine in mean loss ratio (< 0.95)
    assert algo1.mean_loss_ratio_vs_cosine <= 0.95, f"Algo 1 ratio too high: {algo1.mean_loss_ratio_vs_cosine:.3f}"
    assert algo2.mean_loss_ratio_vs_cosine <= 0.92, f"Algo 2 ratio too high: {algo2.mean_loss_ratio_vs_cosine:.3f}"

    # 3. Falsified dead ends suffer substantial loss degradation vs WSD & Cosine
    assert f1.mean_loss_ratio_vs_cosine >= 1.75, f"F1 not falsified: {f1.mean_loss_ratio_vs_cosine:.3f}"
    assert f3.mean_loss_ratio_vs_cosine >= 1.35, f"F3 not falsified: {f3.mean_loss_ratio_vs_cosine:.3f}"
    assert f2.mean_loss_ratio_vs_cosine > algo1.mean_loss_ratio_vs_cosine * 1.10

    summary = {
        "status": "PASS",
        "lab": "warmup-stable-decay-wsd-schedule",
        "methods": {
            m: {
                "total_compute_steps": r.total_compute_steps,
                "compute_savings_pct": round(r.compute_savings_pct, 2),
                "mean_loss_ratio_vs_cosine": round(r.mean_loss_ratio_vs_cosine, 4),
                "horizon_losses": {str(h): round(v, 6) for h, v in r.horizon_losses.items()},
            }
            for m, r in res.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
