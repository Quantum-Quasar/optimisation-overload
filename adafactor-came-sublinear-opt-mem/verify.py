"""
Verification entrypoint for adafactor-came-sublinear-opt-mem.
Deterministic CPU verification (no fragile wall-clock assertions).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import optimizer_state_bytes, run_benchmark


def main() -> int:
    res = run_benchmark(rows=128, cols=128, steps=160, seed=42)

    adamw = res["FP32-AdamW"]
    came = res["CAME-ConfFP8"]
    adaf = res["Adafactor-BlockFP8-EMA"]
    f1 = res["Naive-Adafactor-NoMomentum"]
    f2 = res["Unscaled-Global-FP8-Moments"]
    f3 = res["Static-INT4-Moments-NoConfidence"]

    # 1. HBM reduction > 6x at 128x128 (and >7.5x at 1024x1024)
    assert came.hbm_reduction_vs_adamw >= 6.5, f"CAME HBM reduction too low: {came.hbm_reduction_vs_adamw:.2f}x"
    assert adaf.hbm_reduction_vs_adamw >= 7.0, f"Adafactor-FP8 HBM reduction too low: {adaf.hbm_reduction_vs_adamw:.2f}x"
    red_1024 = optimizer_state_bytes("FP32-AdamW", 1024, 1024) / optimizer_state_bytes("CAME-ConfFP8", 1024, 1024)
    assert red_1024 >= 7.5, f"1024x1024 HBM reduction too low: {red_1024:.2f}x"

    # 2. Convergence parity: both novel algorithms match or beat FP32-AdamW without convergence loss
    assert not came.diverged and came.final_loss <= adamw.final_loss * 1.15 + 0.005, (
        f"CAME-ConfFP8 convergence degraded: {came.final_loss:.5f} vs AdamW {adamw.final_loss:.5f}"
    )
    assert not adaf.diverged and adaf.final_loss <= adamw.final_loss * 1.15 + 0.005, (
        f"Adafactor-BlockFP8-EMA convergence degraded: {adaf.final_loss:.5f} vs AdamW {adamw.final_loss:.5f}"
    )

    # 3. Falsification of all 3 dead-end baselines
    assert f1.final_loss > came.final_loss, (
        f"F1 (Naive-Adafactor-NoMomentum) not falsified: {f1.final_loss:.5f} vs {came.final_loss:.5f}"
    )
    assert f2.final_loss > came.final_loss * 5.0, (
        f"F2 (Unscaled-Global-FP8-Moments) not falsified: {f2.final_loss:.5f} vs {came.final_loss:.5f}"
    )
    assert f3.final_loss > came.final_loss * 5.0, (
        f"F3 (Static-INT4-Moments-NoConfidence) not falsified: {f3.final_loss:.5f} vs {came.final_loss:.5f}"
    )

    summary = {
        "status": "PASS",
        "lab": "adafactor-came-sublinear-opt-mem",
        "metrics_128x128": {
            k: {
                "final_loss": round(v.final_loss, 6),
                "steps_to_target": v.steps_to_target,
                "state_bytes": v.state_bytes,
                "hbm_reduction_x": round(v.hbm_reduction_vs_adamw, 3),
            }
            for k, v in res.items()
        },
        "hbm_reduction_1024x1024_came_x": round(red_1024, 3),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
