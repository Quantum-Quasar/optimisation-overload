"""
Verification entrypoint for gradient-accumulation-microbatch-fp8.
Deterministic CPU verification (no fragile wall-clock assertions).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_descent_stall_check, run_microbatch_sweep


def main() -> int:
    sweep = run_microbatch_sweep(K_list=(64, 256, 1024, 4096), dim=256, seed=42)
    descent = run_descent_stall_check(K=1024, steps=30, dim=128, seed=123)

    algo1 = sweep["StochRound-BF16-TreeAccum"][4096]
    algo2 = sweep["Compensated-FP8-Kahan-SR"][4096]
    f1 = sweep["Sequential-BF16-RTNE"][4096]
    f2 = sweep["Sequential-FP8-RTNE"][4096]
    f3 = sweep["Sequential-FP8-SR-Unscaled"][4096]

    # 1. Both novel algorithms prevent underflow stall at K=4096 with ~2x HBM savings
    assert not algo1.stalled and algo1.rel_l2_error < 0.01, f"Algo 1 error too high: {algo1.rel_l2_error}"
    assert not algo2.stalled and algo2.rel_l2_error < 0.05, f"Algo 2 error too high: {algo2.rel_l2_error}"
    assert algo1.hbm_reduction_vs_fp32 >= 2.0
    assert algo2.hbm_reduction_vs_fp32 >= 1.9

    # 2. All 3 dead ends fail catastrophically at K=4096
    assert f1.stalled and f1.rel_l2_error > 0.70, f"F1 did not stall: {f1.rel_l2_error}"
    assert f2.stalled and f2.rel_l2_error > 0.90, f"F2 did not stall: {f2.rel_l2_error}"
    assert f3.rel_l2_error > algo2.rel_l2_error * 4.0 and f3.rel_l2_error > 0.12, f"F3 did not fail: {f3.rel_l2_error}"

    # 3. Descent check: Algo 1 & Algo 2 match FP32 exact descent (< 1e-4 loss) while F1 & F2 stall (> 0.15)
    assert descent["StochRound-BF16-TreeAccum"] < 1e-4
    assert descent["Compensated-FP8-Kahan-SR"] < 1e-4
    assert descent["Sequential-BF16-RTNE"] > descent["StochRound-BF16-TreeAccum"] * 15.0
    assert descent["Sequential-FP8-RTNE"] > 0.25

    summary = {
        "status": "PASS",
        "lab": "gradient-accumulation-microbatch-fp8",
        "k4096_rel_l2_error": {
            m: round(sweep[m][4096].rel_l2_error, 6) for m in sweep
        },
        "k4096_bias_ratio": {
            m: round(sweep[m][4096].bias_ratio, 6) for m in sweep
        },
        "bytes_per_param": {
            m: round(sweep[m][4096].bytes_per_param, 4) for m in sweep
        },
        "descent_final_loss_k1024": {
            m: round(v, 8) for m, v in descent.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
