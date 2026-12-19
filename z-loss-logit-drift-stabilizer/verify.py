"""
Verification entrypoint for z-loss-logit-drift-stabilizer.
Deterministic CPU verification (no fragile wall-clock assertions).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import FP8_EXP_LIMIT, run_all


def main() -> int:
    res = run_all(seed=42)

    fp32 = res["FP32-Unregularized-Deep128"]
    algo1 = res["Exact-ZLoss-QKNorm-Guard"]
    algo2 = res["SoftCap-ZLoss-Adaptive"]
    f1 = res["Unregularized-FP8-Deep128"]
    f2 = res["Hard-Logit-Clamp-NoGrad"]
    f3 = res["Excessive-ZLoss-OverReg"]

    # 1. Both novel algorithms eliminate FP8 overflow across all 128 layers and bound |log Z|
    assert not algo1.diverged and algo1.fp8_overflow_layers == 0
    assert algo1.max_attn_logit_l128 < FP8_EXP_LIMIT
    assert algo1.max_abs_log_z < fp32.max_abs_log_z * 0.45

    assert not algo2.diverged and algo2.fp8_overflow_layers == 0
    assert algo2.max_attn_logit_l128 < FP8_EXP_LIMIT
    assert algo2.max_abs_log_z < fp32.max_abs_log_z * 0.45

    # 2. Both novel algorithms preserve CE convergence parity with FP32 baseline
    assert algo1.final_ce_loss <= fp32.final_ce_loss * 1.15 + 0.02
    assert algo2.final_ce_loss <= fp32.final_ce_loss * 1.15 + 0.02

    # 3. All 3 dead ends are cleanly falsified
    assert f1.diverged and f1.fp8_overflow_layers >= 50
    assert f2.final_ce_loss > algo1.final_ce_loss * 3.0, f"F2 not falsified: {f2.final_ce_loss}"
    assert f3.final_ce_loss > algo1.final_ce_loss * 3.0, f"F3 not falsified: {f3.final_ce_loss}"

    summary = {
        "status": "PASS",
        "lab": "z-loss-logit-drift-stabilizer",
        "fp8_exp_limit": round(FP8_EXP_LIMIT, 4),
        "methods": {
            m: {
                "final_ce_loss": None if not math.isfinite(r.final_ce_loss) else round(r.final_ce_loss, 6),
                "max_abs_log_z": round(r.max_abs_log_z, 4),
                "max_attn_logit_l128": round(r.max_attn_logit_l128, 4),
                "min_attn_entropy_l128": round(r.min_attn_entropy_l128, 4),
                "fp8_overflow_layers": r.fp8_overflow_layers,
                "diverged": r.diverged,
            }
            for m, r in res.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
