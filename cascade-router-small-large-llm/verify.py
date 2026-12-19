"""Verification script for Wave 59 Lab 1: cascade-router-small-large-llm."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import CascadeConfig, run_benchmark


def main() -> int:
    cfg = CascadeConfig()
    res = run_benchmark(seed=42, cfg=cfg)
    dp = res["Calibrated-DP-Cascade-Router"]
    cf = res["Risk-Controlled-Conformal-Cascade"]
    f405 = res["Always-405B-Frontier"]
    raw = res["Uncalibrated-Raw-Threshold-Cascade"]
    length = res["Static-2Tier-Length-Heuristic"]
    u70 = res["Always-70B-Uniform"]

    # 1. Exact tier share conservation (100% of queries accounted for)
    for name, m in res.items():
        s = sum(m.tier_shares_pct)
        assert abs(s - 100.0) < 1e-9, f"Tier share conservation violated for {name}: {s}"

    # 2. Novel algorithms cut cost by >= 4.0x vs Always-405B at < 0.5% quality loss
    assert dp.cost_reduction_x >= 4.0 and dp.quality_loss_pct < 0.50
    assert cf.cost_reduction_x >= 4.0 and cf.quality_loss_pct < 0.50
    assert dp.calibration_ece < raw.calibration_ece * 0.25

    # 3. Falsified baselines exhibit documented failure modes (>3% quality loss or <2x savings)
    assert raw.quality_loss_pct > 3.0, f"Expected raw uncalibrated loss >3%, got {raw.quality_loss_pct}"
    assert length.quality_loss_pct > 10.0 and length.cost_reduction_x < 2.0
    assert u70.quality_loss_pct > 4.0

    # 4. Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: DP-Cascade={dp.cost_reduction_x:.2f}x cost cut (loss={dp.quality_loss_pct:.2f}%, ECE={dp.calibration_ece:.4f}) | "
        f"Conformal={cf.cost_reduction_x:.2f}x (loss={cf.quality_loss_pct:.2f}%) | "
        f"405B={f405.accuracy_pct:.2f}% ($5.00/M) | "
        f"RawUncal loss={raw.quality_loss_pct:.2f}% | LengthHeur loss={length.quality_loss_pct:.2f}% | "
        f"Always70B loss={u70.quality_loss_pct:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
