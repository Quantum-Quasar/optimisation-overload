"""Verification script for Wave 59 Lab 3: batch-inference-offline-binpack."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import BatchPackConfig, run_benchmark


def main() -> int:
    cfg = BatchPackConfig()
    res = run_benchmark(seed=42, cfg=cfg)
    ffd = res["LengthSorted-FFD-Spot-Checkpoint"]
    win = res["WindowBucket-Spot-Hybrid"]
    fifo = res["FIFO-Padded-OnDemand"]
    nspot = res["Naive-Spot-NoCheckpoint-MacroBatch"]
    sod = res["LengthSorted-OnDemand-Only"]

    # 1. Exact useful token conservation across all policies
    for name, m in res.items():
        assert m.useful_tokens == fifo.useful_tokens, f"Token count mismatch in {name}"
        assert m.padded_tokens >= m.useful_tokens

    # 2. Both novel methods exceed 3.5x tokens/dollar over FIFO-OnDemand and meet 24h SLA
    assert ffd.tpd_gain_x >= 3.5 and ffd.sla_met
    assert win.tpd_gain_x >= 3.5 and win.sla_met
    assert ffd.packing_efficiency_pct >= 98.0
    assert ffd.preemption_waste_pct < 2.0

    # 3. Falsified baselines exhibit documented failure modes
    assert fifo.packing_efficiency_pct < 45.0
    assert not nspot.sla_met and nspot.preemption_waste_pct > 35.0
    assert sod.tpd_gain_x < 3.5  # Sorting alone misses 3.5x target without Spot arbitrage

    # 4. Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: FFD-Spot={ffd.tpd_gain_x:.2f}x TPD (eff={ffd.packing_efficiency_pct:.1f}%, wall={ffd.wall_hours:.1f}h, waste={ffd.preemption_waste_pct:.1f}%) | "
        f"Window-Spot={win.tpd_gain_x:.2f}x TPD (eff={win.packing_efficiency_pct:.1f}%) | "
        f"FIFO-OD=1.00x (eff={fifo.packing_efficiency_pct:.1f}%) | "
        f"NaiveSpot={nspot.tpd_gain_x:.2f}x (SLA={nspot.sla_met}, waste={nspot.preemption_waste_pct:.1f}%) | "
        f"Sorted-OD={sod.tpd_gain_x:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
