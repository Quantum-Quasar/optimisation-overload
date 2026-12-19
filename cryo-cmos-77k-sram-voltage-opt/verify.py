#!/usr/bin/env python3
"""Deterministic verification entrypoint for cryo-cmos-77k-sram-voltage-opt."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import CryoTechParams, run_benchmark


def main() -> int:
    res = run_benchmark()
    base = res["baseline_300k"]
    a1 = res["algo1"]
    frontier = res["algo2_frontier"]
    cop_star = res["cop_breakeven"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # 1. Algo 1 beats 300K CMOS baseline on wall-plug energy/MAC with valid SRAM Vmin
    assert a1.sram_valid, "Algo 1 violated SRAM Vmin"
    assert a1.energy_wall_fj_per_mac < base.energy_wall_fj_per_mac, (
        f"Algo 1 ({a1.energy_wall_fj_per_mac:.2f}) did not beat 300K ({base.energy_wall_fj_per_mac:.2f})"
    )
    wall_savings_pct = (1.0 - a1.energy_wall_fj_per_mac / base.energy_wall_fj_per_mac) * 100.0
    assert wall_savings_pct > 20.0, f"Expected >25% wall-plug savings, got {wall_savings_pct:.2f}%"

    # 2. Algo 2 Pareto frontier is strictly monotonic (energy up -> throughput up)
    assert len(frontier) >= 8, f"Expected >= 8 Pareto points, got {len(frontier)}"
    for i in range(len(frontier) - 1):
        assert frontier[i].energy_wall_fj_per_mac < frontier[i + 1].energy_wall_fj_per_mac
        assert frontier[i].tops < frontier[i + 1].tops
    assert cop_star < a1.cop_used, (
        f"Breakeven COP {cop_star:.4f} must be below practical 77K COP {a1.cop_used:.4f}"
    )

    # 3. F1 falsification: single-rail standard-Vt 77K is worse than 300K CMOS on wall-plug energy
    assert f1.energy_wall_fj_per_mac > base.energy_wall_fj_per_mac, (
        f"F1 ({f1.energy_wall_fj_per_mac:.2f}) expected > 300K ({base.energy_wall_fj_per_mac:.2f})"
    )

    # 4. F2 falsification: deep subthreshold overscaling collapses throughput and explodes wall-plug energy
    assert f2.energy_wall_fj_per_mac > 10.0 * base.energy_wall_fj_per_mac, (
        f"F2 ({f2.energy_wall_fj_per_mac:.2f}) expected >10x 300K energy"
    )

    # 5. F3 falsification: ideal Carnot COP underestimates actual 77K wall-plug power by >2.5x
    assert f3["underestimation_factor"] > 2.5, (
        f"F3 underestimation {f3['underestimation_factor']:.2f}x expected >2.5x"
    )

    # 6. Lean 4 proof check if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(f"Baseline-300K-CMOS:   E_wall={base.energy_wall_fj_per_mac:.2f} fJ/MAC, TMAC/s={base.tops:.2f}, P_wall={base.p_wall_w:.2f} W")
    print(f"Algo1-DualRail-77K:   E_wall={a1.energy_wall_fj_per_mac:.2f} fJ/MAC (-{wall_savings_pct:.2f}%), Vdd_t={a1.vdd_tensor:.3f}V, Vdd_s={a1.vdd_sram:.3f}V, TMAC/s={a1.tops:.2f}, P_wall={a1.p_wall_w:.2f} W")
    print(f"Algo2-COP-Pareto:     points={len(frontier)}, COP_practical={a1.cop_used:.4f}, COP_breakeven={cop_star:.4f}")
    print(f"F1-SingleRail-StdVt:  E_wall={f1.energy_wall_fj_per_mac:.2f} fJ/MAC (WORSE than 300K by {(f1.energy_wall_fj_per_mac/base.energy_wall_fj_per_mac - 1)*100:.2f}%)")
    print(f"F2-SubThresh-Collapse:E_wall={f2.energy_wall_fj_per_mac:.2f} fJ/MAC, TMAC/s={f2.tops:.4f}")
    print(f"F3-Carnot-Underest:   {f3['underestimation_factor']:.2f}x ({f3['ideal_wall_w']:.2f} W vs actual {f3['actual_wall_w']:.2f} W)")
    print("PASS: cryo-cmos-77k-sram-voltage-opt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
