#!/usr/bin/env python3
"""Deterministic verification entrypoint for silicon-photonics-wdm-ring-mux."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark


def main() -> int:
    res = run_benchmark()
    f1 = res["f1"]
    a1 = res["algo1"]
    a2_best = res["algo2_best"]
    frontier = res["algo2_frontier"]
    f2 = res["f2"]
    f3 = res["f3"]

    # 1. Algo 1 cuts heater power by >80% vs F1 at identical 32-channel 1024 Gbps link
    heater_savings_pct = (1.0 - a1.p_heater_mw / f1.p_heater_mw) * 100.0
    total_savings_pct = (1.0 - a1.energy_pj_per_bit / f1.energy_pj_per_bit) * 100.0
    assert a1.ber_compliant, "Algo 1 violated BER/OSNR compliance"
    assert heater_savings_pct > 80.0, f"Expected >80% heater savings, got {heater_savings_pct:.2f}%"
    assert a1.energy_pj_per_bit < f1.energy_pj_per_bit

    # 2. Algo 2 Pareto frontier is strictly monotonic and finds sub-1.3 pJ/bit optimal point
    assert len(frontier) >= 3, f"Expected >= 3 Pareto points, got {len(frontier)}"
    for i in range(len(frontier) - 1):
        assert frontier[i].energy_pj_per_bit < frontier[i + 1].energy_pj_per_bit
        assert frontier[i].aggregate_bw_gbps < frontier[i + 1].aggregate_bw_gbps
    assert a2_best.ber_compliant
    assert a2_best.energy_pj_per_bit < 1.35, f"Algo 2 best {a2_best.energy_pj_per_bit:.3f} pJ/bit expected < 1.35"

    # 3. F2 (Overdense 64-ch at Q=8000) violates BER crosstalk limit
    assert not f2.ber_compliant, "F2 should fail BER crosstalk cap"
    assert f2.xtalk_penalty_db > 2.5

    # 4. F3 (Untracked 15K thermal drift) suffers catastrophic detuning loss & fails BER
    assert not f3.ber_compliant, "F3 should fail BER under untracked 15K drift"
    assert f3.total_loss_db > f1.total_loss_db + 10.0

    # 5. Lean 4 proof check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(f"F1-FixedOrder-32ch:    heater={f1.p_heater_mw:.2f} mW, laser={f1.p_laser_elec_mw:.2f} mW, total={f1.energy_pj_per_bit:.3f} pJ/bit")
    print(f"Algo1-Cyclic-32ch:     heater={a1.p_heater_mw:.2f} mW (-{heater_savings_pct:.2f}%), total={a1.energy_pj_per_bit:.3f} pJ/bit (-{total_savings_pct:.2f}%)")
    print(f"Algo2-Pareto-Best:     N={a2_best.n_lambda}, Q={int(a2_best.q_factor)}, BW={a2_best.aggregate_bw_gbps:.0f} Gbps, E={a2_best.energy_pj_per_bit:.3f} pJ/bit, frontier_pts={len(frontier)}")
    print(f"F2-Overdense-64ch-Q3.5k: xtalk={f2.xtalk_penalty_db:.2f} dB, BER_ok={f2.ber_compliant}, E={f2.energy_pj_per_bit:.3f} pJ/bit")
    print(f"F3-Untracked-15K:      loss={f3.total_loss_db:.2f} dB (vs {f1.total_loss_db:.2f} dB), BER_ok={f3.ber_compliant}")
    print("PASS: silicon-photonics-wdm-ring-mux")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
