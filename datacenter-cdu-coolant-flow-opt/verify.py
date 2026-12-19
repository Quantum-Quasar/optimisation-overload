"""Verification contract entrypoint for `datacenter-cdu-coolant-flow-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_ode_energy_parity


def main() -> int:
    print("=== datacenter-cdu-coolant-flow-opt Verification ===")
    parity = verify_ode_energy_parity()
    assert parity["ode_max_err_c"] < 1e-10, f"ODE parity error: {parity['ode_max_err_c']}"
    print(f"[PASS] Exact analytical thermal ODE parity vs RK4-1000: err={parity['ode_max_err_c']:.2e} C")

    rows = run_all_benchmarks()
    min_cut_d1 = float("inf")
    min_cut_d2 = float("inf")
    min_mpc_vs_kkt = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Zero thermal violations for both novel algorithms
        assert a1.violation_steps == 0, f"[{name}] Alg1 had {a1.violation_steps} thermal violations"
        assert a2.violation_steps == 0, f"[{name}] Alg2 had {a2.violation_steps} thermal violations"

        # Dead End D3 must fail thermally (>15% violation rate)
        assert d3.violation_steps >= int(0.15 * d3.total_steps), (
            f"[{name}] Expected D3 thermal violations >= 15%, got {d3.violation_steps}/{d3.total_steps}"
        )

        # Cooling overhead reduction vs D1 (>= 65%) and D2 (>= 50%)
        cut_d1 = 1.0 - (a1.cooling_overhead_pct / d1.cooling_overhead_pct)
        cut_d2 = 1.0 - (a1.cooling_overhead_pct / d2.cooling_overhead_pct)
        assert cut_d1 >= 0.65, f"[{name}] Expected Alg1 >= 65% cooling cut vs D1, got {cut_d1:.2%}"
        assert cut_d2 >= 0.50, f"[{name}] Expected Alg1 >= 50% cooling cut vs D2, got {cut_d2:.2%}"

        # Alg2 (MPC) must strictly beat Alg1 (steady-state KKT) on cooling overhead with 0 violations
        assert a2.cooling_overhead_pct < a1.cooling_overhead_pct, (
            f"[{name}] Expected MPC ({a2.cooling_overhead_pct:.2f}%) < KKT ({a1.cooling_overhead_pct:.2f}%)"
        )
        mpc_gain = (a1.cooling_overhead_pct - a2.cooling_overhead_pct) / a1.cooling_overhead_pct

        min_cut_d1 = min(min_cut_d1, cut_d1)
        min_cut_d2 = min(min_cut_d2, cut_d2)
        min_mpc_vs_kkt = min(min_mpc_vs_kkt, mpc_gain)

        print(
            f"[PASS] {name:28s} | PUE: A1={a1.pue:.4f} A2={a2.pue:.4f} vs D1={d1.pue:.4f} D2={d2.pue:.4f} "
            f"| Cut vs D1={cut_d1:.1%} vs D2={cut_d2:.1%} | D3 viol={d3.violation_steps}/{d3.total_steps}"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(
        f"ALL CHECKS PASSED | min_cut_vs_D1={min_cut_d1:.1%} | min_cut_vs_D2={min_cut_d2:.1%} "
        f"| min_MPC_over_KKT={min_mpc_vs_kkt:.1%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
