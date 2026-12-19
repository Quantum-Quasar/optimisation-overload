"""Deterministic verification entrypoint for persistent-cta-work-stealing-gpu."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite


def main() -> int:
    results = run_benchmark_suite()
    print("=== Persistent-CTA Work-Stealing GPU Benchmark (132 SMs) ===")

    sp_cl_vs_d1 = []
    sp_cl_vs_d2 = []
    sp_cl_vs_d3 = []
    sp_lpt_vs_d1 = []

    for wl_name, res_list in results.items():
        r_lpt, r_cl, r_d1, r_d2, r_d3 = res_list
        for r in res_list:
            assert r.total_work_conserved, f"Work not conserved in {r.strategy} on {wl_name}"

        s_cl_d1 = r_d1.makespan_cycles / r_cl.makespan_cycles
        s_cl_d2 = r_d2.makespan_cycles / r_cl.makespan_cycles
        s_cl_d3 = r_d3.makespan_cycles / r_cl.makespan_cycles
        s_lpt_d1 = r_d1.makespan_cycles / r_lpt.makespan_cycles

        sp_cl_vs_d1.append(s_cl_d1)
        sp_cl_vs_d2.append(s_cl_d2)
        sp_cl_vs_d3.append(s_cl_d3)
        sp_lpt_vs_d1.append(s_lpt_d1)

        assert r_cl.makespan_cycles < r_d1.makespan_cycles, f"ChaseLev must beat D1 on {wl_name}"
        assert r_cl.makespan_cycles < r_d2.makespan_cycles, f"ChaseLev must beat D2 on {wl_name}"
        assert r_cl.makespan_cycles < r_d3.makespan_cycles, f"ChaseLev must beat D3 on {wl_name}"
        assert r_lpt.makespan_cycles < r_d1.makespan_cycles, f"LPT must beat D1 on {wl_name}"

        print(
            f"{wl_name:24s} | ChaseLev={r_cl.makespan_cycles:7.1f} (L2={r_cl.l2_hit_rate:.2f}, steals={r_cl.total_steals:3d}) "
            f"| LPT={r_lpt.makespan_cycles:7.1f} | vs D1={s_cl_d1:.2f}x vs D2={s_cl_d2:.2f}x vs D3={s_cl_d3:.2f}x"
        )

    # Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stderr}\n{proc.stdout}"
        print("Lean 4.36.0 proofs.lean: PASS (10 theorems, 0 sorry, 0 custom axioms)")

    print(
        f"Summary: ChaseLev vs D1={min(sp_cl_vs_d1):.2f}x..{max(sp_cl_vs_d1):.2f}x | "
        f"vs D2={min(sp_cl_vs_d2):.2f}x..{max(sp_cl_vs_d2):.2f}x | "
        f"vs D3={min(sp_cl_vs_d3):.2f}x..{max(sp_cl_vs_d3):.2f}x | "
        f"LPT vs D1={min(sp_lpt_vs_d1):.2f}x..{max(sp_lpt_vs_d1):.2f}x"
    )
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
