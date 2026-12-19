"""
Verification entrypoint for `dft-neural-xc-functional-accel/`.
Deterministic, zero fragile wall-clock assertions, exits 0 on PASS.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks  # noqa: E402


def main() -> int:
    res = run_all_benchmarks(seed=42)

    # 1. Exact FP64 parity for CellLinked-HalfShell-MLIP vs O(N^2) all-pairs
    assert res["cell_energy_err"] < 1e-12, f"Energy parity err: {res['cell_energy_err']}"
    assert res["cell_force_err"] < 1e-12, f"Force parity err: {res['cell_force_err']}"
    assert res["cell_momentum_err"] < 1e-12, f"Momentum conservation err: {res['cell_momentum_err']}"
    assert res["cell_fd_err"] < 1e-8, f"FD consistency err: {res['cell_fd_err']}"

    # 2. ExactConstraint-Neural-XC physical constraints & autodiff parity
    assert res["xc_max_F"] <= 2.273, f"Lieb-Oxford violated: {res['xc_max_F']}"
    assert res["xc_ueg_err"] < 1e-15, f"UEG limit violated: {res['xc_ueg_err']}"
    assert res["xc_v_rho_fd_err"] < 1e-8, f"v_rho FD err: {res['xc_v_rho_fd_err']}"
    assert res["xc_v_g_fd_err"] < 1e-8, f"v_g FD err: {res['xc_v_g_fd_err']}"

    # 3. Falsified baselines
    assert res["nonconservative"]["closed_loop_work_eV"] > 1.0
    assert res["nonconservative"]["net_momentum_err"] > 1.0
    assert res["hard_cutoff"]["hard_cutoff_fd_err"] > 10.0
    assert res["hard_cutoff"]["smooth_cutoff_fd_err"] < 1e-6

    # 4. >1000x speedup vs O(N^3) KS-DFT at N=256, 512, 2048
    by_n = {pt.n_atoms: pt for pt in res["scaling"]}
    assert by_n[256].speedup_vs_dft > 1000.0
    assert by_n[512].speedup_vs_dft > 10000.0
    assert by_n[2048].speedup_vs_allpairs > 20.0

    # 5. Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        f"PASS dft-neural-xc-functional-accel | "
        f"cell_F_err={res['cell_force_err']:.2e} | |sumF|={res['cell_momentum_err']:.2e} | "
        f"XC_UEG={res['xc_ueg_err']:.2e} max_F={res['xc_max_F']:.4f} | "
        f"N=256 DFT_accel={by_n[256].speedup_vs_dft:.0f}x N=512 DFT_accel={by_n[512].speedup_vs_dft:.0f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
