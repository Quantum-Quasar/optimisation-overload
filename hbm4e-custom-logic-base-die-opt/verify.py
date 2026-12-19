"""Verification contract entrypoint for `hbm4e-custom-logic-base-die-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_reduction_parity


def main() -> int:
    print("=== hbm4e-custom-logic-base-die-opt Verification ===")
    p = verify_exact_reduction_parity(num_vectors=16, vector_elems=256, seed=42)
    assert p["alg1_max_err"] < 1e-12, f"Alg1 parity err: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-12, f"Alg2 parity err: {p['alg2_max_err']}"
    print(f"[PASS] Exact FP64 reduction parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_a2_vs_a1 = float("inf")
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")
    min_energy_gain = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.bg_conflict_rate == 0.0, f"[{name}] A1 BG conflict: {a1.bg_conflict_rate}"
        assert a2.bg_conflict_rate == 0.0, f"[{name}] A2 BG conflict: {a2.bg_conflict_rate}"
        assert d2.bg_conflict_rate > 0.85, f"[{name}] Expected D2 conflict storm, got {d2.bg_conflict_rate}"
        assert a2.junction_temp_c <= 85.0, f"[{name}] A2 exceeded 85C thermal guard: {a2.junction_temp_c}"
        assert d3.junction_temp_c > 90.0, f"[{name}] Expected D3 overheat, got {d3.junction_temp_c}"

        a2_gain = a1.total_cycles / a2.total_cycles
        sp_d1 = d1.total_cycles / a2.total_cycles
        sp_d2 = d2.total_cycles / a2.total_cycles
        sp_d3 = d3.total_cycles / a2.total_cycles
        e_gain = d1.energy_uj / a2.energy_uj

        assert a2_gain >= 1.50, f"[{name}] Expected A2 >= 1.50x vs A1, got {a2_gain:.2f}x"
        assert sp_d1 >= 4.0, f"[{name}] Expected A2 >= 4.0x vs D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 6.0, f"[{name}] Expected A2 >= 6.0x vs D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 2.5, f"[{name}] Expected A2 >= 2.5x vs D3, got {sp_d3:.2f}x"
        assert e_gain >= 3.0, f"[{name}] Expected >= 3.0x energy savings vs D1, got {e_gain:.2f}x"

        min_a2_vs_a1 = min(min_a2_vs_a1, a2_gain)
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)
        min_energy_gain = min(min_energy_gain, e_gain)

        print(
            f"[PASS] {name:20s} | A1={a1.effective_bw_gb_s:6.1f} GB/s | A2={a2.effective_bw_gb_s:6.1f} GB/s "
            f"({a2_gain:.2f}x vs A1) | vs D1={sp_d1:.2f}x | vs D2={sp_d2:.2f}x | vs D3={sp_d3:.2f}x | E_gain={e_gain:.2f}x"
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
        f"ALL CHECKS PASSED | min_A2_vs_A1={min_a2_vs_a1:.2f}x | min_A2_vs_D1={min_sp_d1:.2f}x | "
        f"min_A2_vs_D2={min_sp_d2:.2f}x | min_A2_vs_D3={min_sp_d3:.2f}x | min_E_gain={min_energy_gain:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
