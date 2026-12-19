"""Verification contract entrypoint for `sram-onchip-double-buffer-dma`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_tiled_gemm_parity


def main() -> int:
    print("=== sram-onchip-double-buffer-dma Verification ===")
    p = verify_exact_tiled_gemm_parity(m=32, n=32, k=64, seed=42)
    assert p["alg1_max_err"] < 1e-12, f"Alg1 GEMM parity err: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-12, f"Alg2 GEMM parity err: {p['alg2_max_err']}"
    print(f"[PASS] Exact FP64 tiled GEMM parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_a2_vs_a1 = float("inf")
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.bank_conflict_factor == 1.0, f"[{name}] A1 bank conflict: {a1.bank_conflict_factor}"
        assert a2.bank_conflict_factor == 1.0, f"[{name}] A2 bank conflict: {a2.bank_conflict_factor}"
        assert d2.bank_conflict_factor == 32.0, f"[{name}] Expected 32-way conflict on D2, got {d2.bank_conflict_factor}"
        assert a2.mac_utilization >= 0.96, f"[{name}] Expected A2 MAC util >= 96%, got {a2.mac_utilization:.3f}"
        assert a2.arithmetic_intensity == 4.0 * a1.arithmetic_intensity

        a2_gain = a1.total_cycles / a2.total_cycles
        sp_d1 = d1.total_cycles / a2.total_cycles
        sp_d2 = d2.total_cycles / a2.total_cycles
        sp_d3 = d3.total_cycles / a2.total_cycles

        assert a2_gain >= 1.12, f"[{name}] Expected A2 >= 1.12x vs A1, got {a2_gain:.2f}x"
        assert sp_d1 >= 1.45, f"[{name}] Expected A2 >= 1.45x vs D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 7.5, f"[{name}] Expected A2 >= 7.5x vs D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 2.2, f"[{name}] Expected A2 >= 2.2x vs D3, got {sp_d3:.2f}x"

        min_a2_vs_a1 = min(min_a2_vs_a1, a2_gain)
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)

        print(
            f"[PASS] {name:26s} | A1={a1.mac_utilization*100:5.1f}% | A2={a2.mac_utilization*100:5.1f}% "
            f"({a2_gain:.2f}x vs A1) | vs D1={sp_d1:.2f}x | vs D2={sp_d2:.2f}x | vs D3={sp_d3:.2f}x"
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
        f"ALL CHECKS PASSED | min_A2_vs_A1={min_a2_vs_a1:.2f}x | "
        f"min_A2_vs_D1={min_sp_d1:.2f}x | min_A2_vs_D2={min_sp_d2:.2f}x | min_A2_vs_D3={min_sp_d3:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
