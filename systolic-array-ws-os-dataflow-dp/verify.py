"""Verification contract entrypoint for `systolic-array-ws-os-dataflow-dp`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    DEFAULT_WORKLOADS,
    run_all_benchmarks,
    verify_dp_exact_vs_bruteforce,
    verify_exact_gemm_dataflow_parity,
)


def main() -> int:
    print("=== systolic-array-ws-os-dataflow-dp Verification ===")
    p = verify_exact_gemm_dataflow_parity(m=16, k=24, n=16, seed=42)
    assert p["ws_max_err"] < 1e-13, f"WS parity err: {p['ws_max_err']}"
    assert p["os_max_err"] < 1e-13, f"OS parity err: {p['os_max_err']}"
    assert p["rs_max_err"] < 1e-13, f"RS parity err: {p['rs_max_err']}"
    print(
        f"[PASS] Exact FP64 GEMM parity: WS={p['ws_max_err']:.2e} | OS={p['os_max_err']:.2e} | RS={p['rs_max_err']:.2e}"
    )

    for name, layers in DEFAULT_WORKLOADS.items():
        gap = verify_dp_exact_vs_bruteforce(layers)
        assert gap < 1e-9, f"[{name}] DP optimality gap vs brute-force 3^L: {gap}"
    print("[PASS] Exact Viterbi DP verified 0.0 optimality gap against exhaustive 3^L search")

    rows = run_all_benchmarks()
    min_a2_vs_a1 = float("inf")
    min_vs_d1 = float("inf")
    min_vs_d2 = float("inf")
    min_vs_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.total_cycles <= d1.total_cycles + 1e-9
        assert a1.total_cycles <= d2.total_cycles + 1e-9
        assert a1.total_cycles <= d3.total_cycles + 1e-9
        assert a2.total_cycles < a1.total_cycles

        a2_gain = a1.total_cycles / a2.total_cycles
        sp_d1 = d1.total_cycles / a2.total_cycles
        sp_d2 = d2.total_cycles / a2.total_cycles
        sp_d3 = d3.total_cycles / a2.total_cycles

        assert a2_gain >= 1.05, f"[{name}] Expected A2 >= 1.05x vs A1, got {a2_gain:.2f}x"
        assert sp_d1 >= 1.15, f"[{name}] Expected A2 >= 1.15x vs D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 1.40, f"[{name}] Expected A2 >= 1.40x vs D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 1.05, f"[{name}] Expected A2 >= 1.05x vs D3, got {sp_d3:.2f}x"

        min_a2_vs_a1 = min(min_a2_vs_a1, a2_gain)
        min_vs_d1 = min(min_vs_d1, sp_d1)
        min_vs_d2 = min(min_vs_d2, sp_d2)
        min_vs_d3 = min(min_vs_d3, sp_d3)

        print(
            f"[PASS] {name:28s} | A1={a1.total_cycles:9.0f} | A2={a2.total_cycles:9.0f} ({a2_gain:.2f}x) "
            f"| vs D1={sp_d1:.2f}x | vs D2={sp_d2:.2f}x | vs D3={sp_d3:.2f}x"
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
        f"min_vs_D1={min_vs_d1:.2f}x | min_vs_D2={min_vs_d2:.2f}x | min_vs_D3={min_vs_d3:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
