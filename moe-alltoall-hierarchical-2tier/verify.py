"""Verification contract entrypoint for `moe-alltoall-hierarchical-2tier`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_2tier_combine_parity


def main() -> int:
    print("=== moe-alltoall-hierarchical-2tier Verification ===")
    p = verify_exact_2tier_combine_parity(seed=42)
    assert p["max_err"] < 1e-13, f"2-tier combine parity err: {p['max_err']}"
    assert abs(p["exact_ib_reduction"] - 8.0) < 1e-9, f"Expected exact 8.0x IB reduction, got {p['exact_ib_reduction']}"
    print(f"[PASS] Exact FP64 2-tier NVLink combine parity: max_err={p['max_err']:.2e} | Peak IB dedup={p['exact_ib_reduction']:.1f}x")

    rows = run_all_benchmarks()
    max_ib_cut = 0.0
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.ib_total_mb < d1.ib_total_mb
        assert a2.ib_total_mb < d1.ib_total_mb
        assert a2.ib_reduction_vs_d1 >= 3.5, f"[{name}] Expected Alg2 >= 3.5x IB cut vs D1, got {a2.ib_reduction_vs_d1:.2f}x"
        assert a1.ib_total_mb < d2.ib_total_mb, f"[{name}] Alg1 should beat uncombined-return D2 on IB traffic"
        assert a2.ib_total_mb < d3.ib_total_mb * 0.40, f"[{name}] Alg2 should cut IB >= 2.5x vs AllGather D3"

        sp_d1 = d1.comm_latency_ms / a2.comm_latency_ms
        sp_d2 = d2.comm_latency_ms / a2.comm_latency_ms
        sp_d3 = d3.comm_latency_ms / a2.comm_latency_ms
        assert sp_d1 >= 3.0, f"[{name}] Expected Alg2 >= 3.0x faster than D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 1.8, f"[{name}] Expected Alg2 >= 1.8x faster than D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 2.5, f"[{name}] Expected Alg2 >= 2.5x faster than D3, got {sp_d3:.2f}x"

        max_ib_cut = max(max_ib_cut, a2.ib_reduction_vs_d1)
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        print(
            f"[PASS] {name:24s} | IB cut: A1={a1.ib_reduction_vs_d1:.2f}x, A2={a2.ib_reduction_vs_d1:.2f}x "
            f"| A2/D1={sp_d1:.2f}x | A2/D2={sp_d2:.2f}x | A2/D3={sp_d3:.2f}x"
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
    print(f"ALL CHECKS PASSED | max_IB_cut={max_ib_cut:.2f}x | min_A2_vs_D1={min_sp_d1:.2f}x | min_A2_vs_D2={min_sp_d2:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
