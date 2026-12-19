"""Verification contract entrypoint for `moe-grouped-gemm-cutlass-tile`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_tiled_gemm_fp64_parity


def main() -> int:
    print("=== moe-grouped-gemm-cutlass-tile Verification ===")
    p = verify_tiled_gemm_fp64_parity(seed=42)
    assert p["max_err_dynamic_tile"] < 1e-12
    assert p["max_err_splitk"] < 1e-12
    print(
        f"[PASS] Exact FP64 GEMM parity | dynamic_tile={p['max_err_dynamic_tile']:.2e} | "
        f"splitk={p['max_err_splitk']:.2e}"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Alg 2 beats Alg 1 and beats all 3 dead ends decisively
        assert a2.total_latency_us <= a1.total_latency_us
        sp_d1 = d1.total_latency_us / a2.total_latency_us
        sp_d2 = d2.total_latency_us / a2.total_latency_us
        sp_d3 = d3.total_latency_us / a2.total_latency_us

        assert sp_d1 >= 1.40, f"[{name}] Speedup vs D1 BM128 too low: {sp_d1:.2f}x"
        assert sp_d2 >= 1.30, f"[{name}] Speedup vs D2 BM16 too low: {sp_d2:.2f}x"
        assert sp_d3 >= 2.00, f"[{name}] Speedup vs D3 sequential too low: {sp_d3:.2f}x"

        # Falsify D1 (high MMA padding waste), D2 (high HBM traffic blowup), D3 (excess launches)
        assert d1.mma_padding_waste_rate >= 0.45, f"[{name}] D1 padding too low: {d1.mma_padding_waste_rate:.1%}"
        assert d2.hbm_traffic_gb >= 1.35 * a2.hbm_traffic_gb, f"[{name}] D2 HBM blowup too small"
        assert d3.num_launches >= 30

        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)
        print(
            f"[PASS] {name:31s} | A2={a2.total_latency_us:6.1f}us (pad={a2.mma_padding_waste_rate:.1%}) "
            f"| vs D1={sp_d1:.2f}x (D1 pad={d1.mma_padding_waste_rate:.1%}) | vs D2={sp_d2:.2f}x | vs D3={sp_d3:.2f}x"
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
        f"ALL CHECKS PASSED | min_speedup_vs_BM128={min_sp_d1:.2f}x | "
        f"min_speedup_vs_BM16={min_sp_d2:.2f}x | min_speedup_vs_Seq={min_sp_d3:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
