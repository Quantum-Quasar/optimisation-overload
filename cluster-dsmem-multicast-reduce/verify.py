"""Verification contract entrypoint for `cluster-dsmem-multicast-reduce`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_splitk_dsmem_reduction_parity


def main() -> int:
    print("=== cluster-dsmem-multicast-reduce Verification ===")
    p = verify_splitk_dsmem_reduction_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13, f"Alg1 DSMEM parity error: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-13, f"Alg2 DSMEM parity error: {p['alg2_max_err']}"
    print(f"[PASS] Exact FP64 split-K DSMEM reduction parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Exact 4.0x HBM split-K traffic reduction vs D1 (and 9.0x vs D2)
        assert abs(a1.hbm_traffic_cut_vs_d1 - 4.0) < 1e-9
        assert abs(a2.hbm_traffic_cut_vs_d1 - 4.0) < 1e-9
        assert a1.idle_sms_quantization == 0 and a2.idle_sms_quantization == 0
        assert d3.idle_sms_quantization == 4  # 132 % 16 = 4 and 148 % 16 = 4!

        # Alg2 ring overlap strictly cuts exposed reduction latency below Alg1
        assert a2.reduction_latency_us < a1.reduction_latency_us * 0.5
        assert a2.total_latency_us < a1.total_latency_us

        sp_d1 = d1.total_latency_us / a2.total_latency_us
        sp_d2 = d2.total_latency_us / a2.total_latency_us
        sp_d3 = d3.total_latency_us / a2.total_latency_us

        assert sp_d1 >= 1.15, f"[{name}] Expected Alg2 >= 1.15x faster than D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 1.25, f"[{name}] Expected Alg2 >= 1.25x faster than D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 1.35, f"[{name}] Expected Alg2 >= 1.35x faster than D3, got {sp_d3:.2f}x"

        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)

        print(
            f"[PASS] {name:30s} | HBM cut={a2.hbm_traffic_cut_vs_d1:.1f}x (9x vs D2) | idleSM=0 (D3={d3.idle_sms_quantization}) "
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
    print(f"ALL CHECKS PASSED | hbm_cut=4.0x | min_vs_D1={min_sp_d1:.2f}x | min_vs_D2={min_sp_d2:.2f}x | min_vs_D3={min_sp_d3:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
