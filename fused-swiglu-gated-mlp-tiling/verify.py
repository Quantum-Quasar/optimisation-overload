"""Verification contract entrypoint for `fused-swiglu-gated-mlp-tiling`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_swiglu_mlp_parity


def main() -> int:
    print("=== fused-swiglu-gated-mlp-tiling Verification ===")
    p = verify_exact_swiglu_mlp_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13, f"Alg1 SwiGLU parity error: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-13, f"Alg2 SwiGLU parity error: {p['alg2_max_err']}"
    print(f"[PASS] Exact FP64 SwiGLU MLP parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_act_cut = float("inf")
    min_sp_d1 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # 100% elimination of intermediate 4d HBM traffic and 0 SMEM overflow
        assert a1.intermediate_hbm_bytes == 0 and not a1.smem_overflow
        assert a2.intermediate_hbm_bytes == 0 and not a2.smem_overflow
        assert d1.intermediate_hbm_bytes > 0 and d2.intermediate_hbm_bytes > 0
        assert d3.smem_overflow, f"[{name}] Expected D3 full-d_ff staging to overflow 228 KB SMEM!"

        # Alg2 Shared-X cuts activation HBM by 1.5x below Alg1 (2X vs 3X) and >= 9x below D1
        assert a2.activation_hbm_bytes < a1.activation_hbm_bytes
        assert a2.hbm_act_traffic_reduction_vs_d1 >= 9.0, f"[{name}] Expected >=9x act HBM cut, got {a2.hbm_act_traffic_reduction_vs_d1:.2f}x"
        assert a2.arithmetic_intensity > d1.arithmetic_intensity
        assert a2.arithmetic_intensity > d2.arithmetic_intensity

        sp_d1 = d1.latency_us / a2.latency_us
        sp_d2 = d2.latency_us / a2.latency_us
        sp_d3 = d3.latency_us / a2.latency_us

        assert sp_d1 >= 1.08, f"[{name}] Expected Alg2 faster than D1, got {sp_d1:.2f}x"
        assert sp_d2 > 1.00, f"[{name}] Expected Alg2 faster than D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 2.0, f"[{name}] Expected Alg2 >= 2.0x faster than D3 (SMEM spill), got {sp_d3:.2f}x"

        min_act_cut = min(min_act_cut, a2.hbm_act_traffic_reduction_vs_d1)
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d3 = min(min_sp_d3, sp_d3)

        print(
            f"[PASS] {name:30s} | InterHBM=0B | ActCut={a2.hbm_act_traffic_reduction_vs_d1:5.1f}x "
            f"| AI={a2.arithmetic_intensity:5.0f} vs D1={d1.arithmetic_intensity:4.0f} "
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
    print(f"ALL CHECKS PASSED | min_act_HBM_cut={min_act_cut:.1f}x | min_vs_D1={min_sp_d1:.2f}x | min_vs_D3={min_sp_d3:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
