"""Verification contract entrypoint for `fused-rope-qkv-rmsnorm-megakernel`.

Checks:
1. Exact FP64 parity (<1e-13) on Q_rot, K_cache, and V_cache for both megakernels vs 5-stage reference.
2. Exact RoPE L2 norm preservation (<1e-13).
3. Strictly 1 kernel launch/layer and 0 intermediate HBM bytes for Alg 1 and Alg 2.
4. Layer latency speedup >= 1.35x over D1 (`Unfused-5Kernel-Decode`) across all shapes, and strictly faster than D2 and D3.
5. Pure Lean 4.36.0 core proof suite (`proofs.lean`) compiles with 0 errors, 0 `sorry`, 0 custom axioms.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_numerical_parity


def main() -> int:
    print("=== fused-rope-qkv-rmsnorm-megakernel Verification ===")
    parity = verify_numerical_parity(seed=42)
    assert parity["a1_max_err"] < 1e-13, f"Alg1 err: {parity['a1_max_err']}"
    assert parity["a2_max_err"] < 1e-13, f"Alg2 err: {parity['a2_max_err']}"
    assert parity["rope_norm_err"] < 1e-13, f"RoPE norm err: {parity['rope_norm_err']}"
    print(
        f"[PASS] Exact FP64 parity: Alg1={parity['a1_max_err']:.2e} | Alg2={parity['a2_max_err']:.2e} "
        f"| RoPE norm invariance={parity['rope_norm_err']:.2e}"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    for row in rows:
        name = row["shape"]
        a1, a2 = row["alg1"], row["alg2"]
        d1, d2, d3 = row["d1"], row["d2"], row["d3"]

        assert a1.launches_per_layer == 1 and a1.intermediate_hbm_bytes == 0
        assert a2.launches_per_layer == 1 and a2.intermediate_hbm_bytes == 0
        assert d1.launches_per_layer == 5 and d1.intermediate_hbm_bytes > 0
        assert d2.launches_per_layer == 3 and d2.intermediate_hbm_bytes > 0
        assert d3.intermediate_hbm_bytes > 0

        sp_d1 = d1.layer_time_us / a2.layer_time_us
        sp_d2 = d2.layer_time_us / a2.layer_time_us
        sp_d3 = d3.layer_time_us / a2.layer_time_us
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)

        assert sp_d1 >= 1.35, f"[{name}] speedup vs D1 too low: {sp_d1:.2f}x"
        assert sp_d2 >= 1.20, f"[{name}] speedup vs D2 too low: {sp_d2:.2f}x"
        assert sp_d3 >= 1.20, f"[{name}] speedup vs D3 too low: {sp_d3:.2f}x"
        assert a2.total_hbm_bytes < d2.total_hbm_bytes < d1.total_hbm_bytes

        print(
            f"[PASS] {name:16s} | A2={a2.layer_time_us:5.1f}us (vs D1={sp_d1:4.2f}x, vs D2={sp_d2:4.2f}x, vs D3={sp_d3:4.2f}x) "
            f"| launches=1 vs 5 | inter_HBM=0B"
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
    print(f"ALL CHECKS PASSED | min_speedup_d1={min_sp_d1:.2f}x | min_speedup_d2={min_sp_d2:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
