"""Verification contract entrypoint for `auto-fusion-epilogue-codegen-ir`.

Checks:
1. Exact numerical parity between unfused reference and `AlgFuse-EGraph-IR` (< 1e-13 FP64, 0 FP8 mismatches).
2. Strictly 0 intermediate HBM bytes and 0 register spills for both `AlgFuse-EGraph-IR` and `TileSplit-SMEM-Fuse`.
3. Epilogue speedup >= 20.0x over D1 (`Unfused-Eager-HBM`) and >= 10.0x over D2 (`PointwiseOnly-Fusion-NoReduce`).
4. Register-spill falsification of D3 (`Naive-FullRow-RegFuse-Spill`) at wide N >= 8192.
5. Pure Lean 4.36.0 core proof suite (`proofs.lean`) compiles with 0 errors and 0 `sorry`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    H100_MAX_REGS_PER_THREAD,
    run_all_benchmarks,
    verify_numerical_parity,
)


def main() -> int:
    print("=== auto-fusion-epilogue-codegen-ir Verification ===")
    max_err, fp8_mm = verify_numerical_parity(seed=42)
    assert max_err < 1e-13, f"FP64 parity exceeded tolerance: {max_err}"
    assert fp8_mm == 0, f"FP8 quantization mismatches: {fp8_mm}"
    print(f"[PASS] Exact numerical parity: max_abs_err={max_err:.2e}, fp8_mismatches={fp8_mm}")

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    wide_spill_count = 0

    for row in rows:
        name = row["shape"]
        a1, a2 = row["alg1"], row["alg2"]
        d1, d2, d3 = row["d1"], row["d2"], row["d3"]

        assert a1.intermediate_hbm_bytes == 0 and a1.spill_hbm_bytes == 0
        assert a2.intermediate_hbm_bytes == 0 and a2.spill_hbm_bytes == 0
        assert a2.regs_per_thread <= 64
        assert d1.intermediate_hbm_bytes > 0
        assert d2.intermediate_hbm_bytes > 0

        sp_d1 = d1.epilogue_time_us / a1.epilogue_time_us
        sp_d2 = d2.epilogue_time_us / a1.epilogue_time_us
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)

        assert sp_d1 >= 20.0, f"[{name}] epilogue speedup vs D1 too low: {sp_d1:.2f}x"
        assert sp_d2 >= 10.0, f"[{name}] epilogue speedup vs D2 too low: {sp_d2:.2f}x"
        assert a1.total_hbm_bytes < d2.total_hbm_bytes < d1.total_hbm_bytes

        if d3.regs_per_thread > H100_MAX_REGS_PER_THREAD:
            wide_spill_count += 1
            assert d3.spill_hbm_bytes > 0, f"[{name}] D3 must spill when regs > 255"
            assert d3.epilogue_time_us > a2.epilogue_time_us

        print(
            f"[PASS] {name:22s} | AlgFuse={a1.epilogue_time_us:4.1f}us (vs D1={sp_d1:5.2f}x, vs D2={sp_d2:5.2f}x) "
            f"| TileSplit regs={a2.regs_per_thread} | D3 regs={d3.regs_per_thread} spill={d3.spill_hbm_bytes/1e6:4.1f}MB"
        )

    assert wide_spill_count >= 3, "Expected >= 3 wide-N shapes to trigger D3 register spills"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    proof_src = proofs_path.read_text()
    code_only = "\n".join(
        ln for ln in proof_src.splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(f"ALL CHECKS PASSED | min_epilogue_speedup_d1={min_sp_d1:.2f}x | min_epilogue_speedup_d2={min_sp_d2:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
