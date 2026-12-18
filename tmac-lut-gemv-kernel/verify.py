#!/usr/bin/env python3
"""
Deterministic Verification Suite for tmac-lut-gemv-kernel.
Compiles C++20 SIMD microkernels into a temporary directory (leaving zero ELF binaries
in the repository), verifies 20/20 LLM parity cases (0 exact integer error, < 1e-4 FP32
error, Dequant-FMA, 2D-tiled VNNI GEMM, Base-3 unpack, VNNI INT8), and validates the
analytical roofline & LUT table-explosion invariants.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from roofline_analysis import run_roofline_analysis


def main() -> int:
    t0 = time.perf_counter()
    lab_dir = Path(__file__).resolve().parent
    src_cpp = lab_dir / "tmac_bench.cpp"

    with tempfile.TemporaryDirectory(prefix="tmac_verify_") as tmpdir:
        bin_path = Path(tmpdir) / "tmac_bench"
        compile_cmd = [
            "g++",
            "-O3",
            "-march=native",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Wno-maybe-uninitialized",
            str(src_cpp),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            print("FAIL: C++20 compilation failed:\n", comp.stderr, file=sys.stderr)
            return 1
        if comp.stderr.strip():
            print("FAIL: Unexpected compiler warnings:\n", comp.stderr, file=sys.stderr)
            return 1
        t_compile = time.perf_counter() - t0

        # 1. Run deterministic parity suite across all 5 LLM shapes x 4 weight formats (20 cases)
        t1 = time.perf_counter()
        proc = subprocess.run([str(bin_path), "--mode", "parity"], capture_output=True, text=True)
        t_parity = time.perf_counter() - t1
        if proc.returncode != 0:
            print("FAIL: Parity binary exited non-zero:\n", proc.stderr, proc.stdout, file=sys.stderr)
            return 1

        parity = json.loads(proc.stdout)
        cases = parity["parity_cases"]
        assert len(cases) == 20, f"Expected 20 parity cases, got {len(cases)}"
        assert parity["all_pass"] is True, "C++ parity suite reported all_pass=false"

        max_int_err = 0
        max_fp32_err = 0.0
        max_deq_err = 0.0
        min_fast_sqnr = 999.0
        for c in cases:
            assert c["pass"] is True, f"Case failed: {c}"
            assert c["max_int_err"] == 0, f"Non-zero exact integer error: {c}"
            assert c["max_abs_err_vs_fp32"] < 1e-4, f"FP32 error >= 1e-4: {c}"
            assert c["max_deq_fma_err"] < 1e-4, f"Dequant-FMA error >= 1e-4: {c}"
            assert c["max_vnni_gemm_err"] == 0, f"VNNI GEMM error != 0: {c}"
            max_int_err = max(max_int_err, int(c["max_int_err"]))
            max_fp32_err = max(max_fp32_err, float(c["max_abs_err_vs_fp32"]))
            max_deq_err = max(max_deq_err, float(c["max_deq_fma_err"]))
            min_fast_sqnr = min(min_fast_sqnr, float(c["fast_i8_sqnr_db"]))

        assert parity["base3_max_err"] < 1e-4, f"Base-3 unpack error >= 1e-4: {parity['base3_max_err']}"
        assert parity["vnni_int8_max_err"] == 0, f"VNNI INT8 error != 0: {parity['vnni_int8_max_err']}"

    # 2. Verify analytical roofline & LUT explosion invariants
    roof = run_roofline_analysis()
    assert roof["lut_bytes_per_token_K4096"]["fast_i8_lut_bytes"] == 16384
    assert roof["lut_bytes_per_token_K4096"]["exact_split_i16_lut_bytes"] == 32768

    lut_rows = {r["config"]: r for r in roof["lut_table_explosion"]}
    # All bit-serial T-MAC formats reuse the 16-entry (32 KiB) LUT and fit in 48 KiB L1d
    for k, r in lut_rows.items():
        if "T-MAC bit-serial" in k:
            assert r["lut_entries_per_group"] == 16
            assert r["fits_single_vpshufb"] is True
            assert r["fits_48kib_l1d"] is True
        else:
            assert r["fits_single_vpshufb"] is False
            assert r["fits_48kib_l1d"] is False

    # Verify crossover B* collapses on high-TOPS 2D matrix engines (AMX / H100 TC)
    hw_map = {h["hardware"]: h for h in roof["hardware_crossovers"]}
    assert hw_map["Xeon_8481C_1core_AMX_INT8"]["formats"]["int4"]["crossover_B_star"] <= 4
    assert hw_map["NVIDIA_H100_SXM5_TC_INT8"]["formats"]["int4"]["crossover_B_star"] <= 4
    assert hw_map["NVIDIA_H100_SXM5_TC_INT8"]["formats"]["ternary_1.58b"]["crossover_B_star"] <= 4

    total_s = time.perf_counter() - t0
    summary = {
        "status": "PASS",
        "isa": parity["isa"],
        "parity_cases_passed": len(cases),
        "max_exact_int_err": max_int_err,
        "max_abs_err_vs_fp32": round(max_fp32_err, 9),
        "max_deq_fma_err": round(max_deq_err, 9),
        "min_fast_i8_sqnr_db": round(min_fast_sqnr, 2),
        "base3_max_err": parity["base3_max_err"],
        "vnni_int8_max_err": parity["vnni_int8_max_err"],
        "compile_s": round(t_compile, 2),
        "parity_s": round(t_parity, 2),
        "total_s": round(total_s, 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
