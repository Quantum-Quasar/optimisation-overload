"""Fast, deterministic end-to-end verification script for structured-linear-monarch/.

Runs:
  1. benchmarks.py (regenerating benchmark_results.json)
  2. pytest on tests/test_structured_linear.py
  3. claim.json numerical cross-check against fresh benchmark_results.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    # 1. Run benchmarks
    r1 = subprocess.run([sys.executable, str(ROOT / "benchmarks.py")], cwd=ROOT, check=False)
    if r1.returncode != 0:
        print("FAIL: benchmarks.py exited with non-zero status", file=sys.stderr)
        return r1.returncode

    # 2. Run pytest
    r2 = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
        cwd=ROOT,
        check=False,
    )
    if r2.returncode != 0:
        print("FAIL: pytest suite failed", file=sys.stderr)
        return r2.returncode

    # 3. Cross-check claim.json against freshly computed benchmark_results.json
    claim = json.loads((ROOT / "claim.json").read_text())
    bench = json.loads((ROOT / "benchmark_results.json").read_text())
    vc = claim["verified_claims"]

    # Check exact parity bounds
    max_monarch_err = max(v["forward_max_abs_err"] for v in bench["exact_parity"]["monarch"].values())
    assert max_monarch_err < 1e-12
    assert bench["exact_parity"]["butterfly"]["forward_max_abs_err"] < 1e-12
    assert bench["exact_parity"]["kronecker"]["forward_max_abs_err"] < 1e-12
    for label in ["F(2x2,3x3)", "F(4x4,3x3)", "F(6x6,3x3)_opt"]:
        assert bench["winograd"]["tiles"][label]["precision"]["fp64"]["max_abs_err"] < 1e-12

    # Check claimed headline metrics match within 1e-3 tolerance
    h100 = bench["roofline"]["gpus"]["H100-SXM5-BF16"]
    b200 = bench["roofline"]["gpus"]["B200-SXM-BF16"]

    assert abs(h100["analytical_asymptotic_crossover_N"]["sram_fused"] - vc["h100_asymptotic_crossover_N_sram_fused"]) < 0.2
    assert abs(h100["analytical_asymptotic_crossover_N"]["unfused"] - vc["h100_asymptotic_crossover_N_unfused"]) < 0.2
    assert h100["crossover_N_by_batch"]["B=1"]["unfused_continuous_N"] == vc["h100_b1_unfused_crossover_N"]
    assert b200["crossover_N_by_batch"]["B=1"]["unfused_continuous_N"] == vc["b200_b1_unfused_crossover_N"]

    row_h100_4k = next(r for r in h100["grid"] if r["N"] == 4096 and r["B"] == 1024)
    row_h100_16k = next(r for r in h100["grid"] if r["N"] == 16384 and r["B"] == 1024)
    row_h100_8k = next(r for r in h100["grid"] if r["N"] == 8192 and r["B"] == 1024)

    assert abs(row_h100_4k["speedup_monarch_sram_fused"] - vc["h100_n4096_b1024_monarch_sram_fused_speedup"]) < 0.01
    assert abs(row_h100_16k["speedup_monarch_sram_fused"] - vc["h100_n16384_b1024_monarch_sram_fused_speedup"]) < 0.01
    assert abs(row_h100_8k["speedup_butterfly_unfused"] - vc["h100_n8192_b1024_butterfly_unfused_speedup"]) < 0.01

    assert abs(
        bench["winograd"]["tiles"]["F(6x6,3x3)_opt"]["precision"]["bf16"]["rel_l2_err"]
        - vc["winograd_f6x6_opt_bf16_rel_l2_err"]
    ) < 0.001
    assert abs(
        bench["winograd"]["tiles"]["F(6x6,3x3)_int"]["precision"]["bf16"]["rel_l2_err"]
        - vc["winograd_f6x6_int_bf16_rel_l2_err"]
    ) < 0.01

    print("\nALL VERIFICATION CHECKS PASSED (claim.json <-> benchmark_results.json <-> pytest).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
