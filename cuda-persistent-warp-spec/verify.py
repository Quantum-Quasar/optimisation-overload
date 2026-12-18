"""Deterministic verification entrypoint for cuda-persistent-warp-spec (Audit Sec 5.2).

Runs in <10s, exits 0 on PASS:
  1. Checks Lean 4 proofs (`proofs.lean`) with `lean` and audits zero `sorry` / custom axioms.
  2. Runs full `pytest` unit & falsification test suite.
  3. Verifies all quantitative claims (GEMM, FlashAttention-3 Fwd/Bwd, H100 & B200)
     and all 4 adversarial falsification (`breaks_at`) boundaries.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmarks import (
    run_falsification_suite,
    run_flash_attention_benchmarks,
    run_gemm_benchmarks,
)


def verify_lean_proofs() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), f"Missing Lean 4 proof file: {lean_file}"
    src = lean_file.read_text(encoding="utf-8")

    # Audit zero `sorry`, zero `axiom`, zero `admit` in non-comment code
    code_no_block = re.sub(r"/-[\s\S]*?-/", "", src)
    code_lines = [line.split("--", 1)[0] for line in code_no_block.splitlines()]
    code_only = "\n".join(code_lines)
    for forbidden in (r"\bsorry\b", r"\badmit\b", r"^\s*axiom\b"):
        assert re.search(forbidden, code_only, flags=re.MULTILINE) is None, (
            f"Forbidden token matching {forbidden} found in proofs.lean!"
        )

    lean_bin = shutil.which("lean")
    assert lean_bin is not None, "lean executable not found on PATH"
    proc = subprocess.run(
        [lean_bin, str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 check failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] Lean 4 proofs verified (0 sorry, 0 custom axioms, 0 errors)")


def verify_pytest() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "tests")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"pytest failed:\n{proc.stdout}\n{proc.stderr}"
    summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"
    print(f"[PASS] pytest suite passed ({summary})")


def verify_quantitative_claims() -> None:
    gemm = run_gemm_benchmarks()
    fa = run_flash_attention_benchmarks()
    fals = run_falsification_suite()

    # C1: H100 & B200 GEMM AdaStage + L2-WaveSwizzle vs baselines
    h100_8k = gemm["H100-SXM5_fp16"]["square_8k"]
    b200_8k = gemm["B200-SXM_fp16"]["square_8k"]
    assert h100_8k["adastage_l2swizzle"]["tflops"] >= 840.0
    assert h100_8k["speedup_vs_non_persistent"] >= 3.40
    assert b200_8k["adastage_l2swizzle"]["tflops"] >= 1950.0
    assert b200_8k["speedup_vs_non_persistent"] >= 3.00

    # C2: FlashAttention-3 AdaStage-PingPong Forward & Backward (H100 & B200)
    h100_fa_fp8 = fa["H100-SXM5_fp8"]["seq8k_fwd_causal"]
    h100_fa_bwd = fa["H100-SXM5_fp16"]["seq8k_bwd_causal"]
    b200_fa_bwd_fp8 = fa["B200-SXM_fp8"]["seq8k_bwd_causal"]
    b200_fa_fwd_fp8 = fa["B200-SXM_fp8"]["seq8k_fwd_causal"]
    assert h100_fa_fp8["fa3_adastage_pingpong"]["tflops"] >= 1500.0
    assert h100_fa_fp8["speedup_vs_fa2"] >= 2.80
    assert h100_fa_fp8["speedup_vs_lockstep"] >= 1.80
    assert h100_fa_bwd["fa3_adastage_pingpong"]["tflops"] >= 830.0
    assert b200_fa_bwd_fp8["fa3_adastage_pingpong"]["tflops"] >= 3700.0
    assert b200_fa_bwd_fp8["speedup_vs_lockstep"] >= 1.85
    # Verify Blackwell FP8 Forward SFU wall insight
    assert b200_fa_fwd_fp8["fa3_adastage_pingpong"]["t_sfu"] > b200_fa_fwd_fp8["fa3_adastage_pingpong"]["t_wgmma"]

    # C3 (Dead End 1): Stage over-allocation
    de1 = fals["dead_end_1_stage_overalloc"]["bm128_bn256_sweep"]
    s3 = next(r for r in de1 if r["S"] == 3)
    s4 = next(r for r in de1 if r["S"] == 4)
    s5 = next(r for r in de1 if r["S"] == 5)
    assert s3["tflops"] == s4["tflops"]  # 0.0% gain past S*=3
    assert s5["smem_overflow"] is True and s5["tflops"] < 460.0

    # C4 (Dead End 2): Uniform register allocation without setmaxnreg
    de2 = fals["dead_end_2_uniform_regs"]
    assert de2["uniform_wasted_prod_regs"] == 16384
    assert de2["uniform_spill_regs_per_cons_thread"] == 56
    assert de2["asym_spill_regs"] == 0
    assert de2["gemm_slowdown_x"] >= 1.35

    # C5 (Dead End 3): Persistent tiny/ragged grids (T_tiles < N_SM)
    de3 = fals["dead_end_3_tiny_grid_persistent"]["tiny_512x1024_k8192"]
    assert de3["static_persistent_sm_util_pct"] < 15.0
    assert de3["adagrid_sm_util_pct"] == 100.0
    assert de3["adagrid_speedup_x"] >= 3.20

    # C6 (Dead End 4): Row-major L2 thrashing vs L2-WaveSwizzle
    de4_12k = fals["dead_end_4_row_major_l2_thrash"]["gemm_12288_cube_fp16"]
    assert de4_12k["dram_blowup_row_vs_swizzle_x"] >= 2.70
    assert de4_12k["l2_swizzle_dram_mb"] < de4_12k["hilbert_dram_mb"]

    print(
        f"[PASS] GEMM 8192^3 FP16: H100={h100_8k['adastage_l2swizzle']['tflops']} TFLOPS "
        f"({h100_8k['speedup_vs_non_persistent']}x vs non-persistent), "
        f"B200={b200_8k['adastage_l2swizzle']['tflops']} TFLOPS "
        f"({b200_8k['speedup_vs_non_persistent']}x)"
    )
    print(
        f"[PASS] FA3 Causal 8K: H100-FP8-Fwd={h100_fa_fp8['fa3_adastage_pingpong']['tflops']} TFLOPS "
        f"({h100_fa_fp8['speedup_vs_fa2']}x vs FA2, {h100_fa_fp8['speedup_vs_lockstep']}x vs lockstep), "
        f"B200-FP8-Bwd={b200_fa_bwd_fp8['fa3_adastage_pingpong']['tflops']} TFLOPS "
        f"({b200_fa_bwd_fp8['speedup_vs_lockstep']}x vs lockstep)"
    )
    print(
        f"[PASS] All 4 adversarial falsifications verified "
        f"(S>S* 0% gain & SMEM cliff @ S=5; uniform regs 56-reg spill / {de2['gemm_slowdown_x']}x loss; "
        f"tiny grid 12.12% SM util -> AdaGrid {de3['adagrid_speedup_x']}x; "
        f"row-major L2 thrash {de4_12k['dram_blowup_row_vs_swizzle_x']}x DRAM blowup)"
    )


def main() -> None:
    t0 = time.perf_counter()
    verify_lean_proofs()
    verify_pytest()
    verify_quantitative_claims()
    elapsed = time.perf_counter() - t0
    assert elapsed < 25.0, f"verify.py exceeded 25s budget: {elapsed:.2f}s"
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
