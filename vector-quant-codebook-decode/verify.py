#!/usr/bin/env python3
"""Deterministic verification script for vector-quant-codebook-decode."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hardware_model import AVX512_CPU, B200_SXM, H100_SXM5, codebook_table_bytes  # noqa: E402
from quantizers import apply_rht, invert_rht, make_rht_signs  # noqa: E402
from simulator import run_benchmark_suite  # noqa: E402


def find_lean() -> str | None:
    cand = Path.home() / ".elan" / "bin" / "lean"
    if cand.exists():
        return str(cand)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    # 1. Exact Hadamard RHT orthogonality
    rng = np.random.default_rng(42)
    x_test = rng.standard_normal((16, 256))
    signs = make_rht_signs(256, seed=42)
    rht_err = float(np.max(np.abs(invert_rht(apply_rht(x_test, signs), signs) - x_test)))
    check(rht_err < 1e-13, f"Exact Walsh-Hadamard RHT orthogonality: max_abs_err={rht_err:.2e}")

    # 2. Full benchmark suite
    res = run_benchmark_suite(seed=42)
    residency = res["residency"]
    roofline = res["roofline"]
    crossovers = res["crossovers"]
    accuracy = res["accuracy"]

    # 3. Bitwidth residency bounds (b_c in {8, 10, 12, 14, 16})
    by_bc = {r.bitwidth: r for r in residency}
    check(
        by_bc[8].dual_cb_bytes == 8192
        and by_bc[8].fits_l1d_32kb_dual
        and by_bc[8].fits_smem_64kb_dual
        and (not by_bc[12].fits_l1d_32kb_single)
        and (not by_bc[12].fits_smem_64kb_dual)
        and by_bc[16].dual_cb_bytes == 2097152,
        (
            f"Codebook SRAM/L1d residency bounds: b_c=8 dual={by_bc[8].dual_cb_bytes}B (fits L1d/SMEM), "
            f"b_c=12 breaks 32KB L1d ({by_bc[12].single_cb_bytes}B) & 64KB SMEM dual ({by_bc[12].dual_cb_bytes}B), "
            f"b_c=16 dual={by_bc[16].dual_cb_bytes}B (32x SMEM, 64x L1d)"
        ),
    )

    # 4. Claim C1: Small-batch B=1 speedups across H100, B200, AVX-512
    for target, min_fp16_sp, min_w4_sp, min_aqlm_sp in (
        (H100_SXM5, 4.5, 1.55, 12.0),
        (B200_SXM, 3.5, 1.35, 9.0),
        (AVX512_CPU, 7.0, 2.00, 30.0),
    ):
        row = roofline[target.name][1]
        vq = row["e8p_sram_vecq"]
        fp16 = row["fp16_dense"]
        w4 = row["w4a16_int4"]
        aqlm = row["aqlm_2x16"]
        sp_fp16 = fp16.total_time_us / vq.total_time_us
        sp_w4 = w4.total_time_us / vq.total_time_us
        sp_aqlm = aqlm.total_time_us / vq.total_time_us
        check(
            vq.sram_resident
            and (not aqlm.sram_resident)
            and (not vq.used_fallback)
            and sp_fp16 >= min_fp16_sp
            and sp_w4 >= min_w4_sp
            and sp_aqlm >= min_aqlm_sp,
            (
                f"C1 {target.name} B=1: E8P-SRAM-VecQ={vq.total_time_us:.2f}us -> "
                f"{sp_fp16:.2f}x vs FP16 ({fp16.total_time_us:.2f}us), "
                f"{sp_w4:.2f}x vs W4A16 ({w4.total_time_us:.2f}us), "
                f"{sp_aqlm:.2f}x vs AQLM2x16 ({aqlm.total_time_us:.2f}us)"
            ),
        )

    # 5. Claim C2 & C7 Graveyard: Batch crossover B* & hybrid fallback vs pure VQ large-B wall
    for target in (H100_SXM5, B200_SXM, AVX512_CPU):
        bstar = crossovers[target.name]
        b_hi = 64 if target.is_gpu else 16
        row_hi = roofline[target.name][b_hi]
        vq_nf = row_hi["e8p_sram_vecq_nofallback"]
        vq_hyb = row_hi["e8p_sram_vecq"]
        w4 = row_hi["w4a16_int4"]
        slowdown = vq_nf.total_time_us / w4.total_time_us
        check(
            1 < bstar < b_hi
            and vq_hyb.used_fallback
            and abs(vq_hyb.total_time_us - w4.total_time_us) < 1e-9
            and slowdown > 1.50,
            (
                f"C2/C7 {target.name} crossover B*={bstar}: at B={b_hi}, pure VQ={vq_nf.total_time_us:.2f}us "
                f"({slowdown:.2f}x slower than W4A16={w4.total_time_us:.2f}us), hybrid fallback={vq_hyb.total_time_us:.2f}us"
            ),
        )

    # 6. Claim C3 & C6 Graveyard: Exact codebook-lookup GEMV parity + +-12 sigma outlier robustness
    out12 = accuracy["outlier_12sigma"]
    clean = accuracy["gaussian_clean"]
    e8p_out = out12["e8p_sram_vecq"]
    unrot_out = out12["unrotated_vq"]
    mse_ratio = unrot_out.weight_mse / e8p_out.weight_mse
    max_parity_err = max(
        clean["e8p_sram_vecq"].lookup_parity_max_abs_err,
        clean["unrotated_vq"].lookup_parity_max_abs_err,
        e8p_out.lookup_parity_max_abs_err,
        unrot_out.lookup_parity_max_abs_err,
    )
    check(
        max_parity_err < 1e-12 and e8p_out.codebook_bytes_fp16 == 8192,
        f"C3 Exact codebook-lookup GEMV parity: max_abs_err={max_parity_err:.2e} (<1e-12), codebook={e8p_out.codebook_bytes_fp16}B",
    )
    check(
        mse_ratio > 2.0 and e8p_out.gemv_cosine_sim > 0.94 and unrot_out.gemv_cosine_sim < 0.92,
        (
            f"C3/C6 +-12sigma outliers: E8P-SRAM-VecQ MSE={e8p_out.weight_mse:.5f} (cos={e8p_out.gemv_cosine_sim:.5f}) "
            f"vs Unrotated VQ MSE={unrot_out.weight_mse:.5f} (cos={unrot_out.gemv_cosine_sim:.5f}, {mse_ratio:.2f}x worse MSE)"
        ),
    )

    # 7. Claim C5 Graveyard: AQLM 2x16-bit slower than even FP16 at B=1 due to HBM gather thrash
    aqlm_h100 = roofline[H100_SXM5.name][1]["aqlm_2x16"]
    fp16_h100 = roofline[H100_SXM5.name][1]["fp16_dense"]
    check(
        (not aqlm_h100.sram_resident)
        and aqlm_h100.codebook_bytes == codebook_table_bytes(16, 8, 2, 2)
        and aqlm_h100.total_time_us > fp16_h100.total_time_us * 2.5,
        (
            f"C5 Graveyard [AQLM 2x16-bit Thrash]: table={aqlm_h100.codebook_bytes // 1024}KB > 64KB SMEM, "
            f"H100 B=1={aqlm_h100.total_time_us:.2f}us ({aqlm_h100.total_time_us / fp16_h100.total_time_us:.2f}x slower than FP16)"
        ),
    )

    # 8. Canonical claim.json v1 validation
    claim_path = HERE / "claim.json"
    claim_data = json.loads(claim_path.read_text())
    not_prom = [c for c in claim_data.get("claims", []) if c.get("verdict") == "NOT_PROMISING"]
    check(
        claim_data.get("schema_version") == "1.0"
        and claim_data.get("lab") == "vector-quant-codebook-decode"
        and len(claim_data.get("claims", [])) >= 6
        and len(not_prom) >= 3,
        f"Canonical claim.json v1 valid ({len(claim_data.get('claims', []))} claims, {len(not_prom)} NOT_PROMISING)",
    )

    # 9. Lean 4 pure Init proofs check
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    check(lean_bin is not None and proofs_path.exists(), f"Lean 4 binary & proofs.lean present ({lean_bin})")
    if lean_bin and proofs_path.exists():
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        has_axiom = bool(re.search(r"\baxiom\b", txt))
        thm_count = len(re.findall(r"\btheorem\s+", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib and not has_axiom and thm_count >= 6,
            f"Lean 4 proofs ({thm_count} theorems): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        )

    elapsed = time.perf_counter() - t0
    check(elapsed < 20.0, f"Runtime budget <20s satisfied ({elapsed:.2f}s)")
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
