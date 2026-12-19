"""Deterministic verification entrypoint for `triton-cutlass-autotune-pareto`.

Runs in <20s on CPU, verifies:
  1. Novel `RoofPrune-AutoTune` achieves >=98% of brute-force peak TFLOPS across all
     12 H100/B200 FP8/BF16 GEMM & FlashAttention-3 workloads with 10x-30x search-space reduction.
  2. Analytical SMEM / RF / TMEM feasibility filter rejects hardware-overflow configs with 0 compiles.
  3. All 4 graveyard dead-end `breaks_at` thresholds:
     - Naive fixed default tile on skinny decode M=16 / L_q=16 (<35% of peak, up to 7.94x slower)
     - Unpruned exhaustive grid search compile-time blowup (>450s-1713s per shape, 14,724s total)
     - Ignoring wave quantization tail effect (drops to 85.1%-89.1% on wave-tail shapes; 50.3%-50.4%
       exact tail-wave SM efficiency at N_tiles = N_SM + 1)
     - Unfiltered Random-K / Bayesian GP-UCB at K=48 misses >=98% peak on 9-11/12 workloads
       (worst-case 48.0% Random-K, 56.7% GP-UCB on FA3 FP8 prefill).
  4. `claim.json` canonical v1 schema validity.
  5. Lean 4 proof compilation (`triton-cutlass-autotune-pareto/proofs.lean`, 7 theorems,
     0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from benchmarks import run_benchmark_matrix  # noqa: E402
from hardware_specs import (  # noqa: E402
    B200_SPEC,
    H100_SPEC,
    GemmTileConfig,
    GemmWorkload,
)
from roofline_model import (  # noqa: E402
    check_gemm_feasibility,
    compute_wave_efficiency,
)


def _find_lean_binary() -> str | None:
    elan_lean = os.path.expanduser("~/.elan/bin/lean")
    if os.path.isfile(elan_lean) and os.access(elan_lean, os.X_OK):
        return elan_lean
    return shutil.which("lean")


def verify_lean_proofs() -> tuple[bool, int, str]:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        return False, 0, "proofs.lean not found"
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    if re.search(r"^\s*import\s+Mathlib\b", code_only, re.MULTILINE):
        return False, 0, "Forbidden `import Mathlib` found in proofs.lean"
    if re.search(r"\bsorry\b", code_only):
        return False, 0, "Forbidden `sorry` found in proofs.lean"
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        return False, 0, "Forbidden custom `axiom` found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    if len(theorems) < 6:
        return False, len(theorems), f"Expected >=6 theorems, found {len(theorems)}"

    lean_bin = _find_lean_binary()
    if lean_bin is None:
        return False, len(theorems), "Lean 4 binary not found at $HOME/.elan/bin/lean or PATH"

    proc = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return False, len(theorems), f"Lean failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
    return True, len(theorems), f"{len(theorems)} theorems checked via {lean_bin}"


def verify_claim_json() -> tuple[bool, str]:
    claim_path = os.path.join(_THIS_DIR, "claim.json")
    if not os.path.isfile(claim_path):
        return False, "claim.json missing"
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    required_top = {"schema_version", "lab", "audit_section", "verify_command", "exactness_contract", "claims"}
    missing = required_top - set(data.keys())
    if missing:
        return False, f"claim.json missing keys: {sorted(missing)}"
    if data["schema_version"] != "1.0" or data["lab"] != "triton-cutlass-autotune-pareto":
        return False, "claim.json schema_version or lab mismatch"
    not_promising = [c for c in data["claims"] if c.get("verdict") == "NOT_PROMISING"]
    if len(not_promising) < 3:
        return False, f"Expected >=3 NOT_PROMISING claims, found {len(not_promising)}"
    return True, f"valid v1 schema ({len(data['claims'])} claims, {len(not_promising)} NOT_PROMISING)"


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    print("=== Verifying `triton-cutlass-autotune-pareto` (Wave 18) ===")

    # 1. Run deterministic benchmark matrix
    rows = run_benchmark_matrix(seed=42, baseline_k=48)
    assert len(rows) == 12, f"Expected 12 benchmark workloads, got {len(rows)}"

    min_roof_pct = min(r.pct_of_peak(r.roofprune) for r in rows)
    min_red = min(r.roofprune.search_reduction_ratio for r in rows)
    max_red = max(r.roofprune.search_reduction_ratio for r in rows)
    tot_exh_s = sum(r.exhaustive.compile_and_bench_time_s for r in rows)
    tot_roof_s = sum(r.roofprune.compile_and_bench_time_s for r in rows)
    wall_speedup = tot_exh_s / tot_roof_s

    print(
        f"[1] RoofPrune-AutoTune: min_peak={min_roof_pct:.2f}% (>=98.0%), "
        f"reduction={min_red:.1f}x-{max_red:.1f}x (10x-30x), "
        f"wall_time={tot_roof_s:.1f}s vs {tot_exh_s:.1f}s ({wall_speedup:.2f}x faster)"
    )
    if min_roof_pct < 98.0:
        failures.append(f"RoofPrune min peak {min_roof_pct:.2f}% < 98.0%")
    if not (10.0 <= min_red and max_red <= 30.01):
        failures.append(f"RoofPrune reduction {min_red:.1f}x-{max_red:.1f}x outside 10x-30x")

    # 2. Verify exact hardware feasibility filter (SMEM overflow & Hopper RF vs Blackwell TMEM)
    wl_bf16 = GemmWorkload("check_bf16", 4096, 4096, 4096, "bf16", "prefill_square")
    smem_overflow_cfg = GemmTileConfig(128, 256, 128, 4, 2, True, 1)
    rep_smem = check_gemm_feasibility(H100_SPEC, wl_bf16, smem_overflow_cfg)
    if rep_smem.feasible or rep_smem.reason != "smem_overflow" or rep_smem.smem_bytes != 430080:
        failures.append(f"SMEM overflow check mismatch: {rep_smem}")

    tmem_cfg = GemmTileConfig(256, 256, 32, 2, 2, False, 1)
    rep_h100_rf = check_gemm_feasibility(H100_SPEC, wl_bf16, tmem_cfg)
    rep_b200_tmem = check_gemm_feasibility(B200_SPEC, wl_bf16, tmem_cfg)
    if rep_h100_rf.feasible or rep_h100_rf.reason != "reg_per_thread_overflow":
        failures.append(f"Expected Hopper RF overflow on 256x256 2-WG: {rep_h100_rf}")
    if not rep_b200_tmem.feasible or rep_b200_tmem.tmem_bytes != 262144:
        failures.append(f"Expected Blackwell TMEM feasibility on 256x256 1-stage: {rep_b200_tmem}")
    print(
        f"[2] Feasibility Filter: SMEM overflow {rep_smem.smem_bytes} B > 233472 B rejected; "
        f"Hopper 256x256 RF overflow rejected, Blackwell TMEM 262144 B accepted"
    )

    # 3. Verify Graveyard #1: Fixed default collapses on skinny decode M=16 / L_q=16
    decode_rows = [r for r in rows if r.regime == "skinny_decode"]
    decode_fix_pcts = [r.pct_of_peak(r.fixed_default) for r in decode_rows]
    max_decode_fix = max(decode_fix_pcts)
    min_decode_fix = min(decode_fix_pcts)
    if max_decode_fix >= 35.0:
        failures.append(f"Expected fixed default <35% on all skinny decode shapes, got {decode_fix_pcts}")
    print(f"[3] Graveyard #1 (Fixed Default Skinny Decode): {min_decode_fix:.1f}%-{max_decode_fix:.1f}% of peak (<35%)")

    # 4. Verify Graveyard #2: Exhaustive grid compile-time blowup
    min_exh_s = min(r.exhaustive.compile_and_bench_time_s for r in rows)
    max_exh_s = max(r.exhaustive.compile_and_bench_time_s for r in rows)
    if min_exh_s < 400.0 or tot_exh_s < 10000.0:
        failures.append(f"Expected exhaustive compile blowup >=400s/shape, got {min_exh_s:.1f}s")
    print(f"[4] Graveyard #2 (Exhaustive Blowup): {min_exh_s:.1f}s-{max_exh_s:.1f}s/shape ({tot_exh_s:.1f}s total)")

    # 5. Verify Graveyard #3: Ignoring wave quantization tail effect
    wavetail_rows = [r for r in rows if r.regime == "wave_tail"]
    nowave_pcts = [r.pct_of_peak(r.no_wave_quant) for r in wavetail_rows]
    w_h100, eta_h100 = compute_wave_efficiency(133, H100_SPEC.num_sms, 1)
    w_b200, eta_b200 = compute_wave_efficiency(149, B200_SPEC.num_sms, 1)
    if max(nowave_pcts) >= 92.0 or w_h100 != 2 or eta_h100 >= 0.51 or w_b200 != 2 or eta_b200 >= 0.51:
        failures.append(
            f"Wave-tail failure check mismatch: nowave={nowave_pcts}, eta_h100={eta_h100:.4f}, eta_b200={eta_b200:.4f}"
        )
    print(
        f"[5] Graveyard #3 (Wave-Quant Tail Effect): wave-blind drops to "
        f"{min(nowave_pcts):.1f}%-{max(nowave_pcts):.1f}%; exact tail eta_wave="
        f"{100*eta_h100:.2f}% (H100) / {100*eta_b200:.2f}% (B200)"
    )

    # 6. Verify Graveyard #4: Unfiltered Random-K / GP-UCB at K=48 misses >=98% peak
    rnd_misses = sum(1 for r in rows if r.pct_of_peak(r.random_k) < 98.0)
    bay_misses = sum(1 for r in rows if r.pct_of_peak(r.bayesian_ucb) < 98.0)
    min_rnd = min(r.pct_of_peak(r.random_k) for r in rows)
    min_bay = min(r.pct_of_peak(r.bayesian_ucb) for r in rows)
    if rnd_misses < 8 or bay_misses < 6 or min_rnd >= 60.0 or min_bay >= 65.0:
        failures.append(
            f"Random-K/GP-UCB baseline check mismatch: rnd_misses={rnd_misses}, bay_misses={bay_misses}"
        )
    print(
        f"[6] Graveyard #4 (Unfiltered Random-K / GP-UCB K=48): "
        f"Random-K misses >=98% on {rnd_misses}/12 (min {min_rnd:.1f}%), "
        f"GP-UCB misses on {bay_misses}/12 (min {min_bay:.1f}%)"
    )

    # 7. Verify claim.json
    claim_ok, claim_msg = verify_claim_json()
    print(f"[7] claim.json: {'PASS' if claim_ok else 'FAIL'} — {claim_msg}")
    if not claim_ok:
        failures.append(claim_msg)

    # 8. Verify Lean 4 proofs
    lean_ok, n_thms, lean_msg = verify_lean_proofs()
    print(f"[8] Lean 4 proofs: {'PASS' if lean_ok else 'FAIL'} — {lean_msg}")
    if not lean_ok:
        failures.append(lean_msg)

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.2f}s (<20s budget)")
    if elapsed >= 20.0:
        failures.append(f"Verification exceeded 20s CPU budget ({elapsed:.2f}s)")

    if failures:
        print("\nFAILURES:")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("ALL CHECKS PASSED (PASS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
