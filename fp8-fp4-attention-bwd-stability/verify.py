#!/usr/bin/env python3
"""Deterministic verification entrypoint for `fp8-fp4-attention-bwd-stability/`.

Runs in <15s on CPU, checks all quantitative claims, numerical parity gates,
falsification graveyard thresholds, and machine-checked Lean 4 proofs (`proofs.lean`).
Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmarks import (  # noqa: E402
    run_dk_dv_accumulator_sr_vs_rtne,
    run_e4m3_dp_underflow_cliff,
    run_exact_tiling_parity,
    run_fp4_unrotated_dq_sweep,
    run_long_context_sweep,
    run_unanchored_lse_temperature_sweep,
)
from fp_formats import (  # noqa: E402
    FP4_E2M1_LEVELS,
    FP8_E4M3_GRID,
    FP8_E5M2_GRID,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    quantize_fp8_e5m2,
    rademacher_wht_matrix,
)


def _find_lean_binary() -> str | None:
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.exists() and os.access(elan_lean, os.X_OK):
        return str(elan_lean)
    return shutil.which("lean")


def check_bit_exact_grids_and_wht() -> None:
    """Gate 1: Verify exact FP8/FP4 finite grids (0 round-trip mismatches) & WHT orthogonality."""
    assert len(FP8_E4M3_GRID) == 127, f"Expected 127 non-neg E4M3FN codes, got {len(FP8_E4M3_GRID)}"
    assert len(FP8_E5M2_GRID) == 124, f"Expected 124 non-neg E5M2 codes, got {len(FP8_E5M2_GRID)}"
    assert len(FP4_E2M1_LEVELS) == 8, f"Expected 8 non-neg FP4 E2M1 codes, got {len(FP4_E2M1_LEVELS)}"

    # Bit-exact round-trip parity across all positive & negative finite codes
    for name, grid, qfn in [
        ("FP8-E4M3FN", FP8_E4M3_GRID, quantize_fp8_e4m3),
        ("FP8-E5M2", FP8_E5M2_GRID, quantize_fp8_e5m2),
        ("FP4-E2M1", FP4_E2M1_LEVELS, quantize_fp4_e2m1),
    ]:
        full_grid = np.concatenate([-grid[1:][::-1], grid])
        rt = qfn(full_grid, stochastic=False)
        mismatches = int(np.sum(rt != full_grid))
        assert mismatches == 0, f"{name} round-trip mismatches: {mismatches}"

    # Orthogonal WHT matrix check
    H = rademacher_wht_matrix(64, seed=42)
    ortho_err = float(np.max(np.abs(H.T @ H - np.eye(64))))
    assert ortho_err < 1e-13, f"WHT orthogonality error too high: {ortho_err}"
    print(f"[PASS] Gate 1: Bit-exact FP8/FP4 finite grids (0 mismatches) & WHT ortho_err={ortho_err:.2e}")


def check_fp64_tiling_parity() -> None:
    """Gate 2: Verify exact FP64 block-tiled FlashAttention backward matches dense FP64 (<1e-13)."""
    m = run_exact_tiling_parity(seq_len=256, d=64, seed=100)
    assert m["dQ_rel_l2"] < 1e-13, f"dQ parity failed: {m['dQ_rel_l2']}"
    assert m["dK_rel_l2"] < 1e-13, f"dK parity failed: {m['dK_rel_l2']}"
    assert m["dV_rel_l2"] < 1e-13, f"dV parity failed: {m['dV_rel_l2']}"
    print(
        f"[PASS] Gate 2: FP64 tiled FlashAttention bwd exact parity "
        f"(mean_rel_l2={m['mean_rel_l2']:.2e} < 1e-13)"
    )


def check_long_context_lse_guard() -> None:
    """Gate 3: Verify LSE-Guard-AttnBwd beats Naive E4M3 and Split FP8 across L=1K..64K (±12sigma)."""
    rows = run_long_context_sweep(lengths=[1024, 4096, 16384, 65536], sink_sigma=12.0, seed=200)
    for r in rows:
        L = r["L"]
        naive_l2 = r["naive_e4m3"]["mean_rel_l2"]
        split_l2 = r["split_fp8"]["mean_rel_l2"]
        guard_l2 = r["lse_guard"]["mean_rel_l2"]
        guard_p_uf = r["lse_guard"]["p_uf"]
        split_p_uf = r["split_fp8"]["p_uf"]

        assert guard_l2 < 0.08, f"L={L}: LSE-Guard mean_rel_l2 too high ({guard_l2:.4f})"
        assert guard_l2 < naive_l2 * 0.35, f"L={L}: LSE-Guard ({guard_l2:.4f}) did not beat Naive ({naive_l2:.4f}) by >2.8x"
        assert guard_l2 < split_l2 * 0.30, f"L={L}: LSE-Guard ({guard_l2:.4f}) did not beat Split ({split_l2:.4f}) by >3.3x"
        assert guard_p_uf < 0.01, f"L={L}: LSE-Guard P_uf too high ({guard_p_uf:.4f})"
        assert split_p_uf > 0.35, f"L={L}: Expected Split FP8 P_uf > 35%, got {split_p_uf*100:.1f}%"

    r64 = rows[-1]
    print(
        f"[PASS] Gate 3: Long-context L=1K..64K (±12sigma sink) — at L=64K, LSE-Guard mean_l2="
        f"{r64['lse_guard']['mean_rel_l2']:.4f} (P_uf={r64['lse_guard']['p_uf']*100:.2f}%) vs "
        f"Split FP8 {r64['split_fp8']['mean_rel_l2']:.4f} (P_uf={r64['split_fp8']['p_uf']*100:.1f}%) "
        f"and Naive E4M3 {r64['naive_e4m3']['mean_rel_l2']:.4f} (P_uf={r64['naive_e4m3']['p_uf']*100:.1f}%)"
    )


def check_graveyard_thresholds() -> None:
    """Gate 4: Verify all 4 [NOT PROMISING] graveyard pathways hit their exact breaks_at cliffs."""
    # Graveyard 1: E4M3 P/dP/dS underflow cliff at L > 512 and sink spikes
    g1 = run_e4m3_dp_underflow_cliff(seed=300)
    r_512 = [r for r in g1 if r["L"] == 512 and r["sink_sigma"] == 0.0][0]
    r_1024 = [r for r in g1 if r["L"] == 1024 and r["sink_sigma"] == 0.0][0]
    r_4096 = [r for r in g1 if r["L"] == 4096 and r["sink_sigma"] == 0.0][0]
    assert r_512["naive_p_uf"] > 0.35, f"Expected >35% E4M3 P_uf at L=512, got {r_512['naive_p_uf']}"
    assert r_1024["naive_p_uf"] > 0.65, f"Expected >65% E4M3 P_uf at L=1024, got {r_1024['naive_p_uf']}"
    assert r_4096["naive_p_uf"] > 0.95 and r_4096["naive_mean_rel_l2"] > 0.70
    assert r_4096["guard_p_uf"] == 0.0 and r_4096["guard_mean_rel_l2"] < 0.08
    print(
        f"[PASS] Gate 4a (Graveyard 1 — E4M3 underflow cliff): L=512->4096 Naive P_uf "
        f"{r_512['naive_p_uf']*100:.1f}%->{r_4096['naive_p_uf']*100:.1f}% "
        f"(l2={r_4096['naive_mean_rel_l2']:.4f}) vs LSE-Guard 0.00% (l2={r_4096['guard_mean_rel_l2']:.4f})"
    )

    # Graveyard 2: FP4 unrotated dQ divergence under ±9..16sigma outliers
    g2 = run_fp4_unrotated_dq_sweep(seed=400)
    r_12 = [r for r in g2 if r["sigma"] == 12.0][0]
    r_16 = [r for r in g2 if r["sigma"] == 16.0][0]
    assert r_12["fp4_unrot_dQ_l2"] > 0.55, f"Expected FP4 unrot dQ_l2 > 0.55 at 12sigma, got {r_12['fp4_unrot_dQ_l2']}"
    assert r_12["fp4_rot_dQ_l2"] < 0.22, f"Expected FP4 WHT+Guard dQ_l2 < 0.22 at 12sigma, got {r_12['fp4_rot_dQ_l2']}"
    assert r_12["fp8_guard_dQ_l2"] < 0.09
    assert r_16["fp4_unrot_dQ_l2"] > 0.50 and r_16["fp4_rot_dQ_l2"] < 0.20
    print(
        f"[PASS] Gate 4b (Graveyard 2 — FP4 unrotated dQ divergence): at 12sigma, "
        f"FP4-Unrot dQ_l2={r_12['fp4_unrot_dQ_l2']:.4f} vs FP4-WHT+Guard {r_12['fp4_rot_dQ_l2']:.4f} "
        f"vs FP8-Guard {r_12['fp8_guard_dQ_l2']:.4f}"
    )

    # Graveyard 3: Un-anchored LSE overflow at high logit temperature
    g3 = run_unanchored_lse_temperature_sweep(seed=500)
    r_e4m3_break = [r for r in g3 if r["temp_mult"] == 1.0][0]
    r_fp16_break = [r for r in g3 if r["temp_mult"] == 1.5][0]
    r_max = g3[-1]
    assert r_e4m3_break["e4m3_overflows"] > 0 and r_e4m3_break["e4m3_nans"] > 0
    assert r_fp16_break["fp16_overflows"] > 0 and r_fp16_break["fp16_nans"] > 0
    assert r_max["guard_overflows"] == 0 and r_max["guard_mean_rel_l2"] < 0.08
    print(
        f"[PASS] Gate 4c (Graveyard 3 — Un-anchored LSE overflow): E4M3 breaks at max_S="
        f"{r_e4m3_break['max_logit']:.2f} ({r_e4m3_break['e4m3_nans']} NaNs), FP16 breaks at "
        f"max_S={r_fp16_break['max_logit']:.2f} ({r_fp16_break['fp16_nans']} NaNs), "
        f"LSE-Guard 0 overflows at max_S={r_max['max_logit']:.2f}"
    )

    # Graveyard 4: Deterministic BF16 RTNE vs unbiased SR on dK/dV accumulators
    g4 = run_dk_dv_accumulator_sr_vs_rtne(seed=600)
    r_64k = g4[-1]
    assert r_64k["rtne_rel_l2"] > 0.50, f"Expected BF16-RTNE l2 > 0.50 at L=64K, got {r_64k['rtne_rel_l2']}"
    assert r_64k["sr_rel_l2"] < 0.06, f"Expected BF16-SR l2 < 0.06 at L=64K, got {r_64k['sr_rel_l2']}"
    assert r_64k["improvement_x"] > 10.0
    print(
        f"[PASS] Gate 4d (Graveyard 4 — BF16 RTNE accumulator swamping): at L=64K (1024 blocks), "
        f"RTNE l2={r_64k['rtne_rel_l2']:.4f} vs SR l2={r_64k['sr_rel_l2']:.4f} ({r_64k['improvement_x']:.1f}x gain)"
    )


def check_lean_proofs_and_schema() -> None:
    """Gate 5: Verify Lean 4 proofs (0 sorry, 0 axioms, 0 Mathlib) and canonical claim.json schema."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), "Missing proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")
    # Strip comments before checking for sorry / axiom
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("--")]
    code_body = "\n".join(code_lines)
    # Remove block comments /- ... -/
    while "/-" in code_body and "-/" in code_body:
        s_idx = code_body.index("/-")
        e_idx = code_body.index("-/", s_idx + 2) + 2
        code_body = code_body[:s_idx] + code_body[e_idx:]
    assert "import Mathlib" not in code_body, "Forbidden import Mathlib found in proofs.lean"
    assert "sorry" not in code_body, "Forbidden `sorry` found in proofs.lean"
    assert "\naxiom " not in ("\n" + code_body), "Forbidden custom `axiom` found in proofs.lean"
    theorem_count = code_body.count("theorem ")
    assert theorem_count >= 6, f"Expected >=6 theorems in proofs.lean, found {theorem_count}"

    lean_bin = _find_lean_binary()
    assert lean_bin is not None, "Lean 4 binary not found ($HOME/.elan/bin/lean or PATH)"
    proc = subprocess.run(
        [lean_bin, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    # Verify canonical claim.json v1 schema
    claim_path = LAB_DIR / "claim.json"
    assert claim_path.exists(), "Missing claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "fp8-fp4-attention-bwd-stability"
    assert len(claim["claims"]) >= 5
    not_promising = [c for c in claim["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3, f"Expected >=3 NOT_PROMISING claims, found {len(not_promising)}"

    print(
        f"[PASS] Gate 5: Lean 4 verified ({theorem_count} pure Init theorems, 0 sorry, 0 axioms) "
        f"& claim.json v1 valid ({len(claim['claims'])} claims, {len(not_promising)} NOT_PROMISING)"
    )


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying fp8-fp4-attention-bwd-stability (Wave 17) ===")
    check_bit_exact_grids_and_wht()
    check_fp64_tiling_parity()
    check_long_context_lse_guard()
    check_graveyard_thresholds()
    check_lean_proofs_and_schema()
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"Verification exceeded 20s CPU budget: {elapsed:.2f}s"
    print(f"=== ALL GATES PASSED in {elapsed:.2f}s (<20s CPU budget) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
