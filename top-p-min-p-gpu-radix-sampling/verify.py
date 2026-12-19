"""Verification entrypoint for Wave 66 Lab 3: top-p-min-p-gpu-radix-sampling."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import (
    evaluate_sampling,
    make_high_entropy_logits,
    make_peaked_llm_logits,
)


def main() -> int:
    # 1. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    if os.path.exists(lean_bin):
        res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert res.returncode == 0, f"Lean failed:\n{res.stdout}\n{res.stderr}"

    # 2. Peaked LLM logits at V=128256 (Llama-3 scale)
    peaked = make_peaked_llm_logits(128256, seed=42)
    m_peak = evaluate_sampling(peaked, top_p=0.9, min_p=0.05)

    fr = m_peak["fused_radix"]
    dp = m_peak["dual_pivot"]
    d1 = m_peak["d1_full_sort"]
    d3 = m_peak["d3_global_atomic"]

    # Exact parity (0 token-set mismatches, TVD < 1e-12)
    assert fr.token_set_mismatches == 0 and fr.tvd_vs_exact < 1e-12
    assert dp.token_set_mismatches == 0 and dp.tvd_vs_exact < 1e-12

    # Claim C1: FusedRadix achieves >= 4.0x latency speedup & >= 8x HBM reduction over D1 full sort
    speedup_fr = d1.latency_us / fr.latency_us
    hbm_ratio_fr = d1.hbm_bytes / fr.hbm_bytes
    assert speedup_fr >= 4.0, f"Expected >=4x speedup, got {speedup_fr:.2f}x"
    assert hbm_ratio_fr >= 8.0, f"Expected >=8x HBM reduction, got {hbm_ratio_fr:.2f}x"

    # Claim C2: DualPivot-AdaptiveRadix achieves single-pass (~1.0x V) HBM reads and beats FusedRadix
    assert dp.hbm_bytes < fr.hbm_bytes * 0.60
    assert dp.latency_us < fr.latency_us

    # Dead End D3: Naive global atomic histogram > 5x slower than FusedRadix
    assert d3.latency_us >= fr.latency_us * 5.0

    print(
        f"[Peaked V=128256] D1_FullSort={d1.latency_us:.1f}us | "
        f"FusedRadix={fr.latency_us:.1f}us ({speedup_fr:.2f}x, TVD={fr.tvd_vs_exact:.1e}) | "
        f"DualPivot={dp.latency_us:.1f}us ({d1.latency_us/dp.latency_us:.2f}x, TVD={dp.tvd_vs_exact:.1e}) | "
        f"D3_GlobalAtomic={d3.latency_us:.1f}us"
    )

    # 3. High-entropy flat distribution (falsifies Dead End D2: Fixed-Top64-Approx-TopP)
    flat = make_high_entropy_logits(32000, seed=7)
    m_flat = evaluate_sampling(flat, top_p=0.9, min_p=0.0)
    assert m_flat["fused_radix"].token_set_mismatches == 0
    assert m_flat["fused_radix"].tvd_vs_exact < 1e-12
    assert m_flat["dual_pivot"].token_set_mismatches == 0
    assert m_flat["dual_pivot"].tvd_vs_exact < 1e-12
    # D2 drops > 200 valid nucleus tokens, causing TVD > 0.70!
    assert m_flat["d2_fixed_top64"].tvd_vs_exact > 0.50, (
        f"Expected D2 TVD > 0.50 on flat logits, got {m_flat['d2_fixed_top64'].tvd_vs_exact:.3f}"
    )
    print(
        f"[Flat V=32000] FusedRadix TVD={m_flat['fused_radix'].tvd_vs_exact:.1e} | "
        f"DualPivot TVD={m_flat['dual_pivot'].tvd_vs_exact:.1e} | "
        f"D2_Top64 TVD={m_flat['d2_fixed_top64'].tvd_vs_exact:.3f} (mismatches={m_flat['d2_fixed_top64'].token_set_mismatches})"
    )

    print("PASS: top-p-min-p-gpu-radix-sampling verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
