"""Fast deterministic verification script for mla-nsa-attention-lab."""

from __future__ import annotations

import sys
import time
import numpy as np

from run_benchmarks import run_mla_parity_check
from src.mla import demonstrate_coupled_rope_absorption_failure
from src.niah_benchmark import (
    run_gqa_swa_nsa_niah,
    run_hybrid_mla_nsa_niah,
    run_multi_needle_subgroup_ablation,
)
from src.nsa import measure_ungrouped_hbm_penalty
from src.roofline import B200_SXM, H100_SXM5, ModelRooflineSpec, model_decode_roofline


def verify_all() -> None:
    t0 = time.perf_counter()
    spec = ModelRooflineSpec()

    # 1. Exact MLA matrix absorption parity
    parity = run_mla_parity_check()
    assert parity["fp64_logit_max_abs_err"] < 1e-12, parity
    assert parity["fp64_output_max_abs_err"] < 1e-12, parity
    assert parity["fp64_factored_vo_max_abs_err"] < 1e-12, parity
    assert parity["fp32_logit_max_abs_err"] < 1e-5, parity
    assert parity["fp32_output_max_abs_err"] < 1e-5, parity
    assert parity["hybrid_full_coverage_max_abs_err"] < 1e-12, parity

    # 2. Coupled RoPE dead end
    coupled = demonstrate_coupled_rope_absorption_failure()
    assert coupled["attempt_a_max_abs_logit_err"] > 1.0, coupled
    assert coupled["attempt_b_max_abs_logit_err"] > 1.0, coupled
    assert coupled["commutator_rel_frobenius_err"] > 0.5, coupled

    # 3. Ungrouped GQA-NSA dead end
    ungrouped = measure_ungrouped_hbm_penalty()
    rho_03 = [r for r in ungrouped if abs(r["head_correlation_rho"] - 0.3) < 1e-6][0]
    assert rho_03["hbm_load_amplification"] > 4.5, rho_03

    # 4. Roofline invariants (H100 & B200 at L=128K, B=8)
    for gpu in (H100_SXM5, B200_SXM):
        gqa = model_decode_roofline("GQA-8", gpu, 131072, 8, spec)
        mla_abs = model_decode_roofline("MLA-Absorbed", gpu, 131072, 8, spec)
        mla_naive = model_decode_roofline("MLA-Naive-Materialized", gpu, 131072, 8, spec)
        nsa = model_decode_roofline("NSA-GQA8", gpu, 131072, 8, spec)
        hyb = model_decode_roofline("Hybrid-MLA-NSA-1G", gpu, 131072, 8, spec)

        # KV compression: MLA = 1152 B/tok vs GQA-8 = 4096 B/tok (3.56x)
        assert abs(gqa.kv_bytes_per_tok_layer / mla_abs.kv_bytes_per_tok_layer - (4096.0 / 1152.0)) < 1e-9
        # AI shift: MLA-Absorbed (120.89) vs GQA-8 (8.0) -> 15.11x higher AI
        assert abs(gqa.attn_arithmetic_intensity - 8.0) < 1e-6
        assert abs(mla_abs.attn_arithmetic_intensity - 120.88888888888889) < 1e-6
        # Naive MLA inversion: compute-bound and >10x slower than GQA-8!
        assert mla_naive.bottleneck == "compute-bound"
        assert mla_naive.attn_latency_us > 10.0 * gqa.attn_latency_us
        # Hybrid MLA+NSA dominates both GQA-8 (>45x attn speedup at 128K) and dense MLA (>13x)
        assert (gqa.attn_latency_us / hyb.attn_latency_us) > 45.0
        assert (mla_abs.attn_latency_us / hyb.attn_latency_us) > 13.0
        assert (gqa.attn_latency_us / nsa.attn_latency_us) > 13.0

    # 5. Long-context NIAH & attention-mass capture
    niah_gqa = run_gqa_swa_nsa_niah(seq_len=4096)
    assert niah_gqa["SWA-512"].needle_recall == 0.0
    assert niah_gqa["SWA-512"].needle_attn_mass == 0.0
    assert niah_gqa["NSA-SalientPool"].needle_recall == 1.0
    assert niah_gqa["NSA-SalientPool"].output_cosine_vs_dense > 0.99

    niah_hyb = run_hybrid_mla_nsa_niah(seq_len=4096)
    assert niah_hyb["Hybrid-MLA-NSA-1G"].needle_recall == 1.0
    assert niah_hyb["Hybrid-MLA-NSA-1G"].output_cosine_vs_dense > 0.95

    multi = run_multi_needle_subgroup_ablation(seq_len=4096)
    assert multi["recall_1group"] <= 0.50
    assert multi["recall_4group"] == 1.0

    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"Verification took too long: {elapsed:.2f}s"
    print(f"ALL VERIFICATION CHECKS PASSED in {elapsed:.2f}s.")


if __name__ == "__main__":
    verify_all()
    sys.exit(0)
