"""Fast deterministic Loop-1 + Loop-2 + Lean-4 verification script for mla-nsa-attention-lab."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from run_benchmarks import run_mla_parity_check
from src.adagroup_mla_nsa import (
    run_adagroup_collapse_falsification,
    run_multi_needle_adagroup_benchmark,
)
from src.fused_kernel_model import (
    B200_KERNEL_ARCH,
    H100_KERNEL_ARCH,
    model_fused_mla_nsa_kernel,
    verify_tiled_online_softmax_parity,
)
from src.mla import MLAAttention, MLAConfig, demonstrate_coupled_rope_absorption_failure
from src.niah_benchmark import (
    run_gqa_swa_nsa_niah,
    run_hybrid_mla_nsa_niah,
    run_multi_needle_subgroup_ablation,
)
from src.nsa import measure_ungrouped_hbm_penalty
from src.roofline import B200_SXM, H100_SXM5, ModelRooflineSpec, model_decode_roofline
from src.rope_bound_nsa import (
    dirichlet_rope_attenuation,
    run_rope_phase_cancellation_falsification,
    verify_upper_bound_exactness,
)


def verify_loop1() -> None:
    """Verify all Loop-1 exact parity, roofline, NIAH, and dead-end invariants."""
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

        assert abs(gqa.kv_bytes_per_tok_layer / mla_abs.kv_bytes_per_tok_layer - (4096.0 / 1152.0)) < 1e-9
        assert abs(gqa.attn_arithmetic_intensity - 8.0) < 1e-6
        assert abs(mla_abs.attn_arithmetic_intensity - 120.88888888888889) < 1e-6
        assert mla_naive.bottleneck == "compute-bound"
        assert mla_naive.attn_latency_us > 10.0 * gqa.attn_latency_us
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


def verify_loop2() -> None:
    """Verify all Loop-2 fused kernel, AdaGroup-MLA-NSA, RoPE-Bound-NSA, and falsification gates."""
    # 6. Tiled online-softmax absorbed MLA parity (BLOCK_M=64/128, BLOCK_N=64)
    for dt, tol in ((np.float64, 1e-13), (np.float32, 1e-5)):
        mla = MLAAttention(
            MLAConfig(d_model=128, n_heads=64, d_c=64, d_c_q=64, d_nope=16, d_rope=8, d_v=16),
            seed=7,
            dtype=dt,
        )
        for bm in (64, 128):
            p = verify_tiled_online_softmax_parity(mla, seq_len=512, block_m=bm, block_n=64)
            assert p["dense_output_max_abs_err"] < tol, (dt, bm, p)
            assert p["dense_lse_max_abs_err"] < tol, (dt, bm, p)
            assert p["sparse_latent_max_abs_err"] < tol, (dt, bm, p)

    # 7. Hopper/Blackwell 168-reg cliff & 128K-1M fusion sweep
    for arch in (H100_KERNEL_ARCH, B200_KERNEL_ARCH):
        for L in (131072, 1048576):
            fused = model_fused_mla_nsa_kernel("Fused-MLA-NSA-AdaGroup", arch, seq_len=L, batch_size=8)
            naive = model_fused_mla_nsa_kernel("Naive-3Branch-SingleKernel", arch, seq_len=L, batch_size=8)
            assert fused.regs_per_thread < 168.0 and fused.fits_smem and fused.register_spill_bytes_per_thread == 0
            assert fused.speedup_vs_gqa8 > 35.0
            assert naive.exceeds_168_cliff and naive.exceeds_255_hw_limit and not naive.fits_smem
            assert naive.attn_latency_us > 5.0 * fused.attn_latency_us

    # 8. Novel Method 1: AdaGroup-MLA-NSA (4, 8, 16 needles) + G > G* falsification
    mn = run_multi_needle_adagroup_benchmark(seq_len=8192, n_heads=64, needle_counts=(4, 8, 16))
    for n_needles in (4, 8, 16):
        ada = mn[n_needles]["AdaGroup-MLA-NSA"]
        assert ada["recall"] == 1.0, (n_needles, ada)
        assert ada["unique_hbm_blocks"] == float(n_needles + 1), (n_needles, ada)
        for fk in ("Fixed-4G", "Fixed-8G", "Fixed-16G"):
            assert mn[n_needles][fk]["unique_hbm_blocks_for_100_recall"] > ada["unique_hbm_blocks"]
            assert mn[n_needles][fk]["hbm_reduction_by_adagroup_pct"] > 20.0

    col = run_adagroup_collapse_falsification()
    assert col["unclamped_raw_groups"] > col["hbm_ceiling_g_star"]
    by_g = {int(r["G"]): r for r in col["sweep"]}
    assert by_g[64]["hbm_amplification_vs_1g"] > 40.0
    assert by_g[64]["wgmma_m16_efficiency"] < 0.10

    # 9. Novel Method 2: RoPE-Bound-NSA + B >= 64 phase-cancellation falsification
    ub = verify_upper_bound_exactness(block_size=64, n_bands=8)
    assert ub["n_violations"] == 0.0 and ub["max_violation"] <= 1e-12
    assert ub["metadata_overhead_pct_vs_mla"] < 0.05

    dir64 = dirichlet_rope_attenuation(64, d_rope=64)
    assert dir64["highest_freq_cancellation_pct"] > 98.0

    rows = run_rope_phase_cancellation_falsification(seq_len=8192, block_sizes=(16, 32, 64, 128, 256))
    by_b = {int(r["block_size"]): r for r in rows}
    assert by_b[64]["mean_pool_recall"] < 0.75
    assert by_b[128]["mean_pool_recall"] <= 0.50
    for b in (16, 32, 64, 128, 256):
        assert by_b[b]["rope_bound_recall"] == 1.0
        assert by_b[b]["rope_bound_fn_rate"] == 0.0
        assert by_b[b]["upper_bound_violations"] == 0.0


def verify_lean_proofs() -> bool:
    """Machine-check proofs.lean with Lean 4 (if on PATH), enforcing zero sorry / zero custom axioms."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src_text = proofs_path.read_text(encoding="utf-8")
    # Strip block and line comments before checking for sorry / axiom
    no_block = re.sub(r"/-.*?-/", "", src_text, flags=re.DOTALL)
    no_comments = re.sub(r"--.*", "", no_block)
    assert not re.search(r"\bsorry\b", no_comments), "proofs.lean must not contain sorry"
    assert not re.search(r"\baxiom\b", no_comments), "proofs.lean must not declare custom axioms"

    lean_bin = shutil.which("lean")
    if lean_bin is None:
        return False
    res = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean verification failed:\n{res.stdout}\n{res.stderr}"
    return True


def verify_all() -> None:
    t0 = time.perf_counter()
    verify_loop1()
    verify_loop2()
    lean_checked = verify_lean_proofs()
    elapsed = time.perf_counter() - t0
    assert elapsed < 25.0, f"Verification took too long: {elapsed:.2f}s"
    lean_note = " + Lean 4 proofs.lean PASS" if lean_checked else " (lean not on PATH)"
    print(f"ALL LOOP-1 + LOOP-2 VERIFICATION CHECKS PASSED{lean_note} in {elapsed:.2f}s.")


if __name__ == "__main__":
    verify_all()
    sys.exit(0)
