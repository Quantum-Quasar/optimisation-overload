"""Loop-2 pytest verification suite: Fused Online-Softmax, AdaGroup-MLA-NSA, RoPE-Bound-NSA, and Adversarial Falsifications."""

from __future__ import annotations

import numpy as np
import pytest

from src.adagroup_mla_nsa import (
    AdaGroupConfig,
    AdaGroupMLANSAAttention,
    run_adagroup_collapse_falsification,
    run_multi_needle_adagroup_benchmark,
)
from src.fused_kernel_model import (
    B200_KERNEL_ARCH,
    H100_KERNEL_ARCH,
    model_fused_mla_nsa_kernel,
    run_long_context_fusion_sweep,
    verify_tiled_online_softmax_parity,
)
from src.mla import MLAAttention, MLAConfig
from src.rope_bound_nsa import (
    dirichlet_rope_attenuation,
    run_rope_phase_cancellation_falsification,
    verify_upper_bound_exactness,
)


@pytest.mark.parametrize("block_m", [64, 128])
def test_tiled_online_softmax_mla_exact_parity(block_m):
    """Tiled online-softmax absorbed MLA must match un-tiled reference within <1e-13 (fp64) and <1e-5 (fp32)."""
    mla64 = MLAAttention(
        MLAConfig(d_model=128, n_heads=64, d_c=64, d_c_q=64, d_nope=16, d_rope=8, d_v=16),
        seed=7,
        dtype=np.float64,
    )
    p64 = verify_tiled_online_softmax_parity(mla64, seq_len=512, block_m=block_m, block_n=64)
    assert p64["dense_output_max_abs_err"] < 1e-13
    assert p64["dense_lse_max_abs_err"] < 1e-13
    assert p64["sparse_latent_max_abs_err"] < 1e-13

    mla32 = MLAAttention(
        MLAConfig(d_model=128, n_heads=64, d_c=64, d_c_q=64, d_nope=16, d_rope=8, d_v=16),
        seed=7,
        dtype=np.float32,
    )
    p32 = verify_tiled_online_softmax_parity(mla32, seq_len=512, block_m=block_m, block_n=64)
    assert p32["dense_output_max_abs_err"] < 1e-5
    assert p32["dense_lse_max_abs_err"] < 1e-5
    assert p32["sparse_latent_max_abs_err"] < 1e-5


@pytest.mark.parametrize("arch", [H100_KERNEL_ARCH, B200_KERNEL_ARCH])
def test_hopper_blackwell_168_reg_cliff_and_1m_fusion_sweep(arch):
    """2-Stage fused MLA+NSA stays below 168-reg cliff & 228KB SMEM; Naive 3-branch spills >255 regs."""
    for L in (131072, 1048576):
        fused = model_fused_mla_nsa_kernel("Fused-MLA-NSA-AdaGroup", arch, seq_len=L, batch_size=8)
        naive = model_fused_mla_nsa_kernel("Naive-3Branch-SingleKernel", arch, seq_len=L, batch_size=8)

        assert fused.regs_per_thread < 168.0
        assert not fused.exceeds_168_cliff
        assert fused.register_spill_bytes_per_thread == 0
        assert fused.fits_smem
        assert fused.verdict == "PROMISING"
        assert fused.speedup_vs_gqa8 > 35.0

        assert naive.exceeds_168_cliff
        assert naive.exceeds_255_hw_limit
        assert naive.register_spill_bytes_per_thread > 0
        assert not naive.fits_smem
        assert naive.verdict == "NOT_PROMISING"
        assert naive.attn_latency_us > 5.0 * fused.attn_latency_us

    sweep = run_long_context_fusion_sweep()
    assert len(sweep) == 24  # 2 GPUs x 4 context lengths (128K..1M) x 3 kernels


def test_adagroup_multi_needle_beats_fixed_subgroups():
    """AdaGroup-MLA-NSA hits 1.00 recall on 4, 8, and 16 needles at strictly lower HBM block reads than Fixed-4G/8G/16G."""
    res = run_multi_needle_adagroup_benchmark(seq_len=8192, n_heads=64, needle_counts=(4, 8, 16))
    for n_needles in (4, 8, 16):
        ada = res[n_needles]["AdaGroup-MLA-NSA"]
        assert ada["recall"] == 1.0
        assert ada["unique_hbm_blocks"] == float(n_needles + 1)

        for fixed_name in ("Fixed-4G", "Fixed-8G", "Fixed-16G"):
            fixed = res[n_needles][fixed_name]
            assert fixed["unique_hbm_blocks_for_100_recall"] > ada["unique_hbm_blocks"]
            assert fixed["hbm_reduction_by_adagroup_pct"] > 20.0

    # End-to-end AdaGroupMLANSAAttention decode step sanity check
    mla_cfg = MLAConfig(d_model=64, n_heads=16, d_c=32, d_c_q=32, d_nope=8, d_rope=8, d_v=8)
    ada_layer = AdaGroupMLANSAAttention(AdaGroupConfig(mla=mla_cfg, total_unique_hbm_budget=6))
    rng = np.random.default_rng(99)
    c_kv = rng.standard_normal((512, 32))
    k_r = rng.standard_normal((512, 8))
    h_q = rng.standard_normal((64,))
    out = ada_layer.decode_step(h_q, 511, c_kv, k_r)
    assert out["output"].shape == (64,)
    assert out["unique_blocks_loaded"] <= 6


def test_adagroup_collapse_falsification_above_g_star():
    """Unclamped AdaGroup on isotropic queries collapses toward H=64 HBM blowup and 6.25% WGMMA efficiency."""
    col = run_adagroup_collapse_falsification()
    assert col["unclamped_raw_groups"] > col["hbm_ceiling_g_star"]
    by_g = {int(r["G"]): r for r in col["sweep"]}
    assert by_g[4]["wgmma_m16_efficiency"] == 1.0
    assert by_g[8]["wgmma_m16_efficiency"] == 0.5
    assert by_g[64]["wgmma_m16_efficiency"] == pytest.approx(1.0 / 16.0)
    assert by_g[64]["hbm_amplification_vs_1g"] > 40.0


def test_rope_bound_exact_upper_bound_and_phase_cancellation():
    """RoPE-Bound-NSA has 0 upper-bound violations, <0.05% metadata at B=64, and 1.00 recall across B=16..256."""
    ub = verify_upper_bound_exactness(block_size=64, n_bands=8)
    assert ub["n_violations"] == 0.0
    assert ub["max_violation"] <= 1e-12
    assert ub["metadata_overhead_pct_vs_mla"] < 0.05

    dir64 = dirichlet_rope_attenuation(64, d_rope=64)
    assert dir64["highest_freq_cancellation_pct"] > 98.0

    rows = run_rope_phase_cancellation_falsification(seq_len=8192, block_sizes=(16, 32, 64, 128, 256))
    by_b = {int(r["block_size"]): r for r in rows}
    # MeanPool breaks at B >= 64 due to RoPE phase cancellation
    assert by_b[64]["mean_pool_recall"] < 0.75
    assert by_b[128]["mean_pool_recall"] <= 0.50
    # RoPE-Bound-NSA achieves 1.00 recall and 0 violations across all block sizes
    for b in (16, 32, 64, 128, 256):
        assert by_b[b]["rope_bound_recall"] == 1.0
        assert by_b[b]["rope_bound_fn_rate"] == 0.0
        assert by_b[b]["upper_bound_violations"] == 0.0
