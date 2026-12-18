"""Unit and numerical-parity test suite for million-token-prefill-chunk-cp."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from exact_chunk_cp_attn import (
    reference_causal_prefill_with_prefix,
    contiguous_chunk_cp_attention,
    static_global_zigzag_prefix_attention,
    prefix_aware_zigzag_chunk_cp_attention,
    hier2d_prefix_zigzag_chunk_cp_attention,
)
from b200_roofline_sim import (
    B200ClusterSpec,
    ModelSpec,
    analytical_overlap_thresholds,
    exact_causal_work_contiguous,
    exact_causal_work_prefix_zigzag,
    exact_causal_work_static_global_zigzag,
    simulate_method,
)


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.75])
@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-13), (np.float32, 1e-6)])
def test_exact_distributed_attention_parity(rho: float, dtype, tol: float) -> None:
    rng = np.random.default_rng(123)
    seq_len, h_q, h_kv, d = 128, 8, 4, 16
    prefix_len = int(seq_len * rho)
    u_len = seq_len - prefix_len
    chunk_size = 32 if u_len >= 32 else u_len

    q_full = rng.standard_normal((seq_len, h_q, d)).astype(dtype)
    k_full = rng.standard_normal((seq_len, h_kv, d)).astype(dtype)
    v_full = rng.standard_normal((seq_len, h_kv, d)).astype(dtype)
    q_suffix = q_full[prefix_len:]
    ref = reference_causal_prefill_with_prefix(q_suffix, k_full, v_full, prefix_len)

    for res in [
        contiguous_chunk_cp_attention(q_suffix, k_full, v_full, prefix_len, cp=4, chunk_size=chunk_size),
        static_global_zigzag_prefix_attention(q_suffix, k_full, v_full, prefix_len, cp=4),
        prefix_aware_zigzag_chunk_cp_attention(q_suffix, k_full, v_full, prefix_len, cp=4, chunk_size=chunk_size),
        hier2d_prefix_zigzag_chunk_cp_attention(q_suffix, k_full, v_full, prefix_len, cp_u=2, cp_r=2, chunk_size=chunk_size, ring_direction="pass_kv"),
        hier2d_prefix_zigzag_chunk_cp_attention(q_suffix, k_full, v_full, prefix_len, cp_u=2, cp_r=2, chunk_size=chunk_size, ring_direction="pass_q"),
        hier2d_prefix_zigzag_chunk_cp_attention(q_suffix, k_full, v_full, prefix_len, cp_u=2, cp_r=2, chunk_size=chunk_size, ring_direction="adaptive"),
    ]:
        err = float(np.max(np.abs(res.output - ref)))
        assert err < tol, f"{res.mode} failed parity at rho={rho}, dtype={dtype}: {err}"


def test_prefix_aware_zigzag_exact_work_invariance() -> None:
    for prefix_m in (0, 65_536, 524_288, 3_145_728):
        for cp in (4, 8, 16, 32, 64):
            works = exact_causal_work_prefix_zigzag(prefix_m, 32_768, cp)
            assert len(set(works)) == 1, f"Non-uniform work across ranks: {works}"
            expected_total = 32_768 * prefix_m + 32_768 * 32_769 // 2
            assert sum(works) == expected_total


def test_contiguous_straggler_exact_formula() -> None:
    for cp in (8, 16, 32, 64):
        works = exact_causal_work_contiguous(0, 1_048_576, cp)
        imb = max(works) / (sum(works) / cp)
        assert abs(imb - (2.0 - 1.0 / cp)) < 1e-4


def test_static_global_zigzag_prefix_symmetry_breaking() -> None:
    # At rho=75% and CP=8, half the ranks (4 of 8) must have zero uncached work!
    works_75 = exact_causal_work_static_global_zigzag(1_048_576, 786_432, 8)
    assert sum(w == 0 for w in works_75) == 4
    imb_75 = max(works_75) / (sum(works_75) / 8)
    assert 2.20 < imb_75 < 2.29

    # At rho=80% and CP=32, imbalance approaches 1 / (1 - 0.64) = 2.778x
    works_80 = exact_causal_work_static_global_zigzag(2_097_152, int(2_097_152 * 0.8), 32)
    imb_80 = max(works_80) / (sum(works_80) / 32)
    assert 2.70 < imb_80 < 2.80


def test_ulysses_gqa8_replication_oom_vs_hier2d() -> None:
    hw, model = B200ClusterSpec(), ModelSpec()
    u64 = simulate_method("Pure-Ulysses-GQA8", 4_194_304, 0.5, 64, 32_768, hw, model)
    h64 = simulate_method("Hier2D-PrefixZigZag-ChunkCP", 4_194_304, 0.5, 64, 32_768, hw, model)
    assert u64.oom is True
    assert h64.oom is False
    # Exact 8x KV memory savings at CP=64 for GQA-8
    assert abs(u64.kv_hbm_gb_per_gpu / h64.kv_hbm_gb_per_gpu - 8.0) < 1e-6


def test_tiny_chunk_alpha_latency_and_adaptive_pass_q() -> None:
    hw, model = B200ClusterSpec(), ModelSpec()
    t = analytical_overlap_thresholds(hw, model)
    assert abs(t["q_star_ib_pass_kv"] / t["q_star_nvl_pass_kv"] - 18.0) < 1e-6  # 900 / 50 = 18x

    r512 = simulate_method("PrefixAware-ZigZag-ChunkCP", 1_048_576, 0.5, 32, 512, hw, model)
    r256 = simulate_method("PrefixAware-ZigZag-ChunkCP", 1_048_576, 0.5, 32, 256, hw, model)
    # Halving chunk size doubles alpha-latency exactly
    assert abs(r256.alpha_latency_s / r512.alpha_latency_s - 2.0) < 1e-6

    # Adaptive Pass-Q strictly beats static Pass-KV when P / C > 8.125
    r_static = simulate_method("Hier2D-PrefixZigZag-PassKV", 1_048_576, 0.5, 32, 2048, hw, model)
    r_adapt = simulate_method("Hier2D-PrefixZigZag-ChunkCP", 1_048_576, 0.5, 32, 2048, hw, model)
    assert r_adapt.ttft_s < r_static.ttft_s / 5.0
    assert r_adapt.ring_mode == "adaptive(pass_q)"
