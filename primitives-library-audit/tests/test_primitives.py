"""Unit and exact numerical-parity tests for `primitives-library-audit/`."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from core_primitives import (
    TRANSPOSABLE_24_PATTERNS_U8,
    adastage_ring_depth,
    dp_cuda_graph_buckets,
    dp_cuda_graph_buckets_reference,
    ettr_exact,
    exact_t24_mask,
    fsdp_pipeline_makespan,
    fwht_block,
    gram_corrected_int8_envelope_bound,
    gram_corrected_int8_envelope_build,
    kkt_error_budget_allocate,
    lambert_w0,
    lambert_w0_ettr,
    log_sinkhorn,
    opt_bucket_fsdp,
    pack_24_metadata,
    tiergate_kv_threshold,
    unpack_24_metadata,
)
from extract_primitives import CATEGORIES, extract_all_primitives


def _hadamard_matrix(n: int) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


def test_1_fwht_block_involution_parseval_and_matrix_parity() -> None:
    rng = np.random.default_rng(42)
    for b in (2, 4, 8, 16, 32, 64):
        x = rng.standard_normal((7, 2 * b))
        y = fwht_block(x, block_size=b, normalized=True)
        z = fwht_block(y, block_size=b, normalized=True)
        assert np.max(np.abs(z - x)) <= 1e-13
        assert np.max(np.abs(np.sum(y * y, axis=-1) - np.sum(x * x, axis=-1))) <= 1e-12
        H = _hadamard_matrix(b)
        ref = np.concatenate([x[:, :b] @ H.T, x[:, b:] @ H.T], axis=-1)
        assert np.max(np.abs(y - ref)) <= 1e-13


def test_2_log_sinkhorn_stability_and_dual_order_equivalence() -> None:
    rng = np.random.default_rng(7)
    S = rng.standard_normal((64, 16)) * 2.5
    for eps in (0.1, 0.01, 1e-3, 1e-4):
        res = log_sinkhorn(S, eps=eps, num_iters=40)
        assert not res.has_nan
        assert np.all(np.isfinite(res.plan))
        assert np.max(np.abs(res.plan.sum(axis=1) - 1.0 / 64.0)) <= 1e-13
        biased = S + res.dual_bias[None, :]
        for k in (1, 2, 4):
            top_lp = np.argsort(-res.log_plan, axis=1, kind="mergesort")[:, :k]
            top_b = np.argsort(-biased, axis=1, kind="mergesort")[:, :k]
            assert np.array_equal(top_lp, top_b)


def test_3_lambert_w0_and_ettr_optimality() -> None:
    for z in (-math.exp(-1.0), -0.36, -0.2, -0.01, 0.0, 0.5, 2.0, 20.0, 100.0):
        w = lambert_w0(z)
        assert abs(w * math.exp(w) - z) <= 1e-13 * max(1.0, abs(z))

    for delta_s, lam, R in [(30.0, 1e-4, 120.0), (120.0, 5e-4, 300.0), (5.0, 1e-5, 20.0)]:
        res = lambert_w0_ettr(delta_s, lam, recovery_s=R)
        h = res.tau_star_s * 1e-6
        f_plus = ettr_exact(res.tau_star_s + h, delta_s, R, lam)
        f_minus = ettr_exact(res.tau_star_s - h, delta_s, R, lam)
        deriv = (f_plus - f_minus) / (2.0 * h)
        assert abs(deriv) <= 1e-11
        assert res.ettr_star >= f_plus - 1e-15
        assert res.ettr_star >= f_minus - 1e-15
        assert res.ettr_star >= res.ettr_young - 1e-15


def test_4_exact_t24_mask_90_patterns_and_pack_roundtrip() -> None:
    assert TRANSPOSABLE_24_PATTERNS_U8.shape == (90, 16)
    assert len({tuple(r.tolist()) for r in TRANSPOSABLE_24_PATTERNS_U8}) == 90
    mats = TRANSPOSABLE_24_PATTERNS_U8.reshape(90, 4, 4)
    assert np.all(mats.sum(axis=2) == 2)
    assert np.all(mats.sum(axis=1) == 2)

    rng = np.random.default_rng(123)
    W = rng.standard_normal((16, 24))
    mask = exact_t24_mask(W)
    blocks = mask.reshape(4, 4, 6, 4).transpose(0, 2, 1, 3)
    assert np.all(blocks.sum(axis=3) == 2)
    assert np.all(blocks.sum(axis=2) == 2)

    for i in range(4):
        for j in range(6):
            blk = W[4 * i : 4 * i + 4, 4 * j : 4 * j + 4]
            chosen_energy = float(np.sum((blk * blk) * mask[4 * i : 4 * i + 4, 4 * j : 4 * j + 4]))
            bf_energy = max(float(np.sum((blk * blk) * p.reshape(4, 4))) for p in TRANSPOSABLE_24_PATTERNS_U8)
            assert abs(chosen_energy - bf_energy) <= 1e-14

    W16 = W.astype(np.float16)
    vals, meta = pack_24_metadata(W16, mask)
    assert vals.shape == (16, 12)
    assert meta.shape == (16, 3)
    recon = unpack_24_metadata(vals, meta, orig_n=24)
    assert np.array_equal(recon, W16 * mask.astype(np.float16))


def test_5_dp_cuda_graph_buckets_matches_reference_dp() -> None:
    rng = np.random.default_rng(99)
    x = np.arange(1, 129, dtype=np.int64)
    p = np.exp(-0.5 * ((np.log(x) - math.log(24.0)) / 0.8) ** 2) / x
    p += 0.2 * rng.uniform(0.0, 1.0, size=len(x)) * p.mean()
    p /= p.sum()

    for K in (1, 2, 4, 8, 16):
        fast = dp_cuda_graph_buckets(x, p, K)
        ref = dp_cuda_graph_buckets_reference(x, p, K)
        assert abs(fast.expected_waste - ref.expected_waste) <= 1e-12
        assert fast.buckets[-1] == 128
        assert len(fast.buckets) == K
        assert fast.buckets == sorted(fast.buckets)


def test_6_gram_corrected_int8_envelope_zero_violations() -> None:
    rng = np.random.default_rng(2026)
    center = rng.standard_normal(64)
    center /= np.linalg.norm(center)
    B_std = center[None, :] + 0.25 * rng.standard_normal((64, 64))
    B_std /= np.linalg.norm(B_std, axis=1, keepdims=True)
    B_dup = np.tile(center, (16, 1))
    B_zero = np.zeros((16, 64), dtype=np.float64)

    queries = rng.standard_normal((256, 64))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    adv_queries = np.vstack([queries, 3.5 * queries[:32], -2.0 * B_std[:16]])

    for use_gersh in (False, True):
        env = gram_corrected_int8_envelope_build(B_std, rank=4, use_gershgorin=use_gersh)
        assert env.rank == 4
        ub = gram_corrected_int8_envelope_bound(env, adv_queries)
        exact_max = np.max(adv_queries @ B_std.T, axis=1)
        assert np.all(ub >= exact_max)

    # Identical vectors -> rank-1 INT8 quantization-residual subspace, 0 violations
    env_dup = gram_corrected_int8_envelope_build(B_dup, rank=4)
    assert env_dup.rank == 1
    assert np.all(gram_corrected_int8_envelope_bound(env_dup, adv_queries) >= np.max(adv_queries @ B_dup.T, axis=1))

    # Zero-residual block -> rank-0 INT8 ball fallback, 0 violations
    env_zero = gram_corrected_int8_envelope_build(B_zero, rank=4)
    assert env_zero.rank == 0 and env_zero.gamma_b == 0.0
    assert np.all(gram_corrected_int8_envelope_bound(env_zero, adv_queries) >= 0.0)


def test_7_kkt_error_budget_allocator_closed_form_and_stationarity() -> None:
    c0 = [0.055, 0.140, 0.040, 0.950]
    a = [0.00045, 0.00160, 0.00280, 0.04800]
    beta = [1.0, 1.0, 1.0, 1.0]
    eps_total = 0.05

    res = kkt_error_budget_allocate(c0, a, beta, eps_total)
    sq_a = np.sqrt(np.asarray(a))
    closed_eps = eps_total * sq_a / np.sum(sq_a)
    assert np.max(np.abs(res.eps - closed_eps)) <= 1e-12
    assert res.kkt_max_residual <= 1e-10
    assert abs(float(np.sum(res.eps)) - eps_total) <= 1e-13
    expected_savings = 0.0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            expected_savings += (sq_a[i] - sq_a[j]) ** 2
    expected_savings /= eps_total
    assert abs(res.cost_savings - expected_savings) <= 1e-12

    res_het = kkt_error_budget_allocate(c0, a, [0.7, 1.2, 1.5, 2.0], eps_total)
    assert res_het.kkt_max_residual <= 1e-9
    assert res_het.cost_savings >= 0.0


def test_8_opt_bucket_fsdp_matches_dense_grid_global_min() -> None:
    cases = [
        (0.25, 2e-4, 1.0 / (25e9), 14e9, None),
        (0.80, 5e-5, 1.0 / (200e9), 14e9, None),
        (0.25, 2e-4, 1.0 / (25e9), 14e9, 256e6),
    ]
    for t_bwd, alpha, beta, M, cap in cases:
        res = opt_bucket_fsdp(t_bwd, alpha, beta, M, b_max_bytes=cap)
        hi = M if cap is None else min(M, cap)
        grid = np.geomspace(1e3, hi, 20_000)
        grid_vals = [fsdp_pipeline_makespan(float(b), t_bwd, alpha, beta, M) for b in grid]
        assert res.t_pipe_star_s <= min(grid_vals) + 1e-12


def test_9_adastage_ring_depth_zero_stall_and_minimality() -> None:
    res = adastage_ring_depth(
        t_tma_cycles=450.0,
        t_wgmma_cycles=128.0,
        smem_cap_bytes=228 * 1024,
        smem_fixed_bytes=16 * 1024,
        smem_per_stage_bytes=32 * 1024,
    )
    assert res.s_unconstrained == 5
    assert res.s_star == 5
    assert res.zero_stall
    assert res.steady_state_ii_cycles == pytest.approx(128.0, abs=1e-12)
    assert 450.0 / (res.s_star - 2) > 128.0

    res_cap = adastage_ring_depth(
        t_tma_cycles=900.0,
        t_wgmma_cycles=128.0,
        smem_cap_bytes=160 * 1024,
        smem_fixed_bytes=16 * 1024,
        smem_per_stage_bytes=32 * 1024,
    )
    assert res_cap.is_smem_capped
    assert res_cap.s_star == 4
    assert not res_cap.zero_stall


def test_10_tiergate_kv_threshold_exact_and_conservative() -> None:
    res_lo = tiergate_kv_threshold(t_write=2.0, t_read=1.5, t_recompute=10.0, p_reuse=0.20)
    assert abs(res_lo.p_star_conservative - 0.35) <= 1e-15
    assert abs(res_lo.p_star_exact - (2.0 / 8.5)) <= 1e-15
    assert res_lo.expected_net_savings is not None and res_lo.expected_net_savings < 0.0
    assert not res_lo.admit_exact and not res_lo.admit_conservative

    res_hi = tiergate_kv_threshold(t_write=2.0, t_read=1.5, t_recompute=10.0, p_reuse=0.40)
    assert res_hi.expected_net_savings is not None and res_hi.expected_net_savings > 0.0
    assert res_hi.admit_exact and res_hi.admit_conservative

    res_bad = tiergate_kv_threshold(t_write=1.0, t_read=12.0, t_recompute=10.0, p_reuse=1.0)
    assert math.isinf(res_bad.p_star_exact)
    assert not res_bad.admit_exact


def test_catalog_extractor_completeness() -> None:
    catalog = extract_all_primitives(REPO_ROOT)
    s = catalog["summary"]
    assert s["total_labs_scanned"] >= 58
    assert s["total_primitives_extracted"] >= 200
    assert all(l["primitive_count"] > 0 for l in catalog["labs"])
    assert all(s["category_counts"][c] > 0 for c in CATEGORIES)
    disk = json.loads((LAB_DIR / "primitives_catalog.json").read_text(encoding="utf-8"))
    live_counts = {l["lab"]: l["primitive_count"] for l in catalog["labs"]}
    for dl in disk["labs"]:
        assert live_counts[dl["lab"]] == dl["primitive_count"]
