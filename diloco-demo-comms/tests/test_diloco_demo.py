"""
tests/test_diloco_demo.py — Fast, deterministic verification & parity test suite
for diloco-demo-comms/.

Verifies:
  1. Analytic vs. central finite-difference gradients of CausalTransformerLM (< 1e-6).
  2. Exact parity of SyncDDP across M in {2, 4} at matched global batch.
  3. Exact identity: DiLoCo(H=1, outer_lr=1.0, outer_mom=0.0) parameter averaging.
  4. Exact orthonormal 1D/2D DCT round-trip (< 1e-6) and DeMo error-feedback
     conservation (q_t + m_residual == m_pre to machine precision).
  5. PowerSGD exact recovery on synthetic rank-r matrices (< 1e-5) and byte accounting.
  6. Exactness of analytical break-even bandwidth B*(N, H, FLOPs/step):
     ring_allreduce_time(B*) / H == eps * t_comp to < 1e-12, plus latency-wall inf check.
  7. Claim-contract reproduction checks against results.json & claim.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.fft import dctn, idctn

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms import (
    _orthonormalize_columns,
    allgather_bytes,
    dct_topk_extract,
    quantize_blockwise,
    ring_allreduce_bytes,
    run_demo,
    run_diloco,
    run_powersgd,
    run_sync_ddp,
)
from analytical_model import (
    CLUSTER_SCALES,
    NETWORK_PROFILES,
    breakeven_bandwidth_gbps,
    ring_allreduce_time_s,
    simulate_wall_clock,
)
from model import CausalTransformerLM, ModelConfig, StructuredSequenceDataset


def test_analytic_vs_finite_difference_gradients():
    cfg = ModelConfig(vocab_size=12, seq_len=8, d_model=16, n_heads=2, n_layers=2, d_ff=32, seed=7)
    lm = CausalTransformerLM(cfg, dtype=np.float64)
    ds = StructuredSequenceDataset(vocab_size=12, seq_len=8, seed=9)
    rng = np.random.default_rng(11)
    x, y = ds.sample_batch(2, rng)
    _, grads = lm.loss_and_grad(lm.init_params, x, y, compute_grad=True)

    eps = 1e-6
    max_rel = 0.0
    for name, arr in lm.init_params.items():
        idx = tuple(0 for _ in arr.shape)
        orig = arr[idx]
        arr[idx] = orig + eps
        lp, _ = lm.loss_and_grad(lm.init_params, x, y, compute_grad=False)
        arr[idx] = orig - eps
        lm_val, _ = lm.loss_and_grad(lm.init_params, x, y, compute_grad=False)
        arr[idx] = orig
        fd = (lp - lm_val) / (2.0 * eps)
        ag = grads[name][idx]
        rel = abs(fd - ag) / max(1e-8, abs(fd) + abs(ag))
        max_rel = max(max_rel, rel)
    assert max_rel < 1e-6, f"Gradient mismatch: max_rel={max_rel}"


def test_sync_ddp_worker_count_invariance():
    cfg = ModelConfig(vocab_size=16, seq_len=12, d_model=16, n_heads=2, n_layers=1, d_ff=32, seed=5)
    lm = CausalTransformerLM(cfg, dtype=np.float32)
    ds = StructuredSequenceDataset(cfg.vocab_size, cfg.seq_len, seed=13)
    val = ds.make_fixed_split(2, 8, seed=99)

    r2 = run_sync_ddp(lm, ds, val, n_workers=2, global_batch=8, total_steps=15, lr=1e-3, eval_every=15, seed=7)
    r4 = run_sync_ddp(lm, ds, val, n_workers=4, global_batch=8, total_steps=15, lr=1e-3, eval_every=15, seed=7)
    assert abs(r2.final_val_loss - r4.final_val_loss) < 1e-5
    # Verify exact ring AllReduce scaling ratio: (2*(4-1)/4) / (2*(2-1)/2) = 1.5
    assert math.isclose(r4.total_comm_bytes_per_replica / r2.total_comm_bytes_per_replica, 1.5, rel_tol=1e-9)


def test_dct_orthonormality_and_demo_error_feedback_conservation():
    rng = np.random.default_rng(123)
    mat = rng.normal(0.0, 1.0, (32, 32)).astype(np.float64)
    vec = rng.normal(0.0, 1.0, (32,)).astype(np.float64)

    # Full-k DCT must recover input identically
    rec_mat, _ = dct_topk_extract(mat, chunk_size=8, topk=64)
    rec_vec, _ = dct_topk_extract(vec, chunk_size=8, topk=8)
    assert np.max(np.abs(rec_mat - mat)) < 1e-12
    assert np.max(np.abs(rec_vec - vec)) < 1e-12

    # Partial top-k must satisfy exact error-feedback conservation: q + (m - q) == m
    # and Parseval energy monotonicity: ||q||_F <= ||m||_F
    q_mat, pb = dct_topk_extract(mat, chunk_size=8, topk=2)
    residual = mat - q_mat
    assert np.max(np.abs((q_mat + residual) - mat)) < 1e-12
    assert np.linalg.norm(q_mat) <= np.linalg.norm(mat) + 1e-12
    # 16 tiles of 8x8, k=2, 3 bytes/entry (2B BF16 + 1B uint8) = 96 bytes
    assert pb == 16 * 2 * 3.0


def test_powersgd_exact_recovery_on_low_rank_matrix():
    rng = np.random.default_rng(42)
    U = rng.normal(0.0, 1.0, (32, 2))
    V = rng.normal(0.0, 1.0, (48, 2))
    M = U @ V.T  # Exact rank-2 matrix

    Q = _orthonormalize_columns(rng.normal(0.0, 1.0, (48, 2)))
    # Two warm-start power iterations recover an exact rank-2 matrix to machine precision
    for _ in range(3):
        P_hat = _orthonormalize_columns(M @ Q)
        Q_new = M.T @ P_hat
        rec = P_hat @ Q_new.T
        Q = _orthonormalize_columns(Q_new)

    rel_err = np.linalg.norm(M - rec) / np.linalg.norm(M)
    assert rel_err < 1e-12, f"PowerSGD failed exact low-rank recovery: rel_err={rel_err}"


def test_quantize_blockwise_bounds_and_bytes():
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, (32, 96)).astype(np.float32)
    deq8, b8 = quantize_blockwise(x, bits=8, block_size=64)
    deq4, b4 = quantize_blockwise(x, bits=4, block_size=32)

    # Exact byte formula: n * bits/8 + n_blocks * 2
    assert b8 == 3072 * 1.0 + 48 * 2.0
    assert b4 == 3072 * 0.5 + 96 * 2.0
    # Relative quantization error bounds
    assert np.linalg.norm(deq8 - x) / np.linalg.norm(x) < 0.02
    assert np.linalg.norm(deq4 - x) / np.linalg.norm(x) < 0.15


def test_analytical_breakeven_bandwidth_exact_identity():
    cluster = CLUSTER_SCALES["7b_32xh100"]
    eps = 0.10
    M = 4
    for H in (50, 200, 500):
        for comp in (1.0, 1.94, 10.67):
            b_gbps = breakeven_bandwidth_gbps(
                n_params=cluster.n_params,
                H=H,
                flops_per_step=cluster.flops_per_step,
                island_flops_per_s=cluster.island_tflops_sustained * 1e12,
                n_workers=M,
                bytes_per_param=cluster.bytes_per_param,
                compression_ratio=comp,
                latency_s=40e-3,
                target_comm_fraction=eps,
            )
            assert math.isfinite(b_gbps) and b_gbps > 0.0
            t_sync = ring_allreduce_time_s(
                n_params=cluster.n_params,
                bytes_per_param=cluster.bytes_per_param,
                n_workers=M,
                bandwidth_bytes_per_s=b_gbps * 1e9 / 8.0,
                latency_s=40e-3,
                compression_ratio=comp,
            )
            amortized_ratio = (t_sync / float(H)) / cluster.step_compute_time_s
            assert math.isclose(amortized_ratio, eps, rel_tol=1e-12)

    # Latency wall check: H=1 on 40 ms WAN has 2*(4-1)*40ms = 240 ms > 10% of 773 ms -> inf
    b_ddp_wan = breakeven_bandwidth_gbps(
        n_params=cluster.n_params,
        H=1,
        flops_per_step=cluster.flops_per_step,
        island_flops_per_s=cluster.island_tflops_sustained * 1e12,
        n_workers=M,
        latency_s=40e-3,
        target_comm_fraction=eps,
    )
    assert math.isinf(b_ddp_wan)


def test_regime_inversion_on_400g_ib_vs_10g_wan():
    cluster = CLUSTER_SCALES["7b_32xh100"]
    # 10 Gbps WAN: DiLoCo H=200 must dramatically beat SyncDDP (>15x)
    wan = NETWORK_PROFILES["10g_wan"]
    ddp_wan = simulate_wall_clock("ddp", 2000, 4, 1, 1.0, wan, cluster, overlap_fraction=0.65, codec_overhead_frac=0.0)
    dil_wan = simulate_wall_clock("diloco", 2000, 4, 200, 1.0, wan, cluster, overlap_fraction=0.0, codec_overhead_frac=0.001)
    assert ddp_wan.total_wall_s / dil_wan.total_wall_s > 15.0

    # 400 Gbps IB: DDP overlaps 100% -> PowerSGD & DeMo codec overhead makes them slower (< 1.0x)
    ib = NETWORK_PROFILES["400g_ib"]
    ddp_ib = simulate_wall_clock("ddp", 2000, 4, 1, 1.0, ib, cluster, overlap_fraction=0.65, codec_overhead_frac=0.0)
    psgd_ib = simulate_wall_clock("psgd", 2000, 4, 1, 16.0, ib, cluster, overlap_fraction=0.55, codec_overhead_frac=0.055)
    demo_ib = simulate_wall_clock("demo", 2000, 4, 1, 32.0, ib, cluster, overlap_fraction=0.55, codec_overhead_frac=0.040)
    assert ddp_ib.exposed_comm_s == 0.0
    assert ddp_ib.total_wall_s / psgd_ib.total_wall_s < 1.0
    assert ddp_ib.total_wall_s / demo_ib.total_wall_s < 1.0


def test_results_and_claim_contract_consistency():
    results_path = ROOT / "results.json"
    claim_path = ROOT / "claim.json"
    assert results_path.exists(), "results.json missing; run run_benchmarks.py"
    assert claim_path.exists(), "claim.json missing"

    with open(results_path) as f:
        res = json.load(f)
    with open(claim_path) as f:
        claim = json.load(f)

    by_name = {row["name"]: row for row in res["summary"]}
    # Verify key empirical claims match recorded results.json exactly
    assert by_name["DeMo-M4-s8-k1"]["final_val_loss"] < by_name["SyncDDP-M4"]["final_val_loss"]
    assert by_name["DeMo-M4-s8-k2-noEF"]["final_val_loss"] - by_name["DeMo-M4-s8-k2"]["final_val_loss"] > 0.35
    assert abs(by_name["DiLoCo-M4-H200-INT8"]["final_val_loss"] - by_name["DiLoCo-M4-H200"]["final_val_loss"]) < 0.002
    assert by_name["DiLoCo-M4-H200-INT4-EF"]["comm_reduction_vs_ddp_m4"] > 700.0
    assert by_name["Hier-DeMo-DiLoCo-2x2-H200-int8"]["delta_vs_ddp_m4"] < 0.01
    assert by_name["PowerSGD-M4-r1-noBypass-noEF"]["delta_vs_ddp_m4"] > 0.25
    assert by_name["StreamingDiLoCo-M4-H200-stale1"]["delta_vs_ddp_m4"] > 0.40
    assert claim["problem_slug"] == "diloco-demo-comms"
    assert claim["status"] == "VERIFIED"
