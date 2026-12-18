"""Unit, analytical-parity, optimality, and falsification tests for zero-fsdp-comm-overlap."""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

_LAB_DIR = Path(__file__).resolve().parent.parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from algorithms import (
    gradient_quantization_rel_mse,
    solve_opt_bucket_fsdp,
    solve_topo_hsdp_q,
)
from falsification import (
    falsify_bucket_extremes,
    falsify_global_zero3_small_batch_ib,
    falsify_hpz_tight_hbm_oom,
    falsify_naive_int4_reducescatter,
)
from simulator import (
    B200_800G,
    GIB,
    H100_400G,
    LLAMA_7B,
    LLAMA_70B,
    LLAMA_405B,
    MIB,
    compute_memory_breakdown,
    make_standard_strategy,
    pipeline_overlap_time,
    simulate_step,
)


def test_zero_memory_hierarchy_exact_parity() -> None:
    """Verify exact per-GPU model-state memory identities across DDP, ZeRO-1, ZeRO-2, ZeRO-3."""
    p = float(LLAMA_70B.total_params)
    n = 64
    for kind, expected_bytes in [
        ("DDP", 16.0 * p),
        ("ZeRO-1", (4.0 + 12.0 / n) * p),
        ("ZeRO-2", (2.0 + 14.0 / n) * p),
        ("ZeRO-3", (16.0 / n) * p),
    ]:
        strat = make_standard_strategy(kind, n)
        mem = compute_memory_breakdown(LLAMA_70B, H100_400G, strat, micro_batch_size=1, seq_len=4096, num_gpus=n)
        model_state = mem.params_bytes + mem.grads_bytes + mem.optimizer_bytes
        assert abs(model_state - expected_bytes) / expected_bytes < 1e-13

    m_ddp = compute_memory_breakdown(LLAMA_70B, H100_400G, make_standard_strategy("DDP", n), 1, 4096, n)
    m_z1 = compute_memory_breakdown(LLAMA_70B, H100_400G, make_standard_strategy("ZeRO-1", n), 1, 4096, n)
    m_z2 = compute_memory_breakdown(LLAMA_70B, H100_400G, make_standard_strategy("ZeRO-2", n), 1, 4096, n)
    m_z3 = compute_memory_breakdown(LLAMA_70B, H100_400G, make_standard_strategy("ZeRO-3", n), 1, 4096, n)
    assert m_z3.total_bytes < m_z2.total_bytes < m_z1.total_bytes < m_ddp.total_bytes


def test_hsdp_internode_volume_strictly_below_zero3() -> None:
    """Verify HSDP cuts inter-node volume by ~12x vs. global ZeRO-3 on 8-GPU nodes."""
    for n_gpus in (32, 128, 512, 2048):
        m_z3 = simulate_step(LLAMA_70B, H100_400G, make_standard_strategy("ZeRO-3", n_gpus), n_gpus, 1, 4096)
        m_hsdp = simulate_step(LLAMA_70B, H100_400G, make_standard_strategy("HSDP", n_gpus), n_gpus, 1, 4096)
        ratio = m_z3.inter_node_volume_gb / m_hsdp.inter_node_volume_gb
        assert ratio > 11.5, f"Expected >11.5x inter-node volume reduction at N={n_gpus}, got {ratio:.2f}x"


def test_opt_bucket_matches_dense_global_search() -> None:
    """Verify OptBucket-FSDP closed-form solver matches brute-force dense grid search within 0.2%."""
    for model, topo, n_gpus in [
        (LLAMA_7B, H100_400G, 128),
        (LLAMA_70B, H100_400G, 512),
        (LLAMA_405B, B200_800G, 2048),
    ]:
        base = make_standard_strategy("ZeRO-3", n_gpus)
        opt = solve_opt_bucket_fsdp(model, topo, base, n_gpus, micro_batch_size=1, seq_len=4096)
        assert not opt.step_metrics_opt.oom
        assert opt.step_speedup_vs_25mb >= 1.05

        # Dense log-spaced grid search across [1 MiB, b_cap]
        grid = np.geomspace(1.0 * MIB, min(model.bf16_model_bytes, opt.b_cap_bytes), 200)
        best_grid_t = min(
            simulate_step(model, topo, replace(base, bucket_bytes=float(b)), n_gpus, 1, 4096).t_step_s
            for b in grid
        )
        rel_gap = (opt.step_metrics_opt.t_step_s - best_grid_t) / best_grid_t
        assert rel_gap < 2e-3, f"OptBucket gap vs dense grid too large: {rel_gap:.6f}"


def test_opt_bucket_strictly_dominates_25mb_across_scale() -> None:
    """Verify OptBucket-FSDP never regresses vs. PyTorch 25 MiB default across N in {8..2048}."""
    for n_gpus in (8, 32, 128, 512, 2048):
        base = make_standard_strategy("ZeRO-3", n_gpus)
        opt = solve_opt_bucket_fsdp(LLAMA_7B, H100_400G, base, n_gpus, micro_batch_size=1, seq_len=4096)
        assert opt.step_speedup_vs_25mb >= 1.0


def test_topo_hsdp_q_feasibility_accuracy_and_dominance() -> None:
    """Verify TopoHSDP-Q enforces HBM cap, gradient MSE < 1%, and beats global ZeRO-3 by >2x at N=512..2048."""
    for model, topo, n_gpus in [
        (LLAMA_70B, H100_400G, 512),
        (LLAMA_70B, H100_400G, 2048),
        (LLAMA_405B, H100_400G, 512),
        (LLAMA_405B, B200_800G, 2048),
    ]:
        res = solve_topo_hsdp_q(model, topo, n_gpus, micro_batch_size=1, seq_len=4096)
        z3 = simulate_step(model, topo, make_standard_strategy("ZeRO-3", n_gpus), n_gpus, 1, 4096)
        assert not res.best_metrics.oom
        assert res.best_metrics.memory.total_bytes <= topo.hbm_capacity_bytes
        assert res.grad_rel_mse <= 0.01
        assert res.best_metrics.mfu > 2.5 * z3.mfu


def test_falsification_dead_end_1_global_zero3() -> None:
    res = falsify_global_zero3_small_batch_ib()
    assert res["crossover_b_micro_for_bwd_hiding"] >= 2
    for row in res["results"]:
        assert row["zero3_mfu_pct"] < 20.0
        assert row["topo_hsdp_q_mfu_pct"] > 45.0
        assert row["topo_hsdp_q_speedup_vs_zero3"] > 2.5


def test_falsification_dead_end_2_bucket_extremes() -> None:
    res = falsify_bucket_extremes()
    for case in res["cases"]:
        assert case["slowdown_tiny_vs_opt"] > 9.0
        assert case["slowdown_full_vs_opt"] > 1.25
        assert case["slowdown_25mb_vs_opt"] >= 1.0


def test_falsification_dead_end_3_naive_int4_rs() -> None:
    res = falsify_naive_int4_reducescatter(seed=42)
    by_n = {r["num_ranks"]: r for r in res["results"]}
    # At N >= 64, naive INT4 RelMSE explodes (> 0.90 MC, > 3.0 analytical) and SNR collapses
    assert by_n[64]["mc_naive_int4_rel_mse"] > 0.90
    assert by_n[64]["analytical_naive_int4_rel_mse"] > 3.0
    assert by_n[128]["mc_naive_int4_snr_db"] < 0.0
    # Hierarchical FP32-accumulated INT8 stays < 1e-4 MC MSE (SNR > 40 dB) even at N=512
    assert by_n[512]["mc_hier_int8_fp32_rel_mse"] < 1e-4
    assert by_n[512]["mc_hier_int8_fp32_snr_db"] > 40.0


def test_falsification_dead_end_4_hpz_oom() -> None:
    res = falsify_hpz_tight_hbm_oom()
    for row in res["results"]:
        assert row["zero3_headroom_pct"] < 10.0
        assert row["zero3_oom"] is False
        assert row["zeropp_hpz_oom"] is True
        assert row["topo_hsdp_q_oom"] is False


def test_pipeline_overlap_monotonicity_at_hiding_boundary() -> None:
    """Verify exact 2-stage pipeline matches analytical hiding boundary t_m <= t_c."""
    t_pipe, exposed = pipeline_overlap_time(
        t_compute=1.0,
        total_volume_bytes=100.0,
        bucket_bytes=10.0,
        alpha_sec=0.01,
        beta_sec_per_byte=0.005,
    )
    # K = 10, t_c = 0.1, t_m = 0.01 + 0.05 = 0.06 <= 0.1 -> T_pipe = 1.0 + 0.06 = 1.06
    assert math.isclose(t_pipe, 1.06, rel_tol=1e-12)
    assert math.isclose(exposed, 0.06, rel_tol=1e-12)
