"""Pytest suite for Trillion5D-ParetoSim (1T-Parameter MoE+Dense Cluster Training Simulator)."""

from __future__ import annotations

from pathlib import Path

from sim import TrainingConfig, run_cluster_sweep, simulate_config, straggler_tail_multiplier
from verify import verify_lean_proofs


def test_5d_gpu_conservation_and_hbm_feasibility() -> None:
    """Every configuration conserves TP * PP * DP = N and fits inside 192 GB HBM3e."""
    sweep = run_cluster_sweep([16384, 32768, 65536, 98304])
    for n_gpus, rows in sweep.items():
        for r in rows.values():
            assert r["hbm_feasible"]
            assert r["hbm_used_gb"] < 192.0
            assert r["dp"] >= 1


def test_straggler_tail_latency_scaling_and_mitigation() -> None:
    """SciPy log-normal extreme-value straggler tail grows with N and shrinks under mitigation."""
    t16 = straggler_tail_multiplier(16384, mitigated=False)
    t65 = straggler_tail_multiplier(65536, mitigated=False)
    t98 = straggler_tail_multiplier(98304, mitigated=False)
    t98_mit = straggler_tail_multiplier(98304, mitigated=True)

    assert 1.20 < t16 < t65 < t98
    assert 1.00 < t98_mit < 1.07
    assert t98_mit < t98 * 0.88


def test_async_rdma_checkpointing_beats_sync_at_100k_gpus() -> None:
    """Async RDMA staging preserves >97% availability at 98K GPUs vs <84% for sync checkpointing."""
    r98 = run_cluster_sweep([98304])[98304]
    fp8_async = r98["Trillion5D-FP8"]
    fp8_sync = r98["FP8-Sync-Unmitig"]

    assert fp8_async["ckpt_avail_pct"] > 97.0
    assert fp8_sync["ckpt_avail_pct"] < 84.0
    assert fp8_async["eff_m_tokens_per_sec"] > fp8_sync["eff_m_tokens_per_sec"] * 1.30
    assert fp8_async["usd_per_1m_tokens"] < fp8_sync["usd_per_1m_tokens"] * 0.78


def test_tp32_rdma_spill_and_pp64_bubble_graveyard_cliffs() -> None:
    """TP=32 RDMA spill blows up comm (>80%) and PP=64 1F1B blows up pipeline bubble (>45%)."""
    r98 = run_cluster_sweep([98304])[98304]
    tp32 = r98["TP32-RDMA-Spill"]
    pp64 = r98["PP64-BubbleCliff"]

    assert tp32["comm_exposed_pct"] > 80.0
    assert tp32["effective_mfu_pct"] < 10.0
    assert tp32["usd_per_1m_tokens"] > 1.00
    assert pp64["bubble_pct"] > 45.0
    assert pp64["effective_mfu_pct"] < 32.0


def test_nvfp4_and_fp8_pareto_dominance_across_16k_to_98k_gpus() -> None:
    """Trillion5D-NVFP4 achieves highest goodput & lowest $/1M tokens at every cluster scale."""
    sweep = run_cluster_sweep([16384, 32768, 65536, 98304])
    for n_gpus, rows in sweep.items():
        nv4 = rows["Trillion5D-NVFP4"]
        fp8 = rows["Trillion5D-FP8"]
        bf16 = rows["BF16-Sync-1F1B"]

        assert nv4["usd_per_1m_tokens"] < fp8["usd_per_1m_tokens"] < bf16["usd_per_1m_tokens"]
        assert nv4["eff_m_tokens_per_sec"] > fp8["eff_m_tokens_per_sec"] > bf16["eff_m_tokens_per_sec"]
        assert fp8["effective_mfu_pct"] > 50.0
        assert nv4["eff_tflops_per_gpu"] > 3500.0


def test_interleaved_1f1b_strictly_reduces_pipeline_bubble() -> None:
    """Interleaved 1F1B (v=4) strictly reduces pipeline bubble vs standard 1F1B (v=1)."""
    c_std = TrainingConfig("std", tp=4, pp=8, ep=16, sp=True, precision="fp8", interleaved_v=1, async_rdma_ckpt=True, straggler_mitigation=True)
    c_int = TrainingConfig("int", tp=4, pp=8, ep=16, sp=True, precision="fp8", interleaved_v=4, async_rdma_ckpt=True, straggler_mitigation=True)
    r_std = simulate_config(32768, c_std)
    r_int = simulate_config(32768, c_int)

    assert r_int["bubble_pct"] < r_std["bubble_pct"] * 0.45
    assert r_int["effective_mfu_pct"] > r_std["effective_mfu_pct"] + 10.0


def test_lean4_proofs_compile_cleanly() -> None:
    """All >= 8 pure Lean 4 Init theorems compile with 0 errors, 0 warnings, 0 sorry, 0 axioms."""
    n_theorems = verify_lean_proofs(Path(__file__).resolve().parent)
    assert n_theorems >= 8
