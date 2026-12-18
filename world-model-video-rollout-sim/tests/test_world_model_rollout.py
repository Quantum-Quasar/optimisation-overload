"""Unit, invariant, and falsification tests for world-model-video-rollout-sim."""

import os
import sys

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from world_model_rollout_sim import (
    B200_SPEC,
    H100_SPEC,
    AnchorLoopWorldKV,
    FullAttentionKV,
    MultiRoomWorld,
    SinkWindowKV,
    SlidingWindowKV,
    WorldModelArch,
    estimate_frame_latency_ms,
    full_attention_oom_frame,
    run_benchmark_suite,
    run_rollout,
    run_room_capacity_stress_sweep,
)


def test_kv_memory_math_and_oom_thresholds():
    arch = WorldModelArch()
    assert arch.kv_mib_per_frame(dtype_bytes=2) == 128.0
    assert arch.kv_mib_per_frame(dtype_bytes=1) == 64.0
    assert arch.kv_mib_per_anchor(dtype_bytes=1) == 16.0
    assert full_attention_oom_frame(arch, H100_SPEC, dtype_bytes=2) == 385
    assert full_attention_oom_frame(arch, B200_SPEC, dtype_bytes=2) == 1281


def test_anchorloop_o1_hbm_invariant_over_long_horizon():
    arch = WorldModelArch()
    world = MultiRoomWorld(num_rooms=8, viewpoints_per_room=4, seed=42)
    events = world.generate_trajectory(num_frames=2000, dwell_frames=24, revisit_gap_threshold=32, seed=42)
    kv = AnchorLoopWorldKV(window_size=16, anchor_capacity=64, top_k_retrieve=8, dtype_bytes=1)
    res = run_rollout(
        "DF-Anchor-2000",
        events,
        kv,
        arch,
        B200_SPEC,
        num_nfes=4,
        dtype_bytes=1,
        spectral_radius=0.95,
        step_innovation=0.008,
        anchor_reground_beta=0.65,
        seed=42,
    )
    assert res.peak_hbm_gib <= kv.max_hbm_gib(arch) == 2.0
    assert res.oom_frame is None
    assert res.loop_closure_recall_pct >= 98.0
    assert res.max_l2_drift < 0.16
    assert res.steady_fps >= 30.0


def test_dead_end_pure_sliding_window_zero_recall():
    res = run_benchmark_suite(num_frames=1500, seed=42)
    sw = res["Dead End 1: Pure Sliding-Window KV (W=32)"]
    assert sw.revisit_events > 0
    assert sw.revisit_hits == 0
    assert sw.loop_closure_recall_pct == 0.0


def test_dead_end_full_attention_oom_and_fps_collapse():
    res = run_benchmark_suite(num_frames=1500, seed=42)
    full = res["Dead End 2: Full Unpruned 3D Attention (BF16)"]
    assert full.oom_frame == 1280  # 0-indexed frame 1280 = 1281st frame
    assert full.peak_hbm_gib > 160.0
    assert full.steady_fps < 1.0


def test_dead_end_unnoised_ar_exponential_explosion():
    res = run_benchmark_suite(num_frames=1500, seed=42)
    ar = res["Dead End 3: Un-noised Teacher-Forced AR (rho=1.035)"]
    assert ar.divergence_frame is not None and ar.divergence_frame <= 100
    assert ar.drift_trace[100] > 1.0
    assert ar.drift_trace[200] > 20.0


def test_dead_end_naive_50step_ddpm_misses_30fps_by_over_15x():
    res = run_benchmark_suite(num_frames=1500, seed=42)
    ddpm = res["Dead End 4: Naive 50-Step DDPM (BF16)"]
    assert ddpm.avg_latency_ms > 15.0 * (1000.0 / 30.0)
    assert ddpm.steady_fps < 2.0


def test_df_anchor_beats_strong_sink_window_baseline():
    res = run_benchmark_suite(num_frames=1500, seed=42)
    df = res["DF-Anchor + AnchorLoop-WorldKV (4-step FP8)"]
    sink = res["Strong Baseline: Sink+Window (W=32) + 4-step DF"]
    assert df.loop_closure_recall_pct == 100.0
    assert sink.loop_closure_recall_pct < 15.0
    assert df.mean_l2_drift < sink.mean_l2_drift * 0.15
    assert df.steady_fps > sink.steady_fps


def test_anchor_bank_saturation_breaks_at_boundary():
    sweep = run_room_capacity_stress_sweep(
        room_counts=(4, 8, 16, 24, 32),
        anchor_capacity=64,
        viewpoints_per_room=4,
        num_frames=1600,
        seed=42,
    )
    by_r = {int(r["num_rooms"]): r for r in sweep}
    assert by_r[4]["recall_pct"] == 100.0
    assert by_r[8]["recall_pct"] == 100.0
    assert by_r[16]["recall_pct"] == 100.0
    assert by_r[24]["recall_pct"] < 80.0
    assert by_r[32]["recall_pct"] < by_r[24]["recall_pct"]
    for row in sweep:
        assert row["peak_hbm_gib"] <= 2.00


def test_determinism_across_repeated_runs():
    r1 = run_benchmark_suite(num_frames=600, seed=42)
    r2 = run_benchmark_suite(num_frames=600, seed=42)
    for k in r1:
        assert r1[k].drift_trace == r2[k].drift_trace
        assert r1[k].peak_hbm_gib == r2[k].peak_hbm_gib
        assert r1[k].steady_fps == r2[k].steady_fps
