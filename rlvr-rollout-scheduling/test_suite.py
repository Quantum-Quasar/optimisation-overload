"""Unit and invariant test suite for rlvr-rollout-scheduling (Problem 13)."""

from __future__ import annotations

import numpy as np
import pytest

from hardware_models import (
    GPU_CATALOG,
    MODEL_70B_BF16,
    MODEL_70B_FP8_ROLLOUT,
    decode_step_time_sec,
    grpo_train_step_time_sec,
    max_kv_tokens_per_replica,
    prefill_time_sec,
    sample_cot_lengths,
    weight_sync_time_sec,
)
from pathway_a_cluster_sim import (
    ClusterConfig,
    run_colocated_verl,
    run_static_disaggregated,
    run_streaming_disaggregated,
)
from pathway_b_stragglers import (
    eagle3_effective_speedup,
    simulate_elastic_tp_migration_batch,
)
from pathway_c_rl_staleness import (
    RLVRTaskSpec,
    analytical_kl,
    run_grpo_staleness_trial,
    zero_advantage_collapse_analysis,
)
from pathway_d_hetero_pools import compute_pareto_frontier


def test_hardware_roofline_invariants():
    h100 = GPU_CATALOG["H100"]
    b200 = GPU_CATALOG["B200"]
    h20 = GPU_CATALOG["H20"]

    # B200 has higher bandwidth and compute than H100 -> strictly faster decode and train
    t_dec_h100 = decode_step_time_sec(h100, active_batch=4, mean_seq_len=8192, tp_size=4)
    t_dec_b200 = decode_step_time_sec(b200, active_batch=4, mean_seq_len=8192, tp_size=4)
    assert 0.0 < t_dec_b200 < t_dec_h100

    # H20 ridge point must be far lower than H100/B200 (decode-optimized, compute-light)
    assert h20.ridge_point_bf16 < 60.0
    assert h100.ridge_point_bf16 > 250.0

    # KV capacity strictly positive and larger for FP8 than BF16
    cap_bf16 = max_kv_tokens_per_replica(h100, MODEL_70B_BF16, tp_size=4)
    cap_fp8 = max_kv_tokens_per_replica(h100, MODEL_70B_FP8_ROLLOUT, tp_size=4)
    assert cap_fp8 > 2.0 * cap_bf16 > 0

    # Training time scales monotonically down with more GPUs
    lens = np.full(256, 4096, dtype=np.int32)
    t64 = grpo_train_step_time_sec(h100, 64, lens)
    t128 = grpo_train_step_time_sec(h100, 128, lens)
    assert 0.0 < t128 < t64

    # Weight sync ordering: overlapped < verl_colocated < naive_colocated
    t_ov = weight_sync_time_sec("disagg_overlapped", 128, h100)
    t_verl = weight_sync_time_sec("verl_colocated", 128, h100)
    t_naive = weight_sync_time_sec("naive_colocated", 128, h100)
    assert 0.0 < t_ov < t_verl < t_naive


def test_cot_sampler_bounds_and_correlation():
    rng = np.random.default_rng(7)
    lens = sample_cot_lengths(rng, n_prompts=200, group_size=8, dist="pareto", min_len=512, max_len=65536, prompt_corr=0.5)
    assert lens.shape == (200, 8)
    assert int(lens.min()) >= 512
    assert int(lens.max()) <= 65536
    # Heavy tail: P99 significantly larger than P50
    assert np.percentile(lens, 99) > 5.0 * np.percentile(lens, 50)
    # Positive intra-prompt correlation: variance of prompt means > expected under independence
    prompt_means = lens.mean(axis=1)
    assert np.var(prompt_means) > 1.5 * (np.var(lens) / 8.0)


def test_pathway_a_conservation_and_ordering():
    cfg = ClusterConfig(n_gpus=64, prompts_per_step=32, group_size=8, n_steps=10, pareto_alpha=1.65, seed=123)
    verl = run_colocated_verl(cfg)
    static = run_static_disaggregated(cfg, rollout_gpu_frac=0.75)
    stream = run_streaming_disaggregated(cfg, rollout_gpu_frac=0.75, tau_max=2)

    # On-policy veRL has zero staleness; streaming respects tau_max bound
    assert verl["mean_staleness"] == 0.0
    assert static["mean_staleness"] == 1.0
    assert stream["max_staleness"] <= 2.0 + 1e-6

    # Token conservation: streaming must NOT silently drop long trajectories (within 10% sampling variance)
    tok_ratio = stream["mean_tokens_per_step"] / verl["mean_tokens_per_step"]
    assert 0.85 <= tok_ratio <= 1.15

    # Streaming beats colocated veRL on heavy-tailed Pareto CoTs
    assert stream["mean_step_s"] < verl["mean_step_s"]


def test_pathway_b_eagle3_saturation_and_elastic_tp8():
    h100 = GPU_CATALOG["H100"]
    # EAGLE-3 gives strong speedup at batch 1 and degrades as batch saturates compute
    sp_b1 = eagle3_effective_speedup(h100, active_batch=1, mean_seq_len=8192, policy_kl_drift=0.0)
    sp_b64 = eagle3_effective_speedup(h100, active_batch=64, mean_seq_len=8192, policy_kl_drift=0.0)
    sp_drift = eagle3_effective_speedup(h100, active_batch=1, mean_seq_len=8192, policy_kl_drift=0.35)
    assert sp_b1 > 2.0
    assert sp_b64 < sp_b1
    assert sp_drift < sp_b1

    # Tail-only gate returns exact 1.0 above threshold
    assert eagle3_effective_speedup(h100, active_batch=16, mean_seq_len=8192, tail_only_threshold=8) == 1.0

    # Elastic TP8 speeds up a heavy-tailed batch with a single long straggler
    lens = np.full((16, 8), 2048, dtype=np.int32)
    lens[0, 0] = 48000
    r_no_tp8 = simulate_elastic_tp_migration_batch(lens, 16, h100, enable_elastic_tp8=False, enable_rebalance=True)
    r_tp8 = simulate_elastic_tp_migration_batch(lens, 16, h100, enable_elastic_tp8=True, enable_rebalance=True)
    assert r_tp8["tp8_upgrades"] >= 1
    assert r_tp8["rollout_wall_s"] < r_no_tp8["rollout_wall_s"]


def test_pathway_c_kl_staleness_and_zero_advantage_math():
    # Analytical KL is 0 for identical distributions and strictly positive otherwise
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 4, 6))
    b = a + 0.5 * rng.normal(size=(4, 4, 6))
    assert analytical_kl(a, a) == pytest.approx(0.0, abs=1e-12)
    assert analytical_kl(a, b) > 0.0

    # Staleness increases off-policy KL and degrades PPO-Clip sample efficiency
    spec = RLVRTaskSpec(n_prompts=16, horizon=8, n_actions=6, group_size=8, n_steps=60, lr=0.85, kl_beta=0.008)
    t0 = run_grpo_staleness_trial(spec, tau=0, update_mode="ppo_clip", seed=5)
    t16 = run_grpo_staleness_trial(spec, tau=16, update_mode="ppo_clip", seed=5)
    assert t0["mean_kl_offpolicy"] == pytest.approx(0.0, abs=1e-12)
    assert t16["mean_kl_offpolicy"] > 0.01
    assert t0["final_pass1"] >= t16["final_pass1"]

    # Zero-advantage analytical invariant: P_zero(G=16) < P_zero(G=8) < P_zero(G=4)
    za = zero_advantage_collapse_analysis()
    mid = {r["G"]: r["zero_adv_collapse_pct"] for r in za["analytical_collapse"] if r["regime"] == "mid_rl_balanced"}
    assert mid[32] < mid[16] < mid[8] < mid[4]
    assert za["length_bias"]["dr_grpo_per_tok_grad_ratio"] == pytest.approx(1.0)


def test_pathway_d_pareto_frontier():
    pts = [
        {"label": "A", "mean_step_s": 100.0, "cost_per_rl_step_usd": 10.0},
        {"label": "B_dominated", "mean_step_s": 120.0, "cost_per_rl_step_usd": 12.0},
        {"label": "C_cheaper_slower", "mean_step_s": 150.0, "cost_per_rl_step_usd": 8.0},
    ]
    front = compute_pareto_frontier(pts)
    labels = [p["label"] for p in front]
    assert labels == ["A", "C_cheaper_slower"]
