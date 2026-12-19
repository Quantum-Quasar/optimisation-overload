"""Unit and numerical-parity tests for `dpo-grpo-memory-ref-free/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from memory_roofline import (  # noqa: E402
    ModelHardwareConfig,
    compute_memory_breakdown,
    compute_step_time_ms,
    sweep_pcie5_cpu_offload_stall,
)
from quant_ref_sim import (  # noqa: E402
    quantize_bf16,
    quantize_group_int,
    run_dpo_vs_simpo_experiment,
    run_grpo_quant_ref_experiment,
)


def test_70b_hbm_memory_breakdown_and_compression() -> None:
    """W4A16 compresses 70B BF16 ref by 3.88x and unlocks B_max=5; Offline Cache unlocks B_max=6."""
    cfg = ModelHardwareConfig()
    bf16 = compute_memory_breakdown("bf16_ref", cfg)
    w4 = compute_memory_breakdown("grpo_w4a16_ref", cfg)
    cache = compute_memory_breakdown("dpo_logprob_cache", cfg)

    assert bf16["ref_total_gb_cluster"] == pytest.approx(140.0)
    assert w4["ref_total_gb_cluster"] == pytest.approx(36.09375)
    assert cache["ref_total_gb_cluster"] == 0.0
    assert bf16["max_micro_batch"] == 0.0
    assert w4["max_micro_batch"] == 5.0
    assert cache["max_micro_batch"] == 6.0


def test_dpo_logprob_cache_exact_throughput_speedup() -> None:
    """Offline FP16 LogProbCache eliminates online ref forward, yielding exact 4/3 = 1.33x speedup."""
    cfg = ModelHardwareConfig()
    bf16_t = compute_step_time_ms("bf16_ref", cfg, tokens_per_gpu=2048)
    cache_t = compute_step_time_ms("dpo_logprob_cache", cfg, tokens_per_gpu=2048)
    assert cache_t["ref_ms"] == 0.0
    assert bf16_t["total_ms"] / cache_t["total_ms"] == pytest.approx(4.0 / 3.0, rel=1e-6)


def test_pcie5_cpu_offload_stall_at_low_token_batches() -> None:
    """Graveyard 2: Un-pipelined CPU offload stalls GPU utilization below 50% at <=1024 toks/GPU."""
    rows = sweep_pcie5_cpu_offload_stall(tokens_list=[512, 1024])
    assert rows[0]["cpu_slowdown_vs_w4"] > 2.9
    assert rows[0]["cpu_gpu_util"] < 0.35
    assert rows[1]["cpu_slowdown_vs_w4"] > 1.95
    assert rows[1]["cpu_gpu_util"] < 0.50


def test_dpo_offline_cache_matches_bf16_ref_and_simpo_drifts() -> None:
    """Offline FP16 Cache matches BF16 DPO (<1e-4 param L2), while SimPO drifts past beta >= 0.5."""
    res = run_dpo_vs_simpo_experiment(seed=42)
    assert res["dpo_param_parity_l2"] < 1e-4
    assert res["dpo_cache_win_rate"] == res["dpo_bf16_win_rate"]

    sweep = {r["beta"]: r for r in res["simpo_sweep"]}
    assert sweep[0.5]["simpo_kl"] > 3.0
    assert sweep[4.0]["simpo_kl"] > 6.0
    assert sweep[4.0]["simpo_len_ratio"] > 2.3
    assert sweep[4.0]["dpo_cache_kl"] < 0.30


def test_grpo_w4a16_kl_guard_beats_naive_int2_ref() -> None:
    """W4A16 + KL-Clipping Guard slashes INT2's spurious Schulman KL noise and policy divergence."""
    res = run_grpo_quant_ref_experiment(seed=77)
    assert res["int2_token_lp_mae"] > 4.5 * res["w4_token_lp_mae"]
    assert res["int2_sign_flip_rate"] > 2.0 * res["w4_sign_flip_rate"]
    assert res["kl_noise_int2"] > 25.0 * res["kl_noise_w4_guard"]
    assert res["w4_theta_rel_l2"] < 0.005
    assert res["int2_theta_rel_l2"] > 30.0 * res["w4_theta_rel_l2"]


def test_quantize_group_int_and_bf16_shapes_and_monotonicity() -> None:
    """Group-wise INT4 has strictly lower reconstruction error than INT2 on Gaussian weights."""
    rng = np.random.default_rng(12)
    w = rng.standard_normal((64, 150))
    w_bf16 = quantize_bf16(w)
    w_int4 = quantize_group_int(w, bits=4, group_size=128)
    w_int2 = quantize_group_int(w, bits=2, group_size=128)

    assert w_bf16.shape == w.shape
    assert w_int4.shape == w.shape
    assert w_int2.shape == w.shape

    err_bf16 = float(np.linalg.norm(w_bf16 - w))
    err_int4 = float(np.linalg.norm(w_int4 - w))
    err_int2 = float(np.linalg.norm(w_int2 - w))
    assert err_bf16 < err_int4 < err_int2
