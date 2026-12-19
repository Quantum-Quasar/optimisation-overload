"""Unit and integration tests for `synthetic-curriculum-difficulty-sched`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmarks import analytical_variance_sweep, run_full_benchmark  # noqa: E402
from environment import (  # noqa: E402
    EnvConfig,
    RLVREnvironment,
    active_group_prob,
    bernoulli_variance,
    expected_sample_variance,
)
from schedulers import (  # noqa: E402
    HardestFirstScheduler,
    StaticBucketScheduler,
    UniformRandomScheduler,
    VarMaxOnlineCurrScheduler,
    dynamic_group_size,
)
from verify import verify_lean_proofs  # noqa: E402


def test_bernoulli_variance_unique_max_at_half() -> None:
    assert bernoulli_variance(0.0) == 0.0
    assert bernoulli_variance(1.0) == 0.0
    assert math.isclose(bernoulli_variance(0.5), 0.25, abs_tol=1e-15)
    for k in range(0, 1001):
        p = k / 1000.0
        v = bernoulli_variance(p)
        assert v <= 0.25 + 1e-15
        if k != 500:
            assert v < 0.25


def test_active_group_prob_boundaries_and_monotonicity() -> None:
    for g in (2, 4, 8, 12, 16):
        assert active_group_prob(0.0, g) == 0.0
        assert active_group_prob(1.0, g) == 0.0
        assert math.isclose(active_group_prob(0.5, g), 1.0 - 2.0 ** (1 - g), abs_tol=1e-15)
        assert math.isclose(
            expected_sample_variance(0.5, g),
            ((g - 1.0) / g) * 0.25,
            abs_tol=1e-15,
        )
    for p in (0.05, 0.2, 0.5, 0.8, 0.95):
        for g in (2, 4, 8, 12):
            assert active_group_prob(p, g + 1) > active_group_prob(p, g)


def test_dynamic_group_size_policy_and_budget_conservation() -> None:
    assert dynamic_group_size(0.50) == 4
    assert dynamic_group_size(0.25) == 8
    assert dynamic_group_size(0.75) == 8
    assert dynamic_group_size(0.10) == 12
    assert dynamic_group_size(0.92) == 12

    cfg = EnvConfig()
    env = RLVREnvironment(cfg, seed=7)
    for sched in (
        UniformRandomScheduler(env, seed=1),
        StaticBucketScheduler(env, seed=1),
        HardestFirstScheduler(env, seed=1),
        VarMaxOnlineCurrScheduler(env, anchor_frac=0.14, dynamic_group=True, seed=1),
    ):
        batch = sched.select_batch()
        assert len(batch) > 0
        assert sum(g for _, g in batch) <= cfg.rollout_budget_per_step
        assert len({pid for pid, _ in batch}) == len(batch)


def test_varmax_beats_baselines_and_confirms_graveyard_thresholds() -> None:
    res = run_full_benchmark(seeds=(11, 22, 33))
    vm = res["VarMax-OnlineCurr"]
    uni = res["Uniform-Random"]
    sta = res["Static-Buckets"]
    hrd = res["Hardest-First"]
    vna = res["VarMax-NoAnchor"]

    assert vm["final_overall_pass"] > uni["final_overall_pass"] + 0.30
    assert vm["final_overall_pass"] > sta["final_overall_pass"] + 0.25
    assert vm["final_overall_pass"] > hrd["final_overall_pass"] + 0.50
    assert vm["final_tier0_pass"] >= 0.99

    assert uni["mean_zero_grad_waste"] > 0.60
    assert sta["late_zero_grad_waste"] > 0.70
    assert hrd["mean_zero_grad_waste"] > 0.95
    assert vna["final_tier0_pass"] < vm["final_tier0_pass"] - 0.05


def test_analytical_sweep_and_lean4_proofs() -> None:
    sweep = analytical_variance_sweep()
    assert math.isclose(sweep["p_active_0_5_g8"], 1.0 - 2.0 ** -7, abs_tol=1e-15)
    assert sweep["p_active_0_01_g8"] < 0.08

    ok, n_thms, msg = verify_lean_proofs(LAB_DIR / "proofs.lean")
    assert ok, f"Lean 4 proofs failed: {msg}"
    assert n_thms >= 6
