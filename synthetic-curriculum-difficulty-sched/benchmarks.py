"""Deterministic benchmark suite for `synthetic-curriculum-difficulty-sched`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from environment import (
    EnvConfig,
    RLVREnvironment,
    active_group_prob,
    bernoulli_variance,
    expected_sample_variance,
)
from schedulers import (
    BaseScheduler,
    HardestFirstScheduler,
    StaticBucketScheduler,
    UniformRandomScheduler,
    VarMaxOnlineCurrScheduler,
)


@dataclass
class RunSummary:
    name: str
    final_overall_pass: float
    final_tier0_pass: float
    final_tier1_pass: float
    final_tier2_pass: float
    final_tier3_pass: float
    mean_zero_grad_waste: float
    late_zero_grad_waste: float
    mean_active_rollouts_per_step: float
    steps_to_60_pass: int  # -1 if never reached
    steps_to_70_pass: int  # -1 if never reached


def run_single_experiment(
    name: str,
    scheduler_factory: Callable[[RLVREnvironment, int], BaseScheduler],
    cfg: EnvConfig,
    seed: int,
) -> RunSummary:
    env = RLVREnvironment(cfg, seed=seed)
    sched = scheduler_factory(env, seed + 1000)

    waste_hist: List[float] = []
    active_hist: List[float] = []
    steps_to_60 = -1
    steps_to_70 = -1

    for step in range(1, cfg.num_steps + 1):
        batch = sched.select_batch()
        res = env.step(batch)
        sched.observe(res["outcomes"])
        waste_hist.append(res["zero_grad_waste_rate"])
        active_hist.append(res["active_rollouts"])

        if steps_to_60 == -1 or steps_to_70 == -1:
            m = env.evaluate_metrics()
            if steps_to_60 == -1 and m["overall_pass_rate"] >= 0.60:
                steps_to_60 = step
            if steps_to_70 == -1 and m["overall_pass_rate"] >= 0.70:
                steps_to_70 = step

    final_m = env.evaluate_metrics()
    late_start = int(0.75 * cfg.num_steps)
    return RunSummary(
        name=name,
        final_overall_pass=final_m["overall_pass_rate"],
        final_tier0_pass=final_m["tier_0_pass_rate"],
        final_tier1_pass=final_m["tier_1_pass_rate"],
        final_tier2_pass=final_m["tier_2_pass_rate"],
        final_tier3_pass=final_m["tier_3_pass_rate"],
        mean_zero_grad_waste=float(np.mean(waste_hist)),
        late_zero_grad_waste=float(np.mean(waste_hist[late_start:])),
        mean_active_rollouts_per_step=float(np.mean(active_hist)),
        steps_to_60_pass=steps_to_60,
        steps_to_70_pass=steps_to_70,
    )


def run_full_benchmark(seeds: Tuple[int, ...] = (11, 22, 33, 44, 55)) -> Dict[str, Dict[str, float]]:
    """Run all 6 scheduler variants across fixed seeds and return aggregated metrics."""
    cfg = EnvConfig()
    variants: Dict[str, Callable[[RLVREnvironment, int], BaseScheduler]] = {
        "Uniform-Random": lambda e, s: UniformRandomScheduler(e, group_size=8, seed=s),
        "Static-Buckets": lambda e, s: StaticBucketScheduler(e, group_size=8, seed=s),
        "Hardest-First": lambda e, s: HardestFirstScheduler(e, group_size=8, seed=s),
        "VarMax-OnlineCurr": lambda e, s: VarMaxOnlineCurrScheduler(
            e, anchor_frac=0.14, dynamic_group=True, seed=s
        ),
        "VarMax-FixedG8": lambda e, s: VarMaxOnlineCurrScheduler(
            e, anchor_frac=0.14, dynamic_group=False, fixed_group_size=8, seed=s
        ),
        "VarMax-NoAnchor": lambda e, s: VarMaxOnlineCurrScheduler(
            e, anchor_frac=0.0, dynamic_group=True, seed=s
        ),
    }

    agg: Dict[str, Dict[str, float]] = {}
    for name, factory in variants.items():
        runs = [run_single_experiment(name, factory, cfg, seed) for seed in seeds]
        s60 = [r.steps_to_60_pass for r in runs if r.steps_to_60_pass > 0]
        s70 = [r.steps_to_70_pass for r in runs if r.steps_to_70_pass > 0]
        agg[name] = {
            "final_overall_pass": float(np.mean([r.final_overall_pass for r in runs])),
            "final_tier0_pass": float(np.mean([r.final_tier0_pass for r in runs])),
            "final_tier1_pass": float(np.mean([r.final_tier1_pass for r in runs])),
            "final_tier2_pass": float(np.mean([r.final_tier2_pass for r in runs])),
            "final_tier3_pass": float(np.mean([r.final_tier3_pass for r in runs])),
            "mean_zero_grad_waste": float(np.mean([r.mean_zero_grad_waste for r in runs])),
            "late_zero_grad_waste": float(np.mean([r.late_zero_grad_waste for r in runs])),
            "mean_active_rollouts": float(np.mean([r.mean_active_rollouts_per_step for r in runs])),
            "steps_to_60_mean": float(np.mean(s60)) if len(s60) == len(runs) else -1.0,
            "steps_to_70_mean": float(np.mean(s70)) if len(s70) == len(runs) else -1.0,
            "reached_60_frac": float(len(s60) / len(runs)),
            "reached_70_frac": float(len(s70) / len(runs)),
        }
    return agg


def analytical_variance_sweep() -> Dict[str, float]:
    """Check exact Bernoulli variance & GRPO active-group probabilities at key points."""
    return {
        "var_at_0": bernoulli_variance(0.0),
        "var_at_0_5": bernoulli_variance(0.5),
        "var_at_1": bernoulli_variance(1.0),
        "p_active_0_5_g4": active_group_prob(0.5, 4),
        "p_active_0_5_g8": active_group_prob(0.5, 8),
        "p_active_0_05_g8": active_group_prob(0.05, 8),
        "p_active_0_01_g8": active_group_prob(0.01, 8),
        "exp_sample_var_0_5_g8": expected_sample_variance(0.5, 8),
    }


if __name__ == "__main__":
    res = run_full_benchmark()
    print(f"{'Scheduler':20s} | {'Overall':>7s} | {'T0':>6s} | {'T1':>6s} | {'T2':>6s} | {'T3':>6s} | {'Waste':>6s} | {'LateW':>6s} | {'S->60':>6s} | {'S->70':>6s}")
    print("-" * 102)
    for name, m in res.items():
        print(
            f"{name:20s} | {m['final_overall_pass']:7.4f} | "
            f"{m['final_tier0_pass']:6.3f} | {m['final_tier1_pass']:6.3f} | "
            f"{m['final_tier2_pass']:6.3f} | {m['final_tier3_pass']:6.3f} | "
            f"{m['mean_zero_grad_waste']:6.3f} | {m['late_zero_grad_waste']:6.3f} | "
            f"{m['steps_to_60_mean']:6.1f} | {m['steps_to_70_mean']:6.1f}"
        )
