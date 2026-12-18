"""Deterministic benchmark suite for synthetic-data-curriculum-bandits."""

from __future__ import annotations

import os
import sys
from typing import Dict
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from curriculum_env import (
    NonStationaryCurriculumEnv,
    PhaseShiftCurriculumEnv,
    TrajectoryResult,
    simulate_real_anchor_variance,
)
from bandit_algorithms import (
    LearnProgressEXP3Floor,
    ProgressDUCBAdaptiveFloor,
    RawLossGreedyBandit,
    StaticMixturePolicy,
    compute_equivalent_steps_speedup,
    fit_static_regmix_weights,
    run_trajectory,
)


def run_all_benchmarks(
    steps: int = 450,
    shift_steps: int = 400,
    shift_at: int = 220,
    seed: int = 42,
    obs_noise_std: float = 0.0,
) -> Dict[str, object]:
    """Run Benchmark A (smooth 3-phase curriculum), Benchmark B (abrupt phase
    shift), and Benchmark C (synthetic real-anchor variance retention).
    """

    def make_env() -> NonStationaryCurriculumEnv:
        return NonStationaryCurriculumEnv(p_crit=0.04, obs_noise_std=obs_noise_std, seed=seed)

    # Fit Static RegMix Early (early-phase proxy: first 75 steps) & Full Oracle (steps)
    w_regmix_early = fit_static_regmix_weights(make_env, horizon=75, seed=seed, n_iters=140)
    w_regmix_oracle = fit_static_regmix_weights(make_env, horizon=steps, seed=seed + 1, n_iters=180)
    w_uniform = np.full(6, 1.0 / 6.0, dtype=np.float64)

    policies = [
        ProgressDUCBAdaptiveFloor(
            name="Progress-D-UCB-AdaptiveFloor",
            gamma=0.92,
            c_ucb=0.10,
            beta_temp=12.0,
            p_min=0.045,
            p_probe=0.004,
            tau_learned=0.04,
        ),
        LearnProgressEXP3Floor(
            name="LearnProgress-EXP3-Floor",
            gamma=0.93,
            eta=1.60,
            p_min=0.045,
        ),
        StaticMixturePolicy("Static-RegMix-Oracle", w_regmix_oracle),
        StaticMixturePolicy("Static-Uniform", w_uniform),
        # Four explicitly falsified dead ends:
        RawLossGreedyBandit(name="DeadEnd1-RawLoss-EXP3", gamma=0.93, eta=1.60, p_min=0.01),
        LearnProgressEXP3Floor(
            name="DeadEnd2-Unfloored-EXP3",
            gamma=0.93,
            eta=1.60,
            p_min=0.0,
        ),
        StaticMixturePolicy("DeadEnd3-Static-RegMix-Early", w_regmix_early),
        LearnProgressEXP3Floor(
            name="DeadEnd4-Stationary-EXP3",
            gamma=1.0,
            eta=1.60,
            p_min=0.045,
        ),
    ]

    results: Dict[str, TrajectoryResult] = {}
    for pol in policies:
        results[pol.name] = run_trajectory(make_env(), pol, steps=steps, seed=seed)

    speedup_vs_uniform: Dict[str, float] = {}
    speedup_vs_regmix: Dict[str, float] = {}
    for name, res in results.items():
        speedup_vs_uniform[name] = compute_equivalent_steps_speedup(
            make_env,
            StaticMixturePolicy("Static-Uniform", w_uniform),
            target_loss=res.final_eval_reducible_loss,
            candidate_steps=steps,
            max_baseline_steps=2500,
            seed=seed,
        )
        speedup_vs_regmix[name] = compute_equivalent_steps_speedup(
            make_env,
            StaticMixturePolicy("Static-RegMix-Oracle", w_regmix_oracle),
            target_loss=res.final_eval_reducible_loss,
            candidate_steps=steps,
            max_baseline_steps=2500,
            seed=seed,
        )

    # Benchmark B: Abrupt Mid-Training Phase Shift (shift_at = 220, total = 400)
    def make_shift_env() -> PhaseShiftCurriculumEnv:
        return PhaseShiftCurriculumEnv(
            shift_step=shift_at, p_crit=0.04, obs_noise_std=obs_noise_std, seed=seed
        )

    shift_policies = [
        ProgressDUCBAdaptiveFloor(
            name="Progress-D-UCB-AdaptiveFloor",
            gamma=0.92,
            c_ucb=0.10,
            beta_temp=12.0,
            p_min=0.045,
            p_probe=0.004,
            tau_learned=0.04,
        ),
        LearnProgressEXP3Floor(
            name="LearnProgress-EXP3-Floor",
            gamma=0.93,
            eta=1.60,
            p_min=0.045,
        ),
        LearnProgressEXP3Floor(
            name="DeadEnd4-Stationary-EXP3",
            gamma=1.0,
            eta=1.60,
            p_min=0.045,
        ),
        StaticMixturePolicy("Static-Uniform", w_uniform),
    ]
    shift_results: Dict[str, Dict[str, object]] = {}
    for pol in shift_policies:
        res = run_trajectory(make_shift_env(), pol, steps=shift_steps, seed=seed)
        post_w = res.weight_history[shift_at:, 3] + res.weight_history[shift_at:, 4]
        hits = np.where(post_w >= 0.50)[0]
        lag = int(hits[0]) if len(hits) > 0 else (shift_steps - shift_at)
        shift_results[pol.name] = {
            "result": res,
            "adaptation_lag_steps": lag,
            "post_shift_reasoning_weight": float(np.mean(post_w)),
        }

    # Benchmark C: Synthetic Real-Data Anchor Variance Stability
    var_unanchored, _ = simulate_real_anchor_variance(generations=20, rho=0.891, alpha_real=0.0)
    var_anchored, floor_anchored = simulate_real_anchor_variance(
        generations=20, rho=0.891, alpha_real=0.25
    )

    return {
        "steps": steps,
        "shift_steps": shift_steps,
        "shift_at": shift_at,
        "seed": seed,
        "obs_noise_std": obs_noise_std,
        "w_regmix_early": w_regmix_early,
        "w_regmix_oracle": w_regmix_oracle,
        "results": results,
        "speedup_vs_uniform": speedup_vs_uniform,
        "speedup_vs_regmix": speedup_vs_regmix,
        "shift_results": shift_results,
        "real_anchor": {
            "unanchored_g20_var": float(var_unanchored[-1]),
            "anchored25_g20_var": float(var_anchored[-1]),
            "anchored25_steady_floor": float(floor_anchored),
        },
    }


def print_summary(report: Dict[str, object]) -> None:
    results: Dict[str, TrajectoryResult] = report["results"]  # type: ignore
    sp_unif: Dict[str, float] = report["speedup_vs_uniform"]  # type: ignore
    sp_reg: Dict[str, float] = report["speedup_vs_regmix"]  # type: ignore

    print("=" * 108)
    print(f"Benchmark A: 3-Phase Prerequisite Curriculum (T={report['steps']}, seed={report['seed']}, obs_noise={report['obs_noise_std']})")
    print("=" * 108)
    header = (
        f"{'Policy':<30} | {'Eval Red.L':>10} | {'Reas. Red.L':>11} | "
        f"{'Max Forget':>10} | {'Noise %':>8} | {'vs Unif':>7} | {'vs RegMix':>9}"
    )
    print(header)
    print("-" * len(header))
    for name, res in results.items():
        print(
            f"{name:<30} | {res.final_eval_reducible_loss:>10.4f} | "
            f"{res.final_reasoning_reducible_loss:>11.4f} | "
            f"{res.max_forgetting_nats:>10.4f} | "
            f"{100.0 * res.noise_compute_fraction:>7.2f}% | "
            f"{sp_unif[name]:>6.2f}x | {sp_reg[name]:>8.2f}x"
        )
    print("-" * len(header))

    print("\nPhase Weight Shift (Early -> Mid -> Late) for Key Policies:")
    dom_names = ["web", "world", "code", "math", "longctx", "noise"]
    for name in [
        "Progress-D-UCB-AdaptiveFloor",
        "LearnProgress-EXP3-Floor",
        "Static-RegMix-Oracle",
        "DeadEnd1-RawLoss-EXP3",
        "DeadEnd2-Unfloored-EXP3",
        "DeadEnd3-Static-RegMix-Early",
    ]:
        res = results[name]
        print(f"  {name}:")
        for ph in ("early", "mid", "late"):
            pw = res.phase_weights[ph]
            fmt = ", ".join(f"{d}:{100.0*w:4.1f}%" for d, w in zip(dom_names, pw))
            print(f"    {ph:<5}: {fmt}")

    print("\n" + "=" * 108)
    print(f"Benchmark B: Abrupt Mid-Training Phase Shift (T={report['shift_steps']}, shift_at={report['shift_at']})")
    print("=" * 108)
    sh_hdr = (
        f"{'Policy':<30} | {'Eval Red.L':>10} | {'Reas. Red.L':>11} | "
        f"{'Adapt Lag':>10} | {'Post-Reas %':>11} | {'Max Forget':>10} | {'Noise %':>8}"
    )
    print(sh_hdr)
    print("-" * len(sh_hdr))
    shift_results: Dict[str, Dict[str, object]] = report["shift_results"]  # type: ignore
    for name, entry in shift_results.items():
        res: TrajectoryResult = entry["result"]  # type: ignore
        lag = int(entry["adaptation_lag_steps"])  # type: ignore
        post_w = float(entry["post_shift_reasoning_weight"])  # type: ignore
        print(
            f"{name:<30} | {res.final_eval_reducible_loss:>10.4f} | "
            f"{res.final_reasoning_reducible_loss:>11.4f} | "
            f"{lag:>7d} st | {100.0 * post_w:>10.1f}% | "
            f"{res.max_forgetting_nats:>10.4f} | {100.0 * res.noise_compute_fraction:>7.2f}%"
        )

    ra = report["real_anchor"]  # type: ignore
    print(
        f"\nBenchmark C: Synthetic Real-Anchor Variance (g=20, rho=0.891): "
        f"Unanchored={ra['unanchored_g20_var']:.4f} vs "
        f"Anchored(25%)={ra['anchored25_g20_var']:.4f} "
        f"(exact steady floor={ra['anchored25_steady_floor']:.4f})"
    )


if __name__ == "__main__":
    rep = run_all_benchmarks(steps=450, shift_steps=400, shift_at=220, seed=42, obs_noise_std=0.0)
    print_summary(rep)
    print("\n--- Stress Test: Noisy Loss Observations (obs_noise_std=0.002) ---")
    rep_noisy = run_all_benchmarks(steps=450, shift_steps=400, shift_at=220, seed=42, obs_noise_std=0.002)
    print_summary(rep_noisy)
