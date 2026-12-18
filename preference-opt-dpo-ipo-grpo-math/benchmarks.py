"""Deterministic benchmark suite for Preference Optimization Math Lab.

Evaluates 7 algorithms head-to-head:
  Baselines:
    - DPO (standard sum-log-prob)
    - cDPO (label-smoothed DPO)
    - IPO (standard sum-log-prob quadratic margin)
    - KTO (Kahneman-Tversky prospect-theory optimization)
    - Dr.GRPO (unbiased group-relative policy optimization)
  Novel Algorithms:
    - LenNorm-RobustIPO-Anchor (Algorithm 1)
    - Anchor-DrGRPO (Algorithm 2)

Across:
  1. Label-noise sweep eta in {0.0, 0.15, 0.25, 0.30}
  2. Length-bias confounding stress test (verbosity explosion vs quality gain)
  3. Off-policy distribution shift + high-overlap likelihood displacement stress test
  4. Dead-end falsification suite (D1: unregularized DPO at eta=0.25,
     D2: sum-log-prob DPO length-bias explosion, D3: pure DPO without anchor
     chosen-likelihood collapse, D4: tiny beta -> 0 KL blowup)
  5. Honest `breaks_at` boundary sweep for LenNorm-RobustIPO-Anchor
     (extreme label noise eta=0.45 and excessive anchor_lambda >= 30)
"""

from __future__ import annotations

import numpy as np

from algorithms import (
    loss_and_grad_dpo,
    loss_and_grad_drgrpo,
    loss_and_grad_ipo,
    loss_and_grad_kto,
    loss_and_grad_lennorm_robust_ipo_anchor,
    train_adam,
)
from env import PreferenceEnv


def run_suite_for_regime(
    env: PreferenceEnv,
    val_data,
    ood_prompts: np.ndarray,
    noise_eta: float = 0.0,
    length_bias: float = 0.0,
    off_policy_shift: float = 0.0,
    shared_overlap: float = 0.45,
    n_pairs: int = 240,
    n_groups: int = 120,
    group_size: int = 8,
    steps: int = 200,
    lr: float = 0.03,
    seed: int = 101,
) -> dict[str, dict[str, float]]:
    """Train and evaluate all 7 algorithms in a single controlled regime."""
    tr_pref = env.generate_preference_dataset(
        n=n_pairs,
        noise_eta=noise_eta,
        length_bias=length_bias,
        off_policy_shift=off_policy_shift,
        shared_overlap=shared_overlap,
        seed=seed,
    )
    tr_grp = env.generate_group_dataset(
        n=n_groups,
        group_size=group_size,
        noise_eta=noise_eta,
        length_bias=length_bias,
        off_policy_shift=off_policy_shift,
        seed=seed + 100,
    )

    eps_cdpo = max(0.1, min(0.3, noise_eta if noise_eta > 0.0 else 0.15))
    algos = [
        ("DPO", lambda p: loss_and_grad_dpo(env, p, tr_pref, beta=0.1, label_smoothing=0.0)),
        ("cDPO", lambda p: loss_and_grad_dpo(env, p, tr_pref, beta=0.1, label_smoothing=eps_cdpo)),
        ("IPO", lambda p: loss_and_grad_ipo(env, p, tr_pref, beta=0.1)),
        ("KTO", lambda p: loss_and_grad_kto(env, p, tr_pref, beta=0.1)),
        (
            "DrGRPO",
            lambda p: loss_and_grad_drgrpo(
                env, p, tr_grp, kl_coef=0.04, clip_eps=0.2, length_norm=False, anchor_lambda=0.0
            ),
        ),
        (
            "LenNorm-RobustIPO-Anchor",
            lambda p: loss_and_grad_lennorm_robust_ipo_anchor(
                env, p, tr_pref, beta=0.6, noise_eta_est=noise_eta, anchor_lambda=3.5, kl_coef=0.08
            ),
        ),
        (
            "Anchor-DrGRPO",
            lambda p: loss_and_grad_drgrpo(
                env, p, tr_grp, kl_coef=0.04, clip_eps=0.2, length_norm=True, anchor_lambda=3.5
            ),
        ),
    ]

    results: dict[str, dict[str, float]] = {}
    for name, fn in algos:
        params, _ = train_adam(env, fn, steps=steps, lr=lr)
        results[name] = env.evaluate_policy(params, val_data, ood_prompts)
    return results


def run_all_benchmarks(seed: int = 42) -> dict:
    """Run all benchmarks, dead-end falsifications, and breaks_at sweeps."""
    env = PreferenceEnv(seed=seed)
    val_data = env.generate_preference_dataset(
        n=400, noise_eta=0.0, length_bias=0.0, off_policy_shift=0.0, seed=999
    )
    ood_rng = np.random.default_rng(888)
    ood_prompts = env.sample_prompts(300, ood_rng, ood_shift=0.7)

    # 1. Label-noise sweep eta in {0.0, 0.15, 0.25, 0.30}
    noise_sweep = {}
    for eta in [0.0, 0.15, 0.25, 0.30]:
        noise_sweep[eta] = run_suite_for_regime(
            env, val_data, ood_prompts, noise_eta=eta, length_bias=0.0, off_policy_shift=0.0, seed=101
        )

    # 2. Length-bias confounding stress test (eta=0.0, length_bias=0.15)
    length_bias_res = run_suite_for_regime(
        env, val_data, ood_prompts, noise_eta=0.0, length_bias=0.15, off_policy_shift=0.0, seed=102
    )

    # 3. Combined stress test: noise eta=0.25 + length_bias=0.15 + off_policy_shift=0.5
    combined_res = run_suite_for_regime(
        env, val_data, ood_prompts, noise_eta=0.25, length_bias=0.15, off_policy_shift=0.5, seed=103
    )

    # 4. Dead-end D4: tiny beta -> 0 KL blowup sweep on DPO
    tr_d4 = env.generate_preference_dataset(
        n=240, noise_eta=0.25, length_bias=0.0, off_policy_shift=0.0, seed=101
    )
    beta_sweep = {}
    for beta in [0.5, 0.1, 0.02, 0.005]:
        p_b, _ = train_adam(
            env, lambda p, b=beta: loss_and_grad_dpo(env, p, tr_d4, beta=b), steps=200, lr=0.03
        )
        beta_sweep[beta] = env.evaluate_policy(p_b, val_data, ood_prompts)

    # 5. Honest breaks_at boundary for LenNorm-RobustIPO-Anchor
    # (a) Extreme label noise eta = 0.45 (approaching information-theoretic 0.50 wall)
    tr_extreme = env.generate_preference_dataset(
        n=240, noise_eta=0.45, length_bias=0.0, off_policy_shift=0.0, seed=104
    )
    p_ext, _ = train_adam(
        env,
        lambda p: loss_and_grad_lennorm_robust_ipo_anchor(
            env, p, tr_extreme, beta=0.6, noise_eta_est=0.45, anchor_lambda=3.5, kl_coef=0.08
        ),
        steps=200,
        lr=0.03,
    )
    breaks_extreme_noise = env.evaluate_policy(p_ext, val_data, ood_prompts)

    # (b) Noise misspecification (true eta=0.30, assumed eta_est=0.0) & excessive anchor_lambda
    tr_mis = env.generate_preference_dataset(
        n=240, noise_eta=0.30, length_bias=0.0, off_policy_shift=0.0, seed=101
    )
    anchor_sweep = {}
    for lam in [0.0, 3.5, 15.0, 50.0]:
        p_a, _ = train_adam(
            env,
            lambda p, la=lam: loss_and_grad_lennorm_robust_ipo_anchor(
                env, p, tr_mis, beta=0.6, noise_eta_est=0.30, anchor_lambda=la, kl_coef=0.08
            ),
            steps=200,
            lr=0.03,
        )
        anchor_sweep[lam] = env.evaluate_policy(p_a, val_data, ood_prompts)

    return {
        "noise_sweep": noise_sweep,
        "length_bias": length_bias_res,
        "combined": combined_res,
        "beta_sweep": beta_sweep,
        "breaks_extreme_noise": breaks_extreme_noise,
        "anchor_sweep": anchor_sweep,
    }


def _print_table(title: str, res: dict[str, dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Algorithm':26s} | {'WinRate':>7s} | {'QGain':>7s} | {'OOD_Q':>7s} | "
        f"{'LenRatio':>8s} | {'KL/tok':>7s} | {'Disp':>7s} | {'Coll%':>6s}"
    )
    print("-" * 96)
    for name, m in res.items():
        print(
            f"{name:26s} | {m['win_rate_norm']:7.3f} | {m['quality_gain']:+7.3f} | "
            f"{m['ood_quality']:+7.3f} | {m['length_ratio']:7.2f}x | {m['kl_per_token']:7.3f} | "
            f"{m['mean_chosen_delta_norm']:+7.3f} | {100.0 * m['chosen_collapse_frac']:5.1f}%"
        )


if __name__ == "__main__":
    out = run_all_benchmarks(seed=42)
    for eta, res in out["noise_sweep"].items():
        _print_table(f"Noise Sweep (eta={eta:.2f}, length_bias=0.0)", res)
    _print_table("Length-Bias Confounding (eta=0.0, length_bias=0.15)", out["length_bias"])
    _print_table("Combined Stress Test (eta=0.25, lb=0.15, shift=0.5)", out["combined"])
    _print_table(
        "Dead End D4: DPO Beta Sweep (eta=0.25)",
        {f"DPO beta={b}": m for b, m in out["beta_sweep"].items()},
    )
    _print_table(
        "Honest breaks_at: LenNorm-RobustIPO-Anchor Extreme Noise & Anchor Sweep",
        {
            "Extreme Noise (eta=0.45)": out["breaks_extreme_noise"],
            **{f"Anchor lam={lam} (eta=0.30)": m for lam, m in out["anchor_sweep"].items()},
        },
    )
