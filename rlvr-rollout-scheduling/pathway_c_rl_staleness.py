"""Pathway C: Off-Policy Staleness Cliff & GRPO Zero-Advantage Collapse Lab.

Runnable numerical RLVR policy optimization experiments:
1. Experiment C1: Off-policy staleness tau in {0, 1, 2, 4, 8, 16} across four GRPO update
   rules (Unclipped Naive, PPO/GRPO Clipped IS, DAPO Clip-Higher, Sequence-Level IS) +
   StreamRL mixed-policy partial rollouts. Pinpoints the exact staleness cliff tau*.
2. Experiment C2: GRPO zero-advantage collapse (P_zero(p, G) = p^G + (1-p)^G), dynamic
   resampling compute-tax cliff, adaptive-G curriculum allocation, and Dr. GRPO length-bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


def softmax_last(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def log_softmax_last(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


@dataclass
class RLVRTaskSpec:
    """Multi-step verifiable reasoning policy environment."""
    n_prompts: int = 32
    horizon: int = 8
    n_actions: int = 6
    group_size: int = 8
    n_steps: int = 120
    lr: float = 0.85
    kl_beta: float = 0.008
    inner_epochs: int = 2


def make_rlvr_task(spec: RLVRTaskSpec, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct target reasoning paths, difficulty thresholds, and initial policy logits."""
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, spec.n_actions, size=(spec.n_prompts, spec.horizon))
    req_matches = rng.choice([3, 4, 5, 6], size=spec.n_prompts, p=[0.20, 0.35, 0.30, 0.15])

    init_logits = rng.normal(0.0, 0.25, size=(spec.n_prompts, spec.horizon, spec.n_actions))
    for m in range(spec.n_prompts):
        for h in range(spec.horizon):
            init_logits[m, h, targets[m, h]] += 0.65
    return targets, req_matches, init_logits


def eval_policy_exact_pass_rate(
    logits: np.ndarray,
    targets: np.ndarray,
    req_matches: np.ndarray,
    rng: np.random.Generator,
    n_mc: int = 96,
) -> float:
    """Estimate Pass@1 across all prompts via vectorized Monte Carlo."""
    probs = softmax_last(logits)
    M, H, _ = probs.shape
    p_hit = probs[np.arange(M)[:, None], np.arange(H)[None, :], targets]
    hits = (rng.random((M, n_mc, H)) < p_hit[:, None, :]).sum(axis=-1)
    return float(np.mean(hits >= req_matches[:, None]))


def analytical_kl(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    """Mean per-token KL(p || q) across all prompts and steps."""
    log_p = log_softmax_last(logits_p)
    log_q = log_softmax_last(logits_q)
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(kl))


def analytical_entropy(logits: np.ndarray) -> float:
    log_p = log_softmax_last(logits)
    p = np.exp(log_p)
    return float(np.mean(-np.sum(p * log_p, axis=-1)))


def run_grpo_staleness_trial(
    spec: RLVRTaskSpec,
    tau: int,
    update_mode: str = "ppo_clip",
    partial_rollout_mix: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    """Run one GRPO optimization trajectory at fixed off-policy staleness `tau`."""
    targets, req_matches, init_logits = make_rlvr_task(spec, seed=seed)
    rng = np.random.default_rng(seed + 1000)

    M, H, A = init_logits.shape
    G = spec.group_size
    theta = init_logits.copy()
    theta_ref = init_logits.copy()
    history: List[np.ndarray] = [theta.copy()]

    reward_curve: List[float] = []
    kl_offpolicy_curve: List[float] = []
    kl_ref_curve: List[float] = []
    ess_curve: List[float] = []
    clip_frac_curve: List[float] = []
    entropy_curve: List[float] = []
    zero_adv_frac_curve: List[float] = []

    steps_to_80 = None
    m_idx = np.arange(M)[:, None, None]
    h_idx = np.arange(H)[None, None, :]

    for step in range(spec.n_steps):
        old_idx = max(0, len(history) - 1 - tau)
        theta_old = history[old_idx]

        if partial_rollout_mix and tau > 0:
            theta_beh = theta.copy()
            theta_beh[:, : H // 2, :] = theta_old[:, : H // 2, :]
        else:
            theta_beh = theta_old

        probs_beh = softmax_last(theta_beh)
        logp_beh = log_softmax_last(theta_beh)

        # Sample G rollouts per prompt from behavior policy pi_{theta_beh}
        cdf = np.cumsum(probs_beh, axis=-1)
        u = rng.random((M, G, H, 1))
        actions = np.argmax(u < cdf[:, None, :, :], axis=-1)

        matches = (actions == targets[:, None, :]).sum(axis=-1)
        rewards = (matches >= req_matches[:, None]).astype(np.float64)

        mean_r = np.mean(rewards, axis=1, keepdims=True)
        std_r = np.std(rewards, axis=1, keepdims=True)
        zero_adv_frac_curve.append(float(np.mean(std_r[:, 0] < 1e-8)))
        adv = np.where(std_r > 1e-8, (rewards - mean_r) / (std_r + 1e-8), 0.0)
        adv_exp = adv[:, :, None]

        lp_beh_act = logp_beh[m_idx, h_idx, actions]
        logp_ref = log_softmax_last(theta_ref)

        # Measure pre-update off-policy diagnostics
        logp_cur0 = log_softmax_last(theta)
        kl_off_step = analytical_kl(theta, theta_beh)

        step_ess = []
        step_clip = []
        for _ in range(spec.inner_epochs):
            logp_cur = log_softmax_last(theta)
            probs_cur = np.exp(logp_cur)
            lp_cur_act = logp_cur[m_idx, h_idx, actions]

            log_ratio_tok = np.clip(lp_cur_act - lp_beh_act, -12.0, 12.0)
            ratio_tok = np.exp(log_ratio_tok)

            if update_mode == "seq_is_clip":
                log_ratio_seq = np.clip(np.sum(log_ratio_tok, axis=-1, keepdims=True), -15.0, 15.0)
                ratio = np.broadcast_to(np.exp(log_ratio_seq), (M, G, H))
                eps_lo, eps_hi = 0.20, 0.20
            elif update_mode == "dapo_clip_higher":
                ratio = ratio_tok
                eps_lo, eps_hi = 0.20, 0.28
            elif update_mode == "ppo_clip":
                ratio = ratio_tok
                eps_lo, eps_hi = 0.20, 0.20
            elif update_mode == "unclipped_naive":
                ratio = ratio_tok
                eps_lo, eps_hi = 1e6, 1e6
            else:
                raise ValueError(f"Unknown update_mode: {update_mode}")

            w_flat = ratio.reshape(-1)
            ess_frac = float((np.sum(w_flat) ** 2) / max(len(w_flat) * np.sum(w_flat ** 2), 1e-12))
            step_ess.append(ess_frac)

            if update_mode == "unclipped_naive":
                # Raw importance-weighted PG without clipping (capped only at 100 to prevent NaN)
                eff_weight = np.clip(ratio, 0.0, 100.0) * adv_exp
                clipped = np.zeros_like(ratio, dtype=bool)
            else:
                clipped_hi = (adv_exp > 0) & (ratio > 1.0 + eps_hi)
                clipped_lo = (adv_exp < 0) & (ratio < 1.0 - eps_lo)
                clipped = clipped_hi | clipped_lo
                eff_weight = np.where(clipped, 0.0, ratio * adv_exp)

            step_clip.append(float(np.mean(clipped)))

            grad = np.zeros_like(theta)
            for g in range(G):
                np.add.at(grad, (np.arange(M)[:, None], np.arange(H)[None, :], actions[:, g, :]), eff_weight[:, g, :])
            sum_w = np.sum(eff_weight, axis=1, keepdims=True)
            grad -= np.transpose(sum_w, (0, 2, 1)) * probs_cur
            grad /= float(G)

            if spec.kl_beta > 0:
                kl_term = logp_cur - logp_ref
                expected_kl = np.sum(probs_cur * kl_term, axis=-1, keepdims=True)
                grad -= spec.kl_beta * probs_cur * (kl_term - expected_kl)

            # Per-prompt gradient norm clipping (relaxed on unclipped_naive to expose divergence)
            max_norm = 40.0 if update_mode == "unclipped_naive" else 4.0
            gn = float(np.linalg.norm(grad))
            if gn > max_norm:
                grad *= max_norm / gn

            theta = np.clip(theta + spec.lr * grad, -15.0, 15.0)

        history.append(theta.copy())

        # Evaluate true on-policy pass rate every 5 steps (and at final step) for clean learning curve
        if step % 5 == 0 or step == spec.n_steps - 1:
            true_pr = eval_policy_exact_pass_rate(theta, targets, req_matches, rng, n_mc=64)
        else:
            true_pr = reward_curve[-1] if reward_curve else float(np.mean(rewards))

        reward_curve.append(true_pr)
        kl_offpolicy_curve.append(kl_off_step)
        kl_ref_curve.append(analytical_kl(theta, theta_ref))
        ess_curve.append(float(np.mean(step_ess)))
        clip_frac_curve.append(float(np.mean(step_clip)))
        entropy_curve.append(analytical_entropy(theta))
        if steps_to_80 is None and true_pr >= 0.80:
            steps_to_80 = step + 1

    final_pass1 = eval_policy_exact_pass_rate(theta, targets, req_matches, rng, n_mc=192)
    return {
        "tau": tau,
        "update_mode": update_mode,
        "partial_rollout_mix": partial_rollout_mix,
        "final_pass1": final_pass1,
        "peak_pass1": float(np.max(reward_curve)),
        "steps_to_80": steps_to_80 if steps_to_80 is not None else spec.n_steps,
        "reached_80": steps_to_80 is not None,
        "mean_kl_offpolicy": float(np.mean(kl_offpolicy_curve[10:])),
        "max_kl_offpolicy": float(np.max(kl_offpolicy_curve)),
        "final_kl_ref": float(kl_ref_curve[-1]),
        "mean_ess_frac": float(np.mean(ess_curve[10:])),
        "min_ess_frac": float(np.min(ess_curve[10:])),
        "mean_clip_frac": float(np.mean(clip_frac_curve[10:])),
        "final_entropy": float(entropy_curve[-1]),
        "mean_zero_adv_frac": float(np.mean(zero_adv_frac_curve)),
        "reward_curve": reward_curve,
    }


def zero_advantage_collapse_analysis() -> Dict[str, object]:
    """Analytical + empirical study of GRPO zero-advantage collapse and remedies."""
    from scipy.stats import beta as beta_dist

    p_grid = np.linspace(1e-4, 1.0 - 1e-4, 2000)
    regimes = [
        ("early_rl_hard", 0.8, 4.0),
        ("mid_rl_balanced", 1.5, 1.5),
        ("late_rl_saturated", 4.5, 0.8),
        ("bimodal_polarized", 0.4, 0.4),
    ]
    analytical_rows = []
    for name, a, b in regimes:
        pdf = beta_dist.pdf(p_grid, a, b)
        pdf /= np.trapezoid(pdf, p_grid)
        for g in [4, 8, 16, 32]:
            p_zero = p_grid**g + (1.0 - p_grid) ** g
            exp_p_zero = float(np.trapezoid(pdf * p_zero, p_grid))
            dapo_oversample_tax = 1.0 / max(1.0 - exp_p_zero, 1e-6)
            analytical_rows.append({
                "regime": name,
                "mean_p": a / (a + b),
                "G": g,
                "zero_adv_collapse_pct": 100.0 * exp_p_zero,
                "active_signal_pct": 100.0 * (1.0 - exp_p_zero),
                "dapo_rollout_tax_mult": dapo_oversample_tax,
            })

    # Live GRPO remedy comparison on a polarized RLVR task (easy + medium + hard prompts)
    spec = RLVRTaskSpec(n_prompts=48, horizon=8, n_actions=6, group_size=8, n_steps=80, lr=0.75, kl_beta=0.008)
    remedy_results = []
    for remedy in ["fixed_G8", "fixed_G16", "dapo_dynamic_resample", "adaptive_G_curriculum"]:
        pass_finals, hard_pass_finals, total_rollouts_list, eff_grad_fracs = [], [], [], []
        for seed in [11, 22, 33]:
            targets, req_matches, init_logits = make_rlvr_task(spec, seed=seed)
            # Polarize: 16 very easy (req=2), 16 medium (req=4), 16 very hard (req=6)
            req_matches[:16] = 2
            req_matches[16:32] = 4
            req_matches[32:] = 6
            rng = np.random.default_rng(seed + 500)
            M, H, A = init_logits.shape
            theta = init_logits.copy()
            theta_ref = init_logits.copy()
            ema_p = np.full(M, 0.5)
            total_rollouts = 0
            active_fracs = []

            for _ in range(spec.n_steps):
                probs = softmax_last(theta)
                logp = log_softmax_last(theta)
                logp_ref = log_softmax_last(theta_ref)
                cdf = np.cumsum(probs, axis=-1)

                grad = np.zeros_like(theta)
                active_prompts = 0

                if remedy in ("fixed_G8", "fixed_G16"):
                    G = 8 if remedy == "fixed_G8" else 16
                    u = rng.random((M, G, H, 1))
                    actions = np.argmax(u < cdf[:, None, :, :], axis=-1)
                    rewards = ((actions == targets[:, None, :]).sum(axis=-1) >= req_matches[:, None]).astype(np.float64)
                    total_rollouts += M * G
                    mean_r = rewards.mean(axis=1, keepdims=True)
                    std_r = rewards.std(axis=1, keepdims=True)
                    active_prompts = int(np.sum(std_r[:, 0] > 1e-8))
                    adv = np.where(std_r > 1e-8, (rewards - mean_r) / (std_r + 1e-8), 0.0)
                    for g in range(G):
                        np.add.at(grad, (np.arange(M)[:, None], np.arange(H)[None, :], actions[:, g, :]), adv[:, g, None])
                    grad -= np.sum(adv, axis=1)[:, None, None] * probs
                    grad /= float(G)

                elif remedy == "dapo_dynamic_resample":
                    G = 8
                    for m in range(M):
                        for _attempt in range(3):
                            u = rng.random((G, H, 1))
                            act = np.argmax(u < cdf[m][None, :, :], axis=-1)
                            rew = ((act == targets[m][None, :]).sum(axis=-1) >= req_matches[m]).astype(np.float64)
                            total_rollouts += G
                            s = rew.std()
                            if s > 1e-8:
                                active_prompts += 1
                                a_vec = (rew - rew.mean()) / (s + 1e-8)
                                for g in range(G):
                                    grad[m, np.arange(H), act[g]] += a_vec[g] / float(G)
                                grad[m] -= (np.sum(a_vec) / float(G)) * probs[m]
                                break

                elif remedy == "adaptive_G_curriculum":
                    # Skip saturated (ema_p > 0.92) prompts; G=6 on mid-difficulty, G=14 on frontier
                    for m in range(M):
                        if ema_p[m] > 0.92 and rng.random() < 0.85:
                            continue
                        G_m = 6 if (0.25 <= ema_p[m] <= 0.75) else 14
                        u = rng.random((G_m, H, 1))
                        act = np.argmax(u < cdf[m][None, :, :], axis=-1)
                        rew = ((act == targets[m][None, :]).sum(axis=-1) >= req_matches[m]).astype(np.float64)
                        total_rollouts += G_m
                        ema_p[m] = 0.70 * ema_p[m] + 0.30 * float(rew.mean())
                        s = rew.std()
                        if s > 1e-8:
                            active_prompts += 1
                            a_vec = (rew - rew.mean()) / (s + 1e-8)
                            for g in range(G_m):
                                grad[m, np.arange(H), act[g]] += a_vec[g] / float(G_m)
                            grad[m] -= (np.sum(a_vec) / float(G_m)) * probs[m]

                active_fracs.append(active_prompts / float(M))
                kl_term = logp - logp_ref
                grad -= spec.kl_beta * probs * (kl_term - np.sum(probs * kl_term, axis=-1, keepdims=True))
                gn = float(np.linalg.norm(grad))
                if gn > 4.0:
                    grad *= 4.0 / gn
                theta = np.clip(theta + spec.lr * grad, -15.0, 15.0)

            pass_finals.append(eval_policy_exact_pass_rate(theta, targets, req_matches, rng, n_mc=192))
            hard_pass_finals.append(
                eval_policy_exact_pass_rate(theta[32:], targets[32:], req_matches[32:], rng, n_mc=192)
            )
            total_rollouts_list.append(total_rollouts)
            eff_grad_fracs.append(float(np.mean(active_fracs)))

        remedy_results.append({
            "remedy": remedy,
            "final_pass1": float(np.mean(pass_finals)),
            "hard_subset_pass1": float(np.mean(hard_pass_finals)),
            "mean_active_prompt_pct": 100.0 * float(np.mean(eff_grad_fracs)),
            "total_rollouts": float(np.mean(total_rollouts_list)),
            "rollouts_relative_to_G8": float(np.mean(total_rollouts_list)) / (spec.n_steps * spec.n_prompts * 8),
        })

    short_len, long_len, l_max = 1024, 32768, 32768
    return {
        "analytical_collapse": analytical_rows,
        "remedy_comparison": remedy_results,
        "length_bias": {
            "short_len": short_len,
            "long_len": long_len,
            "standard_grpo_per_tok_grad_ratio": (1.0 / short_len) / (1.0 / long_len),
            "dr_grpo_per_tok_grad_ratio": (1.0 / l_max) / (1.0 / l_max),
        },
    }


def run_pathway_c_experiments() -> Dict[str, object]:
    """Run all Pathway C experiments (multi-seed staleness cliff + zero-advantage collapse)."""
    spec = RLVRTaskSpec(
        n_prompts=32, horizon=8, n_actions=6, group_size=8, n_steps=120, lr=0.85, kl_beta=0.008, inner_epochs=2
    )
    seeds = [10, 20, 30, 40]
    taus = [0, 1, 2, 4, 8, 16]

    staleness_rows = []
    for mode in ["unclipped_naive", "ppo_clip", "dapo_clip_higher", "seq_is_clip"]:
        for tau in taus:
            trials = [run_grpo_staleness_trial(spec, tau, update_mode=mode, seed=s) for s in seeds]
            staleness_rows.append({
                "update_mode": mode,
                "tau": tau,
                "final_pass1": float(np.mean([t["final_pass1"] for t in trials])),
                "std_pass1": float(np.std([t["final_pass1"] for t in trials])),
                "steps_to_80": float(np.mean([t["steps_to_80"] for t in trials])),
                "reached_80_frac": float(np.mean([1.0 if t["reached_80"] else 0.0 for t in trials])),
                "mean_kl_offpolicy": float(np.mean([t["mean_kl_offpolicy"] for t in trials])),
                "max_kl_offpolicy": float(np.mean([t["max_kl_offpolicy"] for t in trials])),
                "mean_ess_frac": float(np.mean([t["mean_ess_frac"] for t in trials])),
                "min_ess_frac": float(np.mean([t["min_ess_frac"] for t in trials])),
                "mean_clip_frac": float(np.mean([t["mean_clip_frac"] for t in trials])),
                "final_entropy": float(np.mean([t["final_entropy"] for t in trials])),
            })

    partial_mix_rows = []
    for tau in [1, 2, 4, 8, 16]:
        trials = [
            run_grpo_staleness_trial(spec, tau, update_mode="ppo_clip", partial_rollout_mix=True, seed=s)
            for s in seeds
        ]
        partial_mix_rows.append({
            "update_mode": "streamrl_partial_mix_ppo",
            "tau": tau,
            "final_pass1": float(np.mean([t["final_pass1"] for t in trials])),
            "steps_to_80": float(np.mean([t["steps_to_80"] for t in trials])),
            "mean_kl_offpolicy": float(np.mean([t["mean_kl_offpolicy"] for t in trials])),
            "mean_ess_frac": float(np.mean([t["mean_ess_frac"] for t in trials])),
            "mean_clip_frac": float(np.mean([t["mean_clip_frac"] for t in trials])),
        })

    zero_adv = zero_advantage_collapse_analysis()

    return {
        "staleness_sweep": staleness_rows,
        "partial_mix_sweep": partial_mix_rows,
        "zero_advantage_lab": zero_adv,
    }


if __name__ == "__main__":
    res = run_pathway_c_experiments()
    print("=== Pathway C1: Off-Policy Staleness Cliff (4-seed mean, H=8, G=8) ===")
    for r in res["staleness_sweep"]:
        print(
            f"{r['update_mode']:18s} | tau={r['tau']:2d} | Pass@1={r['final_pass1']*100:5.1f}% "
            f"| steps->80%={r['steps_to_80']:5.1f} | KL_off={r['mean_kl_offpolicy']:.4f} "
            f"| ESS={r['mean_ess_frac']*100:5.1f}% | clip={r['mean_clip_frac']*100:4.1f}%"
        )
    print("\n=== Pathway C1b: StreamRL Mixed-Policy Partial Rollout (PPO Clip) ===")
    for r in res["partial_mix_sweep"]:
        print(
            f"{r['update_mode']:25s} | tau={r['tau']:2d} | Pass@1={r['final_pass1']*100:5.1f}% "
            f"| steps->80%={r['steps_to_80']:5.1f} | KL_off={r['mean_kl_offpolicy']:.4f} "
            f"| ESS={r['mean_ess_frac']*100:5.1f}% | clip={r['mean_clip_frac']*100:4.1f}%"
        )
    print("\n=== Pathway C2: Zero-Advantage Collapse Remedies ===")
    for r in res["zero_advantage_lab"]["remedy_comparison"]:
        print(
            f"{r['remedy']:24s} | Pass@1={r['final_pass1']*100:5.1f}% (Hard={r['hard_subset_pass1']*100:5.1f}%) "
            f"| active_prompts={r['mean_active_prompt_pct']:5.1f}% "
            f"| rollout_cost={r['rollouts_relative_to_G8']:.2f}x"
        )
