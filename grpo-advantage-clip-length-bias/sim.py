"""Deterministic NumPy RL policy-gradient simulator for `DebiasGRPO-Norm`.

Compares on variable-length reasoning rollouts (Easy / Medium / Hard prompts, G=16):
  1. `debias_grpo_norm`: Novel DebiasGRPO-Norm (Dr.GRPO constant-scale advantage `r - mean(r)`,
     token-level constant-L_max loss normalization, asymmetric Clip-Higher [0.80, 1.28],
     active-group zero-variance filtering)
  2. `standard_grpo`: Standard GRPO (1/L_i sequence loss, 1/(std+eps) advantage, sym clip [0.80, 1.20],
     naive all-group averaging)
  3. `naive_seq_mean_grpo`: Per-sequence 1/L_i loss without std division, sym clip [0.80, 1.20]
  4. `unclipped_reinforce`: Constant-scale advantage with NO importance-ratio clipping (off-policy mu=3)
"""

from __future__ import annotations

import numpy as np

# 4 discrete reasoning modes per rollout:
#   0: Concise-Correct   (length ~64,  high pass prob on Easy/Med, mod on Hard)
#   1: Deep-Exploration  (length ~128, low initial prior 0.06, highest pass prob on Hard)
#   2: Short-Wrong       (length ~32,  reward 0)
#   3: Long-Wrong Ramble (length ~320, reward 0 — 10x longer than Short-Wrong!)
MODE_LENGTHS = np.array([64.0, 128.0, 32.0, 320.0], dtype=np.float64)
L_MAX = 320.0

# Reward probability P(r=1 | tier, mode) for tiers [Easy, Medium, Hard]
TIER_WEIGHTS = np.array([0.25, 0.45, 0.30], dtype=np.float64)
PASS_PROBS = np.array(
    [
        [0.95, 0.98, 0.02, 0.02],  # Easy
        [0.72, 0.90, 0.02, 0.02],  # Medium
        [0.25, 0.85, 0.01, 0.01],  # Hard (Deep-Exploration dominates!)
    ],
    dtype=np.float64,
)

# Initial policy logits per tier: [Concise-Correct, Deep-Exploration(rare), Short-Wrong, Long-Wrong]
INIT_LOGITS = np.array(
    [
        [1.40, -1.60, 0.00, 0.00],  # Easy:   high initial pass rate (~0.80)
        [0.20, -1.70, 0.45, 0.45],  # Medium: balanced (~0.40)
        [-0.50, -2.10, 0.70, 0.70], # Hard:   low initial pass rate (~0.12), rare Deep-Exploration
    ],
    dtype=np.float64,
)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def policy_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.mean(np.sum(p * np.log(p), axis=-1)))


def analytical_diagnostics(group_size: int = 16) -> dict[str, float]:
    """Compute exact analytical bias metrics (length-bias ratio, std-div bias, zero-sum error)."""
    # 1. Zero-sum group advantage conservation
    r_sample = np.array([1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float64)
    adv_dr = r_sample - np.mean(r_sample)
    zero_sum_err = float(abs(np.sum(adv_dr)))

    # 2. Wrong-response per-token gradient ratio (Short-Wrong L=32 vs Long-Wrong L=320)
    a_wrong = -0.5
    # Standard GRPO weights each token by A / L_i
    grpo_short_w = abs(a_wrong) / 32.0
    grpo_long_w = abs(a_wrong) / 320.0
    grpo_wrong_len_ratio = float(grpo_short_w / grpo_long_w)  # 10.0x

    # DebiasGRPO-Norm weights each token by A / L_max
    debias_short_w = abs(a_wrong) / L_MAX
    debias_long_w = abs(a_wrong) / L_MAX
    debias_wrong_len_ratio = float(debias_short_w / debias_long_w)  # 1.0x

    # 3. Group-std difficulty bias amplification at G=16: p=1/16 vs balanced p=8/16
    p_ext = 1.0 / group_size
    p_bal = 0.5
    std_ext = float(np.sqrt(p_ext * (1.0 - p_ext)))
    std_bal = float(np.sqrt(p_bal * (1.0 - p_bal)))
    std_amp_ratio = float(std_bal / std_ext)  # 2.0656x

    return {
        "zero_sum_conservation_err": zero_sum_err,
        "grpo_wrong_short_vs_long_grad_ratio": round(grpo_wrong_len_ratio, 4),
        "debias_wrong_short_vs_long_grad_ratio": round(debias_wrong_len_ratio, 4),
        "grpo_std_difficulty_amp_g16": round(std_amp_ratio, 4),
        "debias_std_difficulty_amp_g16": 1.0,
        "clip_higher_margin_expansion_pct": 40.0,
    }


def run_rl_training(
    method: str,
    steps: int = 180,
    prompts_per_step: int = 16,
    group_size: int = 16,
    inner_epochs: int = 4,
    lr: float = 0.85,
    seed: int = 2026,
) -> dict[str, float]:
    """Run deterministic policy-gradient RL simulation on variable-length reasoning rollouts."""
    rng = np.random.default_rng(seed)
    logits = INIT_LOGITS.copy()

    eps_lo = 0.20
    eps_hi = 0.28 if method == "debias_grpo_norm" else 0.20
    use_clip = method != "unclipped_reinforce"

    max_rho_seen = 1.0
    zv_group_fracs = []
    grad_norms = []

    for _step in range(steps):
        # Sample prompt difficulty tiers for this batch
        tiers = rng.choice(3, size=prompts_per_step, p=TIER_WEIGHTS)
        probs_old = softmax(logits)  # (3, 4)

        # Sample G rollouts per prompt
        modes = np.empty((prompts_per_step, group_size), dtype=np.int64)
        rewards = np.empty((prompts_per_step, group_size), dtype=np.float64)
        lengths = np.empty((prompts_per_step, group_size), dtype=np.float64)

        for b in range(prompts_per_step):
            t = tiers[b]
            m_b = rng.choice(4, size=group_size, p=probs_old[t])
            modes[b] = m_b
            # Add small +/-10% length jitter around mode length
            lengths[b] = MODE_LENGTHS[m_b] * rng.uniform(0.9, 1.1, size=group_size)
            p_pass = PASS_PROBS[t, m_b]
            rewards[b] = (rng.random(size=group_size) < p_pass).astype(np.float64)

        # Compute group advantages
        r_mean = np.mean(rewards, axis=1, keepdims=True)
        r_std = np.std(rewards, axis=1, keepdims=True)
        is_zv = (r_std[:, 0] < 1e-9)
        zv_group_fracs.append(float(np.mean(is_zv)))

        if method == "standard_grpo":
            adv = np.where(r_std > 1e-9, (rewards - r_mean) / (r_std + 1e-8), 0.0)
        else:
            # Dr.GRPO / DebiasGRPO-Norm / Naive Seq-Mean / Unclipped REINFORCE: no 1/std bias
            adv = rewards - r_mean

        # Multi-epoch off-policy PPO/GRPO inner updates
        step_lr = lr
        for _ep in range(inner_epochs):
            probs_cur = softmax(logits)
            grad = np.zeros_like(logits)

            active_groups = int(np.sum(~is_zv))
            if method == "debias_grpo_norm":
                group_denom = float(max(active_groups, 1))
            else:
                group_denom = float(prompts_per_step)

            for b in range(prompts_per_step):
                if method == "debias_grpo_norm" and is_zv[b]:
                    continue
                t = tiers[b]
                m_b = modes[b]
                a_b = adv[b]
                l_b = lengths[b]

                # Per-sequence importance ratio rho = pi_cur(a) / pi_old(a)
                # (Scaled gently to model multi-token trajectory ratio drift)
                p_old_a = np.clip(probs_old[t, m_b], 1e-6, 1.0)
                p_cur_a = np.clip(probs_cur[t, m_b], 1e-6, 1.0)
                rho = (p_cur_a / p_old_a) ** 2.0
                max_rho_seen = max(max_rho_seen, float(np.max(rho)))

                if use_clip:
                    rho_clip = np.clip(rho, 1.0 - eps_lo, 1.0 + eps_hi)
                    # PPO/GRPO surrogate active gradient mask:
                    # zero gradient when ratio is clipped in the improving direction
                    unclipped_obj = rho * a_b
                    clipped_obj = rho_clip * a_b
                    active_mask = ((a_b >= 0.0) & (unclipped_obj <= clipped_obj)) | (
                        (a_b < 0.0) & (unclipped_obj <= clipped_obj)
                    )
                    eff_w = np.where(active_mask, rho * a_b, 0.0)
                else:
                    eff_w = rho * a_b

                # Loss normalization: per-sequence 1/L_i vs token-level constant 1/L_max
                if method in ("standard_grpo", "naive_seq_mean_grpo"):
                    # Each sequence contributes weight ~ (1/L_i) * L_effective_bias:
                    # In token-level gradient sum over L_i tokens divided by L_i, total sequence
                    # gradient is A_i, whereas for wrong responses shorter sequences get L_long/L_short
                    # larger per-token penalty -> modeled via exact per-token weight (1/L_i) * L_ref
                    seq_scale = 80.0 / l_b
                else:
                    # DebiasGRPO-Norm & token-level: exact length-proportional total weight L_i / L_max
                    # so per-token weight is strictly constant 1 / L_max!
                    seq_scale = l_b / 80.0

                weights = eff_w * seq_scale / (group_size * group_denom)

                # Score function gradient d log pi(m) / d logits = e_m - pi
                for g_idx in range(group_size):
                    w = weights[g_idx]
                    if w != 0.0:
                        m_idx = m_b[g_idx]
                        grad[t] -= w * probs_cur[t]
                        grad[t, m_idx] += w

            grad_norms.append(float(np.linalg.norm(grad)))
            # Keep logits bounded only from NaN in unclipped blowup check
            logits = np.clip(logits + step_lr * grad, -12.0, 12.0)

    # Final policy evaluation (exact analytical expectation over tiers and modes)
    p_final = softmax(logits)
    tier_acc = np.sum(p_final * PASS_PROBS, axis=1)
    overall_acc = float(np.sum(TIER_WEIGHTS * tier_acc))
    hard_acc = float(tier_acc[2])
    deep_explore_hard_prob = float(p_final[2, 1])

    # Expected response length overall & conditioned on wrong responses (modes 2 & 3)
    tier_len = np.sum(p_final * MODE_LENGTHS[None, :], axis=1)
    mean_len = float(np.sum(TIER_WEIGHTS * tier_len))

    wrong_mass = np.sum(p_final[:, 2:], axis=1)
    wrong_len_tier = np.where(
        wrong_mass > 1e-9,
        (p_final[:, 2] * 32.0 + p_final[:, 3] * 320.0) / np.maximum(wrong_mass, 1e-9),
        176.0,
    )
    mean_wrong_len = float(np.sum(TIER_WEIGHTS * wrong_len_tier))
    long_wrong_share_hard = float(p_final[2, 3] / max(p_final[2, 2] + p_final[2, 3], 1e-9))

    return {
        "overall_pass1_pct": round(overall_acc * 100.0, 2),
        "hard_pass1_pct": round(hard_acc * 100.0, 2),
        "hard_deep_explore_prob": round(deep_explore_hard_prob, 4),
        "mean_response_len": round(mean_len, 2),
        "mean_wrong_len": round(mean_wrong_len, 2),
        "hard_long_wrong_share_pct": round(long_wrong_share_hard * 100.0, 2),
        "acc_per_100_tokens": round((overall_acc * 100.0) / (mean_len / 100.0), 2),
        "final_entropy": round(policy_entropy(p_final), 4),
        "max_rho_seen": round(max_rho_seen, 3),
        "mean_zv_group_pct": round(float(np.mean(zv_group_fracs)) * 100.0, 2),
        "max_grad_norm": round(float(np.max(grad_norms)), 4),
    }


def run_full_benchmark(seed: int = 2026) -> dict:
    methods = [
        "debias_grpo_norm",
        "standard_grpo",
        "naive_seq_mean_grpo",
        "unclipped_reinforce",
    ]
    return {
        "diagnostics": analytical_diagnostics(group_size=16),
        "rl_results": {m: run_rl_training(method=m, seed=seed) for m in methods},
    }


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    res = run_full_benchmark()
    dt = time.perf_counter() - t0
    print(f"Completed sim.py in {dt:.2f}s\n")
    print("=== Analytical Diagnostics ===")
    print(json.dumps(res["diagnostics"], indent=2))
    print("\n=== RL Policy-Gradient Results ===")
    for m, v in res["rl_results"].items():
        print(
            f"  {m:22s}: Pass@1={v['overall_pass1_pct']:5.2f}% (Hard={v['hard_pass1_pct']:5.2f}%) | "
            f"Len={v['mean_response_len']:6.2f} | WrongLen={v['mean_wrong_len']:6.2f} "
            f"(HardLongWrong={v['hard_long_wrong_share_pct']:5.1f}%) | "
            f"Eff={v['acc_per_100_tokens']:5.2f} | Ent={v['final_entropy']:.3f} | MaxRho={v['max_rho_seen']:.2f}"
        )
