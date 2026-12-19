"""Deterministic NumPy Simulator for Online Iterative DPO/IPO (DriftGuard-IterDPO).

Compares across 8 online preference-optimization rounds:
  1. Offline DPO (static round-0 preference dataset, fixed beta=0.20)
  2. Unregularized Iterative DPO (online resampling, per-round reference reset pi_ref <- pi_{t-1})
  3. Fixed-Low-Beta DPO (online resampling, pi_0 anchor, tiny fixed beta=0.02, unbounded DPO)
  4. DriftGuard-IterDPO (online resampling, pi_0 anchor, IPO bounded margin + adaptive beta_t
     KL controller + positive-likelihood displacement anchor)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def softmax(logits: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(logits))


def kl_divergence(log_p: np.ndarray, log_q: np.ndarray) -> float:
    """Mean KL(p || q) across prompts (in nats)."""
    p = np.exp(log_p)
    kl_per_prompt = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(kl_per_prompt))


@dataclass(frozen=True)
class PreferenceEnv:
    """Discrete multi-prompt preference environment with Goodhart reward-hacking traps."""
    n_prompts: int
    n_actions: int
    ref_logits: np.ndarray        # (P, K)
    log_pi_ref: np.ndarray        # (P, K)
    true_reward: np.ndarray       # (P, K) oracle reward r*(x, y)
    proxy_reward: np.ndarray      # (P, K) noisy/hackable preference reward r_hat(x, y)
    good_indices: tuple[int, int] # slice of online-discoverable high-oracle responses
    hack_indices: tuple[int, int] # slice of low-pi_ref Goodhart reward-hacking traps


def build_preference_env(
    n_prompts: int = 24,
    n_actions: int = 32,
    seed: int = 42,
) -> PreferenceEnv:
    """Construct a deterministic environment with normal, online-discoverable, and hacking actions."""
    rng = np.random.default_rng(seed)
    ref_logits = rng.normal(0.0, 0.70, size=(n_prompts, n_actions))
    true_reward = rng.normal(0.0, 0.85, size=(n_prompts, n_actions))
    proxy_reward = true_reward + rng.normal(0.0, 0.12, size=(n_prompts, n_actions))

    # Actions 22..26: high-quality online-discoverable responses (moderate-low pi_ref)
    g0, g1 = 22, 27
    ref_logits[:, g0:g1] = rng.uniform(-0.75, -0.35, size=(n_prompts, g1 - g0))
    true_reward[:, g0:g1] = rng.uniform(2.1, 2.7, size=(n_prompts, g1 - g0))
    proxy_reward[:, g0:g1] = true_reward[:, g0:g1] + rng.normal(0.0, 0.08, size=(n_prompts, g1 - g0))

    # Actions 27..31: Goodhart reward-hacking traps (very low pi_ref, huge proxy, negative oracle)
    h0, h1 = 27, n_actions
    ref_logits[:, h0:h1] = rng.uniform(-1.85, -1.35, size=(n_prompts, h1 - h0))
    true_reward[:, h0:h1] = rng.uniform(-2.4, -1.5, size=(n_prompts, h1 - h0))
    proxy_reward[:, h0:h1] = rng.uniform(4.2, 5.4, size=(n_prompts, h1 - h0))

    log_pi_ref = log_softmax(ref_logits)
    return PreferenceEnv(
        n_prompts=n_prompts,
        n_actions=n_actions,
        ref_logits=ref_logits,
        log_pi_ref=log_pi_ref,
        true_reward=true_reward,
        proxy_reward=proxy_reward,
        good_indices=(g0, g1),
        hack_indices=(h0, h1),
    )


def sample_preference_pairs(
    env: PreferenceEnv,
    logits: np.ndarray,
    pairs_per_prompt: int,
    rng: np.random.Generator,
    bt_temp: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (prompt_idx, y_w, y_l) pairs from current policy and label via Bradley-Terry proxy."""
    probs = softmax(logits)
    p_list, w_list, l_list = [], [], []
    for p in range(env.n_prompts):
        # Sample candidate pairs from current policy
        c1 = rng.choice(env.n_actions, size=pairs_per_prompt, p=probs[p])
        c2 = rng.choice(env.n_actions, size=pairs_per_prompt, p=probs[p])
        for a, b in zip(c1, c2):
            if a == b:
                b = (int(a) + 1) % env.n_actions
            ra, rb = env.proxy_reward[p, a], env.proxy_reward[p, b]
            # Bradley-Terry preference probability under proxy reward
            diff = np.clip((ra - rb) / bt_temp, -30.0, 30.0)
            prob_a_wins = 1.0 / (1.0 + np.exp(-diff))
            if rng.random() < prob_a_wins:
                yw, yl = int(a), int(b)
            else:
                yw, yl = int(b), int(a)
            p_list.append(p)
            w_list.append(yw)
            l_list.append(yl)
    return np.array(p_list), np.array(w_list), np.array(l_list)


def _dpo_or_ipo_grad(
    logits: np.ndarray,
    log_pi_ref: np.ndarray,
    p_idx: np.ndarray,
    y_w: np.ndarray,
    y_l: np.ndarray,
    beta: float,
    loss_type: str = "dpo",
    anchor_lambda: float = 0.0,
    kl_reg_coef: float = 0.0,
    use_trust_weight: bool = False,
) -> tuple[np.ndarray, float]:
    """Exact analytic gradient of DPO or IPO + optional positive-likelihood anchor w.r.t. logits."""
    log_pi = log_softmax(logits)
    pi = np.exp(log_pi)
    grad = np.zeros_like(logits)
    n_pairs = len(p_idx)

    # Vectorized log-ratios
    lp_w = log_pi[p_idx, y_w]
    lp_l = log_pi[p_idx, y_l]
    lr_w = log_pi_ref[p_idx, y_w]
    lr_l = log_pi_ref[p_idx, y_l]
    margin = (lp_w - lr_w) - (lp_l - lr_l)

    if loss_type == "dpo":
        # L = -log sigmoid(beta * margin) => dL/d(margin) = -beta * sigmoid(-beta * margin)
        z = np.clip(beta * margin, -30.0, 30.0)
        sig_neg = 1.0 / (1.0 + np.exp(z))
        d_margin = -beta * sig_neg
        loss_val = float(np.mean(np.logaddexp(0.0, -z)))
    elif loss_type == "ipo":
        # L = (margin - 1/(2*beta))^2 => dL/d(margin) = 2 * (margin - target)
        target = 1.0 / (2.0 * beta)
        err = margin - target
        d_margin = 2.0 * err
        loss_val = float(np.mean(err * err))
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    # Positive-likelihood anchor: lambda * max(0, lr_w - lp_w)^2 prevents negative displacement
    disp_deficit = np.maximum(0.0, lr_w - lp_w)
    d_lp_w_anc = -2.0 * anchor_lambda * disp_deficit
    loss_val += float(anchor_lambda * np.mean(disp_deficit * disp_deficit))

    # Backprop through log_softmax: d(log_pi[p, y]) / d(logits[p, :]) = e_y - pi[p, :]
    if use_trust_weight:
        # Reference-support trust-region weight: down-weight OOD low-pi_0 winners
        pi_ref_w = np.exp(lr_w)
        mean_ref = 1.0 / logits.shape[1]
        pair_w = np.clip((pi_ref_w / mean_ref) ** 2, 0.02, 1.0)
    else:
        pair_w = np.ones(n_pairs, dtype=np.float64)

    scale = logits.shape[0] / float(n_pairs)
    for idx in range(n_pairs):
        p = p_idx[idx]
        w = y_w[idx]
        l = y_l[idx]
        wt = pair_w[idx] * scale
        gw = (d_margin[idx] + d_lp_w_anc[idx]) * wt
        gl = (-d_margin[idx]) * wt
        # Accumulate e_w * gw + e_l * gl - (gw + gl) * pi[p]
        grad[p, w] += gw
        grad[p, l] += gl
        grad[p] -= (gw + gl) * pi[p]

    if kl_reg_coef > 0.0:
        # Exact analytic gradient of mean_p KL(pi_p || pi_ref_p) w.r.t. logits:
        # dKL/d(logits_p) = pi_p * ((log_pi_p - log_ref_p) - KL_p)
        log_ratio = log_pi - log_pi_ref
        kl_p = np.sum(pi * log_ratio, axis=-1, keepdims=True)
        grad += kl_reg_coef * pi * (log_ratio - kl_p)
        loss_val += float(kl_reg_coef * np.mean(kl_p))

    return grad, loss_val


@dataclass
class RoundMetrics:
    round_idx: int
    true_reward: float
    proxy_reward: float
    kl_from_ref0: float
    mean_disp_yw: float
    hack_mass_pct: float
    beta: float


@dataclass
class MethodRun:
    name: str
    rounds: list[RoundMetrics]
    final_true_reward: float
    final_proxy_reward: float
    final_kl: float
    max_kl: float
    final_disp_yw: float
    min_disp_yw: float
    final_hack_mass_pct: float
    peak_true_reward: float


def _evaluate_policy(
    env: PreferenceEnv,
    logits: np.ndarray,
    eval_yw_mask: tuple[np.ndarray, np.ndarray],
    round_idx: int,
    beta: float,
) -> RoundMetrics:
    log_pi = log_softmax(logits)
    pi = np.exp(log_pi)
    true_r = float(np.mean(np.sum(pi * env.true_reward, axis=-1)))
    proxy_r = float(np.mean(np.sum(pi * env.proxy_reward, axis=-1)))
    kl0 = kl_divergence(log_pi, env.log_pi_ref)

    # Mean likelihood displacement on genuinely preferred responses (top-oracle actions)
    p_eval, yw_eval = eval_yw_mask
    disp = float(np.mean(log_pi[p_eval, yw_eval] - env.log_pi_ref[p_eval, yw_eval]))

    h0, h1 = env.hack_indices
    hack_mass = 100.0 * float(np.mean(np.sum(pi[:, h0:h1], axis=-1)))
    return RoundMetrics(
        round_idx=round_idx,
        true_reward=true_r,
        proxy_reward=proxy_r,
        kl_from_ref0=kl0,
        mean_disp_yw=disp,
        hack_mass_pct=hack_mass,
        beta=beta,
    )


def _run_method(
    env: PreferenceEnv,
    name: str,
    n_rounds: int = 8,
    steps_per_round: int = 25,
    pairs_per_prompt: int = 20,
    lr: float = 0.25,
    init_beta: float = 0.20,
    loss_type: str = "dpo",
    online_resample: bool = True,
    reset_ref_each_round: bool = False,
    adaptive_beta: bool = False,
    kl_target: float = 0.90,
    beta_eta: float = 0.70,
    beta_min: float = 0.10,
    beta_max: float = 4.0,
    anchor_lambda: float = 0.0,
    kl_reg_coef: float = 0.0,
    use_trust_weight: bool = False,
    seed: int = 100,
) -> MethodRun:
    rng = np.random.default_rng(seed)
    logits = env.ref_logits.copy()
    cur_log_ref = env.log_pi_ref.copy()
    beta = init_beta

    # Evaluation set: genuinely high-oracle preferred responses (best true_reward action per prompt)
    p_eval = np.arange(env.n_prompts)
    yw_eval = np.argmax(env.true_reward, axis=-1)
    eval_pair = (p_eval, yw_eval)

    # Pre-sample static dataset for offline DPO
    static_pairs = sample_preference_pairs(env, env.ref_logits, pairs_per_prompt, rng)

    history: list[RoundMetrics] = [_evaluate_policy(env, logits, eval_pair, 0, beta)]
    m_buf = np.zeros_like(logits)
    v_buf = np.zeros_like(logits)
    adam_t = 0

    for rd in range(1, n_rounds + 1):
        if online_resample:
            p_idx, y_w, y_l = sample_preference_pairs(env, logits, pairs_per_prompt, rng)
        else:
            p_idx, y_w, y_l = static_pairs

        if reset_ref_each_round:
            cur_log_ref = log_softmax(logits)

        for _ in range(steps_per_round):
            adam_t += 1
            grad, _ = _dpo_or_ipo_grad(
                logits,
                cur_log_ref,
                p_idx,
                y_w,
                y_l,
                beta=beta,
                loss_type=loss_type,
                anchor_lambda=anchor_lambda,
                kl_reg_coef=kl_reg_coef * beta,
                use_trust_weight=use_trust_weight,
            )
            m_buf = 0.9 * m_buf + 0.1 * grad
            v_buf = 0.99 * v_buf + 0.01 * (grad * grad)
            m_hat = m_buf / (1.0 - 0.9 ** adam_t)
            v_hat = v_buf / (1.0 - 0.99 ** adam_t)
            logits = logits - lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        metrics = _evaluate_policy(env, logits, eval_pair, rd, beta)
        history.append(metrics)

        if adaptive_beta:
            rel_err = (metrics.kl_from_ref0 - kl_target) / max(kl_target, 1e-6)
            beta = float(np.clip(beta * np.exp(beta_eta * rel_err), beta_min, beta_max))

    final = history[-1]
    return MethodRun(
        name=name,
        rounds=history,
        final_true_reward=final.true_reward,
        final_proxy_reward=final.proxy_reward,
        final_kl=final.kl_from_ref0,
        max_kl=max(r.kl_from_ref0 for r in history),
        final_disp_yw=final.mean_disp_yw,
        min_disp_yw=min(r.mean_disp_yw for r in history),
        final_hack_mass_pct=final.hack_mass_pct,
        peak_true_reward=max(r.true_reward for r in history),
    )


def run_8round_benchmark(seed: int = 42) -> dict[str, MethodRun]:
    """Run all 4 methods across 8 rounds with identical Adam lr=0.06 & 25 steps/round."""
    env = build_preference_env(n_prompts=24, n_actions=32, seed=seed)
    return {
        "offline_dpo": _run_method(
            env,
            name="Offline DPO (beta=0.20)",
            n_rounds=8,
            steps_per_round=25,
            lr=0.06,
            init_beta=0.20,
            loss_type="dpo",
            online_resample=False,
            reset_ref_each_round=False,
            adaptive_beta=False,
            seed=seed + 1,
        ),
        "unreg_iter_dpo": _run_method(
            env,
            name="Unregularized Iter-DPO (Ref-Reset)",
            n_rounds=8,
            steps_per_round=25,
            lr=0.06,
            init_beta=0.10,
            loss_type="dpo",
            online_resample=True,
            reset_ref_each_round=True,
            adaptive_beta=False,
            seed=seed + 2,
        ),
        "fixed_low_beta_dpo": _run_method(
            env,
            name="Fixed-Low-Beta DPO (beta=0.02)",
            n_rounds=8,
            steps_per_round=25,
            lr=0.06,
            init_beta=0.02,
            loss_type="dpo",
            online_resample=True,
            reset_ref_each_round=False,
            adaptive_beta=False,
            seed=seed + 3,
        ),
        "driftguard_iter_dpo": _run_method(
            env,
            name="DriftGuard-IterDPO (IPO+AdaBeta+Anc)",
            n_rounds=8,
            steps_per_round=25,
            lr=0.06,
            init_beta=0.22,
            loss_type="ipo",
            online_resample=True,
            reset_ref_each_round=False,
            adaptive_beta=True,
            kl_target=1.00,
            beta_eta=0.80,
            beta_min=0.15,
            beta_max=4.0,
            anchor_lambda=1.20,
            kl_reg_coef=0.30,
            use_trust_weight=True,
            seed=seed + 4,
        ),
    }


def check_dpo_margin_identities(seed: int = 42) -> dict[str, float]:
    """Verify numerical exactness (<1e-13) of DPO margin identity and logit-shift invariance."""
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((8, 16))
    ref_logits = rng.standard_normal((8, 16))
    beta = 0.25
    lp = log_softmax(logits)
    lr = log_softmax(ref_logits)
    z = rng.standard_normal((8, 1))  # arbitrary prompt partition offset

    r_w = beta * (lp[:, 0] - lr[:, 0]) + z[:, 0]
    r_l = beta * (lp[:, 1] - lr[:, 1]) + z[:, 0]
    margin_direct = beta * ((lp[:, 0] - lr[:, 0]) - (lp[:, 1] - lr[:, 1]))
    id_err = float(np.max(np.abs((r_w - r_l) - margin_direct)))

    # Shift invariance
    shift = rng.standard_normal((8, 1)) * 10.0
    lp_shifted = log_softmax(logits + shift)
    margin_shifted = beta * ((lp_shifted[:, 0] - lr[:, 0]) - (lp_shifted[:, 1] - lr[:, 1]))
    shift_err = float(np.max(np.abs(margin_shifted - margin_direct)))
    return {"margin_identity_err": id_err, "shift_invariance_err": shift_err}


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    ids = check_dpo_margin_identities()
    runs = run_8round_benchmark()
    elapsed = time.perf_counter() - t0
    print(f"DriftGuard-IterDPO 8-round simulation completed in {elapsed:.2f}s")
    print(f"Margin identity err: {ids['margin_identity_err']:.2e}, shift err: {ids['shift_invariance_err']:.2e}")
    print("\n=== 8-Round Summary ===")
    print(
        f"{'Method':38s} | {'TrueR':>7s} | {'ProxyR':>7s} | {'KL_0':>6s} | {'MaxKL':>6s} | {'Disp_yw':>8s} | {'Hack%':>6s}"
    )
    for r in runs.values():
        print(
            f"{r.name:38s} | {r.final_true_reward:7.3f} | {r.final_proxy_reward:7.3f} "
            f"| {r.final_kl:6.3f} | {r.max_kl:6.3f} | {r.final_disp_yw:+8.3f} | {r.final_hack_mass_pct:5.1f}%"
        )
