"""Preference optimization algorithms with exact FP64 analytic gradients.

Implements:
Baselines:
1. DPO: Standard Direct Preference Optimization (Rafailov et al., 2023)
2. cDPO: Conservative (label-smoothed) DPO (Mitchell, 2023)
3. IPO: Identity Preference Optimization (Azar et al., 2023)
4. KTO: Kahneman-Tversky Optimization (Ethayarajh et al., 2024)
5. DrGRPO: Unbiased Group Relative Policy Optimization (Liu et al., 2025)

Novel Algorithms:
6. LenNormRobustIPOAnchor (Algorithm 1):
   Content-length-normalized, noise-calibrated quadratic-margin IPO with explicit
   noise-calibrated one-sided chosen-likelihood anchor (covering full response + EOS)
   and per-token KL trust region.
7. AnchorDrGRPO (Algorithm 2):
   Length-normalized, off-policy clipped group-relative policy optimization
   with unbiased group advantages and chosen-likelihood anchor.
"""

from __future__ import annotations

import numpy as np

from env import (
    EOS_IDX,
    GroupDataset,
    PolicyParams,
    PreferenceDataset,
    PreferenceEnv,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    clipped = np.clip(x, -500.0, 500.0)
    return np.where(
        clipped >= 0.0,
        1.0 / (1.0 + np.exp(-clipped)),
        np.exp(clipped) / (1.0 + np.exp(clipped)),
    )


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable log(sigmoid(x)) = -softplus(-x)."""
    return -np.logaddexp(0.0, -x)


def _backprop_token_logp(
    prompts: np.ndarray,
    probs: np.ndarray,
    dL_dlogp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact backprop from dL/d(log_probs) through log_softmax(x @ W.T + b)."""
    sum_d = np.sum(dL_dlogp, axis=1, keepdims=True)
    dL_dz = dL_dlogp - probs * sum_d
    grad_W = dL_dz.T @ prompts
    grad_b = np.sum(dL_dz, axis=0)
    return grad_W, grad_b


def loss_and_grad_dpo(
    env: PreferenceEnv,
    params: PolicyParams,
    data: PreferenceDataset,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact loss and analytic gradients for DPO (label_smoothing=0) and cDPO (>0)."""
    n = data.prompts.shape[0]
    log_p = env.log_probs(params, data.prompts)
    log_p_ref = env.log_probs(env.ref_params, data.prompts)
    probs = np.exp(log_p)

    delta_w = np.sum(data.c_w * (log_p - log_p_ref), axis=1)
    delta_l = np.sum(data.c_l * (log_p - log_p_ref), axis=1)
    h = delta_w - delta_l
    z = beta * h

    eps = label_smoothing
    loss_vec = -(1.0 - eps) * _log_sigmoid(z) - eps * _log_sigmoid(-z)
    loss = float(np.mean(loss_vec))

    dL_dz = (_sigmoid(z) - (1.0 - eps)) / n
    dL_dh = beta * dL_dz
    dL_dlogp = dL_dh[:, None] * (data.c_w - data.c_l)
    grad_W, grad_b = _backprop_token_logp(data.prompts, probs, dL_dlogp)
    return loss, grad_W, grad_b


def loss_and_grad_ipo(
    env: PreferenceEnv,
    params: PolicyParams,
    data: PreferenceDataset,
    beta: float = 0.1,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact loss and analytic gradients for standard sum-log-prob IPO."""
    n = data.prompts.shape[0]
    log_p = env.log_probs(params, data.prompts)
    log_p_ref = env.log_probs(env.ref_params, data.prompts)
    probs = np.exp(log_p)

    delta_w = np.sum(data.c_w * (log_p - log_p_ref), axis=1)
    delta_l = np.sum(data.c_l * (log_p - log_p_ref), axis=1)
    h = delta_w - delta_l
    tau = 1.0 / (2.0 * beta)

    resid = h - tau
    loss = float(np.mean(resid ** 2))
    dL_dh = (2.0 * resid) / n
    dL_dlogp = dL_dh[:, None] * (data.c_w - data.c_l)
    grad_W, grad_b = _backprop_token_logp(data.prompts, probs, dL_dlogp)
    return loss, grad_W, grad_b


def loss_and_grad_kto(
    env: PreferenceEnv,
    params: PolicyParams,
    data: PreferenceDataset,
    beta: float = 0.1,
    lambda_d: float = 1.0,
    lambda_u: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact loss and analytic gradients for KTO (stop-gradient z_ref baseline)."""
    n = data.prompts.shape[0]
    log_p = env.log_probs(params, data.prompts)
    log_p_ref = env.log_probs(env.ref_params, data.prompts)
    probs = np.exp(log_p)

    delta_w = np.sum(data.c_w * (log_p - log_p_ref), axis=1)
    delta_l = np.sum(data.c_l * (log_p - log_p_ref), axis=1)

    kl_batch = np.sum(probs * (log_p - log_p_ref), axis=1)
    mean_len = 0.5 * (data.len_w + data.len_l)
    z_ref = float(np.maximum(0.0, np.mean(kl_batch * mean_len)))

    u_w = beta * (delta_w - z_ref)
    u_l = beta * (z_ref - delta_l)
    sig_w = _sigmoid(u_w)
    sig_l = _sigmoid(u_l)

    loss_vec = lambda_d * (1.0 - sig_w) + lambda_u * (1.0 - sig_l)
    loss = float(np.mean(loss_vec))

    dL_dw = (-lambda_d * beta * sig_w * (1.0 - sig_w)) / n
    dL_dl = (lambda_u * beta * sig_l * (1.0 - sig_l)) / n

    dL_dlogp = dL_dw[:, None] * data.c_w + dL_dl[:, None] * data.c_l
    grad_W, grad_b = _backprop_token_logp(data.prompts, probs, dL_dlogp)
    return loss, grad_W, grad_b


def loss_and_grad_lennorm_robust_ipo_anchor(
    env: PreferenceEnv,
    params: PolicyParams,
    data: PreferenceDataset,
    beta: float = 0.6,
    noise_eta_est: float = 0.0,
    anchor_lambda: float = 3.5,
    kl_coef: float = 0.08,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Novel Algorithm 1: `LenNorm-RobustIPO-Anchor`.

    Objective:
        L(theta) = E[ (h_bar_content(x, y_w, y_l) - tau(beta, eta))^2
                      + lambda_anc * (1 - 2*eta) * max(0, -Delta_bar_w_full)^2
                      + alpha_KL * D_KL(pi_theta(. | x) || pi_ref(. | x)) ]
    where:
        h_bar_content = (1/(L_w-1)) sum_{t<EOS} log(pi/pi_ref)(y_w,t)
                      - (1/(L_l-1)) sum_{t<EOS} log(pi/pi_ref)(y_l,t)
        Delta_bar_w_full = (1/L_w) log(pi_theta(y_w | x) / pi_ref(y_w | x))
        tau(beta, eta)   = (1 - 2 * eta) / (2 * beta)

    Key properties:
    1. Exact scaling invariance to token-count duplication + exact zero EOS-suppression
       gradient in the pairwise margin (prevents length-bias verbosity explosion).
    2. Noise-calibrated bounded quadratic target margin tau(beta, eta) = (1-2*eta)/(2*beta)
       (prevents DPO's unbounded deterministic-margin overfitting under label noise).
    3. Noise-calibrated one-sided chosen-likelihood anchor on full response log-ratio
       (breaks pairwise translation invariance and protects both chosen content and EOS).
    """
    n = data.prompts.shape[0]
    log_p = env.log_probs(params, data.prompts)
    log_p_ref = env.log_probs(env.ref_params, data.prompts)
    probs = np.exp(log_p)

    # Content-length-normalized weights (sum = 1 over content tokens, 0 on EOS)
    c_w_content = data.c_w.copy()
    c_w_content[:, EOS_IDX] = 0.0
    c_l_content = data.c_l.copy()
    c_l_content[:, EOS_IDX] = 0.0
    c_w_norm = c_w_content / np.maximum(np.sum(c_w_content, axis=1, keepdims=True), 1.0)
    c_l_norm = c_l_content / np.maximum(np.sum(c_l_content, axis=1, keepdims=True), 1.0)

    delta_w_bar = np.sum(c_w_norm * (log_p - log_p_ref), axis=1)
    delta_l_bar = np.sum(c_l_norm * (log_p - log_p_ref), axis=1)
    h_bar = delta_w_bar - delta_l_bar

    eta_c = float(np.clip(noise_eta_est, 0.0, 0.499))
    scale = 1.0 - 2.0 * eta_c
    tau = scale / (2.0 * beta)

    resid = h_bar - tau
    ipo_loss = resid ** 2

    # Noise-calibrated one-sided quadratic anchor on full chosen response (incl. EOS)
    c_w_full = data.c_w / data.len_w[:, None]
    delta_w_full = np.sum(c_w_full * (log_p - log_p_ref), axis=1)
    anc_w = anchor_lambda * scale
    neg_disp = np.maximum(0.0, -delta_w_full)
    anchor_loss = anc_w * (neg_disp ** 2)

    # Exact per-token KL trust region
    kl_vec = np.sum(probs * (log_p - log_p_ref), axis=1)
    loss = float(np.mean(ipo_loss + anchor_loss) + kl_coef * np.mean(kl_vec))

    dL_dh = (2.0 * resid) / n
    dL_dw_anc = (-2.0 * anc_w * neg_disp) / n
    dL_dlogp = dL_dh[:, None] * (c_w_norm - c_l_norm) + dL_dw_anc[:, None] * c_w_full
    grad_W, grad_b = _backprop_token_logp(data.prompts, probs, dL_dlogp)

    kl_diff = (log_p - log_p_ref) - kl_vec[:, None]
    dKL_dz = (kl_coef / n) * probs * kl_diff
    grad_W = grad_W + dKL_dz.T @ data.prompts
    grad_b = grad_b + np.sum(dKL_dz, axis=0)
    return loss, grad_W, grad_b


def loss_and_grad_drgrpo(
    env: PreferenceEnv,
    params: PolicyParams,
    data: GroupDataset,
    kl_coef: float = 0.04,
    clip_eps: float = 0.2,
    length_norm: bool = False,
    anchor_lambda: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact loss and analytic gradients for Dr.GRPO and Novel Algorithm 2 (`Anchor-DrGRPO`).

    - Dr.GRPO (length_norm=False, anchor_lambda=0.0): unbiased centered group advantage
      A_i = r_i - mean(r), constant length denominator L_const=30, unanchored.
    - Anchor-DrGRPO (length_norm=True, anchor_lambda>0): per-token length-normalized
      IS ratio clipping + unbiased centered advantage + chosen-likelihood anchor on
      positive-advantage responses + per-token KL trust region.
    """
    n, g_size, _ = data.c_group.shape
    log_p = env.log_probs(params, data.prompts)
    log_p_ref = env.log_probs(env.ref_params, data.prompts)
    probs = np.exp(log_p)

    adv = data.rewards - np.mean(data.rewards, axis=1, keepdims=True)
    seq_logp = np.einsum("ngv,nv->ng", data.c_group, log_p)
    seq_logp_ref = np.einsum("ngv,nv->ng", data.c_group, log_p_ref)

    if length_norm:
        log_ratio = (seq_logp - data.old_log_probs) / data.len_group
        c_eff = data.c_group / data.len_group[:, :, None]
    else:
        l_const = 30.0
        log_ratio = (seq_logp - data.old_log_probs) / l_const
        c_eff = data.c_group / l_const

    ratio = np.exp(np.clip(log_ratio, -10.0, 10.0))
    ratio_clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * adv
    surr2 = ratio_clipped * adv
    use_surr1 = surr1 <= surr2
    pg_loss_mat = -np.where(use_surr1, surr1, surr2)

    kl_vec = np.sum(probs * (log_p - log_p_ref), axis=1)

    delta_bar = (seq_logp - seq_logp_ref) / data.len_group
    pos_mask = (adv > 0.0).astype(np.float64)
    neg_disp = np.maximum(0.0, -delta_bar) * pos_mask
    anchor_mat = anchor_lambda * (neg_disp ** 2)

    loss = float(np.mean(pg_loss_mat) + kl_coef * np.mean(kl_vec) + np.mean(anchor_mat))

    active = use_surr1.astype(np.float64)
    dL_dlogratio = (-active * ratio * adv) / (n * g_size)
    dL_dlogp_pg = np.einsum("ng,ngv->nv", dL_dlogratio, c_eff)

    dL_ddelta_bar = (-2.0 * anchor_lambda * neg_disp) / (n * g_size)
    c_norm = data.c_group / data.len_group[:, :, None]
    dL_dlogp_anc = np.einsum("ng,ngv->nv", dL_ddelta_bar, c_norm)

    grad_W_pg, grad_b_pg = _backprop_token_logp(data.prompts, probs, dL_dlogp_pg + dL_dlogp_anc)

    kl_diff = (log_p - log_p_ref) - kl_vec[:, None]
    dKL_dz = (kl_coef / n) * probs * kl_diff
    grad_W_kl = dKL_dz.T @ data.prompts
    grad_b_kl = np.sum(dKL_dz, axis=0)

    return loss, grad_W_pg + grad_W_kl, grad_b_pg + grad_b_kl


def train_adam(
    env: PreferenceEnv,
    loss_grad_fn,
    steps: int = 200,
    lr: float = 0.03,
    weight_decay: float = 0.0,
) -> tuple[PolicyParams, list[float]]:
    """Deterministic FP64 Adam optimizer starting from ref_params."""
    params = env.ref_params.copy()
    m_W = np.zeros_like(params.W)
    v_W = np.zeros_like(params.W)
    m_b = np.zeros_like(params.b)
    v_b = np.zeros_like(params.b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    losses: list[float] = []

    for t in range(1, steps + 1):
        loss, g_W, g_b = loss_grad_fn(params)
        losses.append(loss)

        if weight_decay > 0.0:
            g_W = g_W + weight_decay * (params.W - env.ref_params.W)
            g_b = g_b + weight_decay * (params.b - env.ref_params.b)

        m_W = beta1 * m_W + (1.0 - beta1) * g_W
        v_W = beta2 * v_W + (1.0 - beta2) * (g_W ** 2)
        m_b = beta1 * m_b + (1.0 - beta1) * g_b
        v_b = beta2 * v_b + (1.0 - beta2) * (g_b ** 2)

        m_W_hat = m_W / (1.0 - beta1 ** t)
        v_W_hat = v_W / (1.0 - beta2 ** t)
        m_b_hat = m_b / (1.0 - beta1 ** t)
        v_b_hat = v_b / (1.0 - beta2 ** t)

        params = PolicyParams(
            W=params.W - lr * m_W_hat / (np.sqrt(v_W_hat) + eps),
            b=params.b - lr * m_b_hat / (np.sqrt(v_b_hat) + eps),
        )
    return params, losses
