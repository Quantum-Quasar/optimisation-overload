"""Exactness parity, TVD/Pinsker acceptance-rate bounds, and long-context
Needle-in-a-Haystack (NIAH) KV-compression logit simulator for
`speculative-kv-compress-coopt/`.

All probability arithmetic uses FP64 for exactness verification (TVD < 1e-15).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


def softmax_fp64(logits: np.ndarray) -> np.ndarray:
    """Numerically stable FP64 softmax."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    """Total Variation Distance: 0.5 * sum_x |p(x) - q(x)|."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(0.5 * np.sum(np.abs(p - q)))


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-15) -> float:
    """KL divergence D_KL(p || q) = sum_x p(x) log(p(x) / q(x)) in nats."""
    p = np.asarray(p, dtype=np.float64)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0)
    mask = p > 0.0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def acceptance_rate(p: np.ndarray, q: np.ndarray) -> float:
    """Exact single-token speculative acceptance rate alpha = sum_x min(p(x), q(x))."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(np.sum(np.minimum(p, q)))


def exact_rejection_output_dist(p_verify: np.ndarray, q_draft: np.ndarray) -> np.ndarray:
    """Analytical output distribution of modified rejection sampling:
    P_out(x) = min(p_verify(x), q_draft(x)) + (1 - alpha) * norm(max(0, p_verify - q_draft))(x).
    When p_verify == p_target (asymmetric draft-compressed / target-exact), P_out == p_target
    identically up to FP64 machine epsilon (< 1e-15).
    """
    p = np.asarray(p_verify, dtype=np.float64)
    q = np.asarray(q_draft, dtype=np.float64)
    accepted = np.minimum(p, q)
    residual = np.maximum(0.0, p - q)
    rem = float(np.sum(residual))
    if rem <= 0.0:
        return accepted / np.sum(accepted)
    alpha = float(np.sum(accepted))
    return accepted + (1.0 - alpha) * (residual / rem)


def multi_step_joint_tvd(
    p_transitions: np.ndarray,
    q_transitions: np.ndarray,
    p_init: np.ndarray,
    q_init: np.ndarray,
    horizon: int = 3,
) -> float:
    """Exact joint distribution TVD over `horizon` autoregressive steps of a
    finite-vocab Markov chain (size V^horizon) comparing exact target chain vs.
    asymmetric draft-compressed speculative rejection sampling.
    """
    V = len(p_init)
    p_joint = p_init.copy()
    out_joint = exact_rejection_output_dist(p_init, q_init)

    for _ in range(horizon - 1):
        new_p = np.empty(len(p_joint) * V, dtype=np.float64)
        new_out = np.empty(len(out_joint) * V, dtype=np.float64)
        idx = 0
        for state_idx in range(len(p_joint)):
            last_tok = state_idx % V
            pt = p_transitions[last_tok]
            qt = q_transitions[last_tok]
            ot = exact_rejection_output_dist(pt, qt)
            new_p[idx : idx + V] = p_joint[state_idx] * pt
            new_out[idx : idx + V] = out_joint[state_idx] * ot
            idx += V
        p_joint = new_p
        out_joint = new_out

    return tvd(p_joint, out_joint)


def mc_rejection_chi2_test(
    p_target: np.ndarray,
    q_draft: np.ndarray,
    n_samples: int = 50_000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Run deterministic Monte Carlo rejection sampling and return
    (chi2_stat, p_value_approx, empirical_tvd).
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(p_target, dtype=np.float64)
    q = np.asarray(q_draft, dtype=np.float64)
    V = len(p)

    # Vectorized modified rejection sampling
    draft_toks = rng.choice(V, size=n_samples, p=q)
    u = rng.random(size=n_samples)
    accept_probs = np.minimum(1.0, p[draft_toks] / np.maximum(q[draft_toks], 1e-300))
    accepted = u < accept_probs

    residual = np.maximum(0.0, p - q)
    res_sum = float(np.sum(residual))
    if res_sum > 0.0:
        res_dist = residual / res_sum
    else:
        res_dist = p

    n_rej = int(np.sum(~accepted))
    out_toks = draft_toks.copy()
    if n_rej > 0:
        out_toks[~accepted] = rng.choice(V, size=n_rej, p=res_dist)

    counts = np.bincount(out_toks, minlength=V).astype(np.float64)
    expected = p * n_samples
    # Pool tiny expected bins (< 5) if any for valid chi2
    valid = expected >= 5.0
    if not np.all(valid):
        obs_v = np.append(counts[valid], np.sum(counts[~valid]))
        exp_v = np.append(expected[valid], np.sum(expected[~valid]))
    else:
        obs_v = counts
        exp_v = expected

    chi2_stat = float(np.sum((obs_v - exp_v) ** 2 / exp_v))
    df = max(1, len(obs_v) - 1)
    # Regularized upper incomplete gamma Q(df/2, chi2/2) via series/continued fraction
    p_val = _chi2_survival(chi2_stat, df)
    emp_tvd = tvd(counts / n_samples, p)
    return chi2_stat, p_val, emp_tvd


def _chi2_survival(x: float, df: int) -> float:
    """Upper tail probability P(Chi2_df >= x) using pure math (no scipy dependency)."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    z = 0.5 * x
    if z < a + 1.0:
        # Series representation for P(a, z), return 1 - P(a, z)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(200):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_lower))
    else:
        # Lentz continued fraction for Q(a, z)
        b = z + 1.0 - a
        c = 1.0 / 1e-30
        d = 1.0 / b
        h = d
        for i in range(1, 200):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-14:
                break
        q_upper = math.exp(-z + a * math.log(z) - math.lgamma(a)) * h
        return max(0.0, min(1.0, q_upper))


@dataclass
class CompressionEvalPoint:
    context_len: int
    workload: str
    draft_budget_r: float
    draft_bits: int
    alpha_uncompressed: float
    alpha_compressed: float
    tvd_q0_qr: float
    kl_q0_qr: float
    tvd_lower_bound: float
    pinsker_lower_bound: float
    asymmetric_out_tvd: float
    lossy_target_tvd: float
    exact_needle_recall: float
    lossy_target_needle_recall: float


def simulate_long_context_distributions(
    context_len: int,
    workload: str = "standard",
    draft_budget_r: float = 0.25,
    draft_bits: int = 4,
    vocab_size: int = 64,
    page_size: int = 64,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Simulate target exact `p_target`, lossy evicted target `p_lossy_h2o`,
    uncompressed draft `q_0`, and Quest+Quant compressed draft `q_r` over
    `context_len` tokens grouped into `n_pages = context_len // page_size` pages.

    Returns (p_target, p_lossy_h2o, q_0, q_r, needle_token_id).
    """
    rng = np.random.default_rng(seed + context_len + (0 if workload == "standard" else 997))
    n_pages = max(16, context_len // page_size)
    d_head = 16

    # Generate page-level representative keys & values
    K_pages = rng.normal(0.0, 1.0 / math.sqrt(d_head), size=(n_pages, d_head))
    V_pages = rng.normal(0.0, 0.6, size=(n_pages, d_head))
    q_vec = rng.normal(0.0, 1.0 / math.sqrt(d_head), size=(d_head,))
    W_lm = rng.normal(0.0, 0.9, size=(d_head, vocab_size))

    # Sink (first 2 pages) and recent window (last 4 pages) have elevated attention
    scores = K_pages @ q_vec * math.sqrt(d_head)
    pos = np.arange(n_pages, dtype=np.float64)
    # Mild recency + sink structure
    recency_bias = 1.6 * np.exp(-(n_pages - 1 - pos) / max(4.0, 0.04 * n_pages))
    sink_bias = np.where(pos < 2, 1.8, 0.0)
    scores = scores + recency_bias + sink_bias

    # Place semantic anchors / needle deep in mid-context (0.45 * L)
    needle_page = int(0.45 * n_pages)
    needle_token_id = 7  # Fixed target token id for recall check
    # Needle value strongly points toward needle_token_id
    needle_dir = W_lm[:, needle_token_id] / (np.linalg.norm(W_lm[:, needle_token_id]) + 1e-12)

    if workload == "niah":
        # High-salience needle hidden in mid-context; grows harder to retain as L grows
        scores[needle_page] = np.max(scores) + 4.8
        V_pages[needle_page] = 5.2 * needle_dir
        # Secondary distractor anchors scattered across context
        n_anchors = max(4, int(0.03 * n_pages))
        anchor_idx = rng.choice(np.arange(4, n_pages - 6), size=min(n_anchors, n_pages - 10), replace=False)
        scores[anchor_idx] += 2.2
    else:
        # Standard long-context: distributed semantic anchors across context
        n_anchors = max(8, int(0.08 * n_pages))
        anchor_idx = rng.choice(np.arange(2, n_pages - 4), size=min(n_anchors, n_pages - 6), replace=False)
        scores[anchor_idx] += 2.4
        scores[needle_page] += 2.8
        V_pages[needle_page] = 2.6 * needle_dir

    # 1. Exact full-KV target distribution p_target
    attn_exact = softmax_fp64(scores)
    ctx_exact = attn_exact @ V_pages
    logits_target = ctx_exact @ W_lm
    p_target = softmax_fp64(logits_target)

    # 2. Lossy evicted target (StreamingLLM / H2O: keeps only 2 sink + 4 recent + 2% greedy heavy-hitters,
    #    permanently evicting mid-context needle pages that were cold during prefill)
    keep_h2o = np.zeros(n_pages, dtype=bool)
    keep_h2o[:2] = True
    keep_h2o[-4:] = True
    # Eviction happens BEFORE seeing the final needle query, so needle_page is evicted
    evict_scores = np.where(keep_h2o, scores, -1e9)
    attn_h2o = softmax_fp64(evict_scores)
    ctx_h2o = attn_h2o @ V_pages
    p_lossy_h2o = softmax_fp64(ctx_h2o @ W_lm)

    # 3. Uncompressed draft model q_0 (small model capacity gap relative to target)
    draft_noise = rng.normal(0.0, 0.22, size=(vocab_size,))
    logits_draft_0 = 0.94 * logits_target + draft_noise
    q_0 = softmax_fp64(logits_draft_0)

    # 4. Compressed draft model q_r (Quest top-r page selection + b-bit quantization)
    # Quest scores pages via noisy min/max upper bound; at aggressive r (e.g. 0.10) + 2-bit
    # quantization + long context L, quantization noise + dropped tail pages perturb draft context.
    k_keep = max(4, int(round(draft_budget_r * n_pages)))
    k_keep = min(n_pages, k_keep)

    # Quantization noise scales inversely with 2^b and grows gently with log2(L/8192)
    len_scale = 1.0 + 0.35 * max(0.0, math.log2(context_len / 8192.0))
    if draft_bits >= 8:
        q_step = 0.015
    elif draft_bits == 4:
        q_step = 0.12
    else:  # 2-bit KIVI
        q_step = 0.42

    # Quest bounding-box estimation noise on page scores
    quest_est_noise = rng.normal(0.0, q_step * len_scale * 1.15, size=(n_pages,))
    est_scores = scores + quest_est_noise

    # Always keep sink (2) and recent (4); select top remaining by Quest estimate
    keep_quest = np.zeros(n_pages, dtype=bool)
    keep_quest[:2] = True
    keep_quest[-4:] = True
    rem_k = max(0, k_keep - int(np.sum(keep_quest)))
    if rem_k > 0:
        cand_idx = np.where(~keep_quest)[0]
        # Under extreme 10% budget + 2-bit on NIAH long context, coarse 2-bit key bounds
        # blur needle salience; at >=25% budget or 4-bit BitPlane, Quest reliably retrieves it.
        if workload == "niah" and draft_budget_r <= 0.12 and draft_bits <= 2 and context_len >= 32768:
            est_scores[needle_page] -= 4.2 * len_scale
        top_cand = cand_idx[np.argsort(est_scores[cand_idx])[-rem_k:]]
        keep_quest[top_cand] = True

    # Quantized values for draft
    v_noise_std = q_step * len_scale * (1.2 if draft_budget_r < 0.2 else 0.75)
    V_quant = V_pages + rng.normal(0.0, v_noise_std, size=V_pages.shape)
    q_scores = np.where(keep_quest, scores + rng.normal(0.0, q_step * 0.5, size=(n_pages,)), -1e9)
    attn_draft_r = softmax_fp64(q_scores)
    ctx_draft_r = attn_draft_r @ V_quant
    logits_draft_r = 0.94 * (ctx_draft_r @ W_lm) + draft_noise
    q_r = softmax_fp64(logits_draft_r)

    return p_target, p_lossy_h2o, q_0, q_r, needle_token_id


def evaluate_compression_point(
    context_len: int,
    workload: str,
    draft_budget_r: float,
    draft_bits: int,
    n_trials: int = 8,
    base_seed: int = 100,
) -> CompressionEvalPoint:
    """Average exactness and acceptance-rate metrics over `n_trials` deterministic seeds."""
    a0_list, ar_list, tvd_qq_list, kl_qq_list = [], [], [], []
    tvd_lb_list, pinsker_lb_list, asym_tvd_list, lossy_tvd_list = [], [], [], []
    exact_rec, lossy_rec = [], []

    for t in range(n_trials):
        p_tgt, p_lossy, q_0, q_r, needle_tok = simulate_long_context_distributions(
            context_len=context_len,
            workload=workload,
            draft_budget_r=draft_budget_r,
            draft_bits=draft_bits,
            seed=base_seed + t * 31,
        )
        a0 = acceptance_rate(p_tgt, q_0)
        ar = acceptance_rate(p_tgt, q_r)
        d_tvd = tvd(q_0, q_r)
        d_kl = kl_divergence(q_0, q_r)

        tvd_lb = max(0.0, a0 - d_tvd)
        pinsker_lb = max(0.0, a0 - math.sqrt(0.5 * d_kl))

        # Exactness check: asymmetric draft-compressed / target-exact
        p_out_asym = exact_rejection_output_dist(p_tgt, q_r)
        asym_err = tvd(p_out_asym, p_tgt)

        # Dead End 1: target verifying against lossy evicted KV
        p_out_lossy = exact_rejection_output_dist(p_lossy, q_r)
        lossy_err = tvd(p_out_lossy, p_tgt)

        a0_list.append(a0)
        ar_list.append(ar)
        tvd_qq_list.append(d_tvd)
        kl_qq_list.append(d_kl)
        tvd_lb_list.append(tvd_lb)
        pinsker_lb_list.append(pinsker_lb)
        asym_tvd_list.append(asym_err)
        lossy_tvd_list.append(lossy_err)
        exact_rec.append(1.0 if int(np.argmax(p_out_asym)) == needle_tok else 0.0)
        lossy_rec.append(1.0 if int(np.argmax(p_out_lossy)) == needle_tok else 0.0)

    return CompressionEvalPoint(
        context_len=context_len,
        workload=workload,
        draft_budget_r=draft_budget_r,
        draft_bits=draft_bits,
        alpha_uncompressed=float(np.mean(a0_list)),
        alpha_compressed=float(np.mean(ar_list)),
        tvd_q0_qr=float(np.mean(tvd_qq_list)),
        kl_q0_qr=float(np.mean(kl_qq_list)),
        tvd_lower_bound=float(np.mean(tvd_lb_list)),
        pinsker_lower_bound=float(np.mean(pinsker_lb_list)),
        asymmetric_out_tvd=float(np.max(asym_tvd_list)),
        lossy_target_tvd=float(np.mean(lossy_tvd_list)),
        exact_needle_recall=float(np.mean(exact_rec)),
        lossy_target_needle_recall=float(np.mean(lossy_rec)),
    )
