"""Executable multi-model routing, cascade, conformal deferral, and MoA ensemble policies.

Every policy returns a standardized PolicyMetrics record containing accuracy,
exact USD cost, latency quantiles (mean, p50, p95, p99), escalation rate, and
excess error relative to the Frontier-400B oracle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from models import (
    LIGHTWEIGHT_MF_ROUTER,
    ModelTier,
    RouterProfile,
    WorkloadDataset,
)
from theory import (
    conformal_risk_control_threshold,
    lagrange_multitier_selection,
    moa_exact_cost_and_latency,
    pac_ltt_deferral_threshold,
)


@dataclass(frozen=True)
class PolicyMetrics:
    """Standardized evaluation metrics for a routing / cascade / ensemble policy."""

    name: str
    accuracy: float
    avg_cost_usd: float
    cost_per_1k_usd: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    escalation_rate: float
    excess_error_over_frontier: float
    tier_usage: Dict[str, float]


def _summarize_metrics(
    name: str,
    correct: np.ndarray,
    cost_usd: np.ndarray,
    latency_ms: np.ndarray,
    frontier_correct: np.ndarray,
    escalation_rate: float,
    tier_usage: Dict[str, float],
) -> PolicyMetrics:
    acc = float(np.mean(correct))
    avg_cost = float(np.mean(cost_usd))
    # Excess error: fraction of queries where Frontier is right and policy is wrong
    excess_err = float(np.mean((frontier_correct == 1) & (correct == 0)))
    return PolicyMetrics(
        name=name,
        accuracy=acc,
        avg_cost_usd=avg_cost,
        cost_per_1k_usd=avg_cost * 1000.0,
        mean_latency_ms=float(np.mean(latency_ms)),
        p50_latency_ms=float(np.percentile(latency_ms, 50)),
        p95_latency_ms=float(np.percentile(latency_ms, 95)),
        p99_latency_ms=float(np.percentile(latency_ms, 99)),
        escalation_rate=float(escalation_rate),
        excess_error_over_frontier=excess_err,
        tier_usage=tier_usage,
    )


def eval_single_model(
    dataset: WorkloadDataset,
    model_name: str,
    indices: Optional[np.ndarray] = None,
    frontier_name: str = "frontier_400b",
) -> PolicyMetrics:
    """Evaluate a static single-model baseline (Always-8B, Always-70B, Always-400B)."""
    idx = np.arange(dataset.n_queries) if indices is None else indices
    corr = dataset.correct[model_name][idx]
    cost = dataset.cost_usd[model_name][idx]
    lat = dataset.latency_ms[model_name][idx]
    f_corr = dataset.correct[frontier_name][idx]
    return _summarize_metrics(
        name=f"Single({model_name})",
        correct=corr,
        cost_usd=cost,
        latency_ms=lat,
        frontier_correct=f_corr,
        escalation_rate=0.0 if model_name == "small_8b" else 1.0,
        tier_usage={model_name: 1.0},
    )


def eval_pre_generation_router(
    dataset: WorkloadDataset,
    model_names: Sequence[str],
    lam: float,
    router_profile: RouterProfile = LIGHTWEIGHT_MF_ROUTER,
    indices: Optional[np.ndarray] = None,
    frontier_name: str = "frontier_400b",
    seed: int = 101,
    label_prefix: str = "PreRouter",
) -> PolicyMetrics:
    """Evaluate RouteLLM-style Pre-Generation Router using exact Lagrange selection.

    Picks m*(x_i) = argmax_m [P_hat(y_m=1 | x_i) - lam * c_{i,m}] before generation,
    paying router cost & latency on every query and running exactly ONE target model.
    """
    idx = np.arange(dataset.n_queries) if indices is None else indices
    n = len(idx)
    rng = np.random.default_rng(seed)

    probs = np.column_stack([dataset.pre_router_prob[m][idx] for m in model_names])
    costs = np.column_stack([dataset.cost_usd[m][idx] for m in model_names])
    chosen = lagrange_multitier_selection(probs, costs, lam)

    r_cost = router_profile.query_cost(dataset.input_tokens[idx])
    r_lat = router_profile.sample_latency_ms(rng, n, dataset.input_tokens[idx])

    corr = np.zeros(n, dtype=np.int8)
    total_cost = np.array(r_cost, dtype=float)
    total_lat = np.array(r_lat, dtype=float)
    usage: Dict[str, float] = {}

    for m_idx, m_name in enumerate(model_names):
        mask = chosen == m_idx
        usage[m_name] = float(np.mean(mask))
        if np.any(mask):
            corr[mask] = dataset.correct[m_name][idx[mask]]
            total_cost[mask] += dataset.cost_usd[m_name][idx[mask]]
            total_lat[mask] += dataset.latency_ms[m_name][idx[mask]]

    esc_rate = float(np.mean(chosen > 0))
    return _summarize_metrics(
        name=f"{label_prefix}({'->'.join(model_names)},lam={lam:.1f})",
        correct=corr,
        cost_usd=total_cost,
        latency_ms=total_lat,
        frontier_correct=dataset.correct[frontier_name][idx],
        escalation_rate=esc_rate,
        tier_usage=usage,
    )


def eval_confidence_cascade(
    dataset: WorkloadDataset,
    model_names: Sequence[str],
    thresholds: Sequence[float],
    calibrated: bool = True,
    verifier_cost_usd: float = 1.5e-6,
    verifier_latency_ms: float = 4.0,
    indices: Optional[np.ndarray] = None,
    frontier_name: str = "frontier_400b",
    label_prefix: str = "Cascade",
) -> PolicyMetrics:
    """Evaluate M-tier FrugalGPT / Chow's Reject Option sequential confidence cascade.

    Runs model_names[0] first; for each stage k < M-1, if confidence score < thresholds[k],
    escalates serially to model_names[k+1], accumulating BOTH cost and latency of all
    invoked models.
    """
    assert len(thresholds) == len(model_names) - 1, "Need M-1 thresholds for M-tier cascade"
    idx = np.arange(dataset.n_queries) if indices is None else indices
    n = len(idx)

    conf_source = dataset.post_conf_calibrated if calibrated else dataset.post_conf_uncalibrated

    active = np.ones(n, dtype=bool)
    final_corr = np.zeros(n, dtype=np.int8)
    total_cost = np.zeros(n, dtype=float)
    total_lat = np.zeros(n, dtype=float)
    final_tier = np.zeros(n, dtype=int)

    for k, m_name in enumerate(model_names):
        if not np.any(active):
            break
        act_idx = idx[active]
        total_cost[active] += dataset.cost_usd[m_name][act_idx]
        total_lat[active] += dataset.latency_ms[m_name][act_idx]
        final_corr[active] = dataset.correct[m_name][act_idx]
        final_tier[active] = k

        if k < len(model_names) - 1:
            # Score output of stage k with verifier / log-prob confidence
            total_cost[active] += verifier_cost_usd
            total_lat[active] += verifier_latency_ms
            scores = conf_source[m_name][act_idx]
            accept_now = scores >= thresholds[k]
            # Accepted queries exit the cascade; rejected queries stay active for stage k+1
            active_indices = np.where(active)[0]
            active[active_indices[accept_now]] = False

    usage = {m_name: float(np.mean(final_tier == k)) for k, m_name in enumerate(model_names)}
    esc_rate = float(np.mean(final_tier > 0))
    cal_tag = "Cal" if calibrated else "Uncal"
    return _summarize_metrics(
        name=f"{label_prefix}-{cal_tag}({len(model_names)}T)",
        correct=final_corr,
        cost_usd=total_cost,
        latency_ms=total_lat,
        frontier_correct=dataset.correct[frontier_name][idx],
        escalation_rate=esc_rate,
        tier_usage=usage,
    )


def eval_hybrid_router_cascade(
    dataset: WorkloadDataset,
    weak_name: str,
    strong_name: str,
    pre_direct_strong_tau: float,
    pre_direct_weak_tau: float,
    cascade_theta: float,
    router_profile: RouterProfile = LIGHTWEIGHT_MF_ROUTER,
    calibrated: bool = True,
    verifier_cost_usd: float = 1.5e-6,
    verifier_latency_ms: float = 4.0,
    indices: Optional[np.ndarray] = None,
    frontier_name: str = "frontier_400b",
    seed: int = 202,
) -> PolicyMetrics:
    """Evaluate 3-way Hybrid Pre-Router + Confidence Cascade.

    Uses lightweight pre-router Delta_p_pre = P_hat(S|x) - P_hat(W|x):
      1. Delta_p_pre >= pre_direct_strong_tau: route DIRECTLY to Strong (saves weak cost & serial latency).
      2. Delta_p_pre <= pre_direct_weak_tau:   route DIRECTLY to Weak (saves verifier overhead).
      3. Otherwise (uncertain band):           run Weak -> Cascade to Strong if post_conf < cascade_theta.
    """
    idx = np.arange(dataset.n_queries) if indices is None else indices
    n = len(idx)
    rng = np.random.default_rng(seed)

    delta_pre = dataset.pre_router_prob[strong_name][idx] - dataset.pre_router_prob[weak_name][idx]
    conf_source = dataset.post_conf_calibrated if calibrated else dataset.post_conf_uncalibrated
    post_conf = conf_source[weak_name][idx]

    r_cost = router_profile.query_cost(dataset.input_tokens[idx])
    r_lat = router_profile.sample_latency_ms(rng, n, dataset.input_tokens[idx])

    direct_strong = delta_pre >= pre_direct_strong_tau
    direct_weak = (~direct_strong) & (delta_pre <= pre_direct_weak_tau)
    band_cascade = (~direct_strong) & (~direct_weak)
    cascade_escalate = band_cascade & (post_conf < cascade_theta)
    cascade_accept = band_cascade & (~cascade_escalate)

    corr = np.zeros(n, dtype=np.int8)
    total_cost = np.array(r_cost, dtype=float)
    total_lat = np.array(r_lat, dtype=float)

    # 1. Direct Strong
    corr[direct_strong] = dataset.correct[strong_name][idx[direct_strong]]
    total_cost[direct_strong] += dataset.cost_usd[strong_name][idx[direct_strong]]
    total_lat[direct_strong] += dataset.latency_ms[strong_name][idx[direct_strong]]

    # 2. Direct Weak
    corr[direct_weak] = dataset.correct[weak_name][idx[direct_weak]]
    total_cost[direct_weak] += dataset.cost_usd[weak_name][idx[direct_weak]]
    total_lat[direct_weak] += dataset.latency_ms[weak_name][idx[direct_weak]]

    # 3a. Cascade Accept Weak
    corr[cascade_accept] = dataset.correct[weak_name][idx[cascade_accept]]
    total_cost[cascade_accept] += dataset.cost_usd[weak_name][idx[cascade_accept]] + verifier_cost_usd
    total_lat[cascade_accept] += dataset.latency_ms[weak_name][idx[cascade_accept]] + verifier_latency_ms

    # 3b. Cascade Escalate Weak -> Strong
    corr[cascade_escalate] = dataset.correct[strong_name][idx[cascade_escalate]]
    total_cost[cascade_escalate] += (
        dataset.cost_usd[weak_name][idx[cascade_escalate]]
        + verifier_cost_usd
        + dataset.cost_usd[strong_name][idx[cascade_escalate]]
    )
    total_lat[cascade_escalate] += (
        dataset.latency_ms[weak_name][idx[cascade_escalate]]
        + verifier_latency_ms
        + dataset.latency_ms[strong_name][idx[cascade_escalate]]
    )

    used_strong = direct_strong | cascade_escalate
    usage = {
        weak_name: float(np.mean(~used_strong)),
        strong_name: float(np.mean(used_strong)),
        "direct_strong_frac": float(np.mean(direct_strong)),
        "cascade_escalate_frac": float(np.mean(cascade_escalate)),
    }
    return _summarize_metrics(
        name=f"Hybrid({weak_name}->{strong_name})",
        correct=corr,
        cost_usd=total_cost,
        latency_ms=total_lat,
        frontier_correct=dataset.correct[frontier_name][idx],
        escalation_rate=float(np.mean(used_strong)),
        tier_usage=usage,
    )


def eval_conformal_deferral(
    dataset: WorkloadDataset,
    weak_name: str,
    strong_name: str,
    cal_indices: np.ndarray,
    test_indices: np.ndarray,
    alpha: float,
    mode: str = "crc",
    calibrated: bool = True,
    delta: float = 0.05,
    frontier_name: str = "frontier_400b",
) -> Tuple[float, PolicyMetrics]:
    """Fit deferral threshold on calibration split and evaluate on held-out test split.

    Controls excess error over strong model:
        L_i(theta) = 1[score_i >= theta AND y_W = 0 AND y_S = 1].

    Modes:
      - "crc":           Split Conformal Risk Control (E[R] <= alpha)
      - "pac_ltt":       PAC Learn-Then-Test with Clopper-Pearson UCB (P(R <= alpha) >= 1 - delta)
      - "naive_softmax": Naive uncalibrated threshold theta = 1 - alpha (no finite-sample calibration)
    """
    conf_source = dataset.post_conf_calibrated if calibrated else dataset.post_conf_uncalibrated
    cal_scores = conf_source[weak_name][cal_indices]
    cal_excess_loss = (
        (dataset.correct[weak_name][cal_indices] == 0)
        & (dataset.correct[strong_name][cal_indices] == 1)
    ).astype(int)

    if mode == "crc":
        theta = conformal_risk_control_threshold(cal_scores, cal_excess_loss, alpha=alpha, loss_bound=1.0)
    elif mode == "pac_ltt":
        theta = pac_ltt_deferral_threshold(cal_scores, cal_excess_loss, alpha=alpha, delta=delta)
    elif mode == "naive_softmax":
        theta = 1.0 - alpha
    else:
        raise ValueError(f"Unknown conformal deferral mode: {mode}")

    metrics = eval_confidence_cascade(
        dataset=dataset,
        model_names=[weak_name, strong_name],
        thresholds=[theta],
        calibrated=calibrated,
        indices=test_indices,
        frontier_name=frontier_name,
        label_prefix=f"Defer-{mode}(a={alpha:.2f})",
    )
    return theta, metrics


def eval_moa_ensemble(
    dataset: WorkloadDataset,
    proposer_model: ModelTier,
    aggregator_model: ModelTier,
    k_proposers: int = 3,
    correlation_rho: float = 0.65,
    aggregator_discrimination: float = 0.94,
    aggregator_sycophancy: float = 0.05,
    unanimous_wrong_override: float = 0.15,
    indices: Optional[np.ndarray] = None,
    frontier_name: str = "frontier_400b",
    seed: int = 303,
) -> PolicyMetrics:
    """Simulate K-proposer Mixture-of-Agents (MoA) + Aggregator on the workload.

    Uses the exact Gaussian copula matching each tier's proposer accuracy and pairwise
    correlation rho, charges exact aggregator input token scaling (L_in + K*L_out + 40),
    and models parallel proposer straggler latency max_{j=1..K} L_j + serial aggregator latency.
    """
    idx = np.arange(dataset.n_queries) if indices is None else indices
    n = len(idx)
    rng = np.random.default_rng(seed)

    tiers = dataset.tiers[idx]
    in_toks = dataset.input_tokens[idx]
    out_toks = dataset.output_tokens[idx]

    tier_acc = np.array(proposer_model.tier_accuracy, dtype=float)
    tau = norm.ppf(np.clip(tier_acc[tiers], 1e-5, 1.0 - 1e-5))

    rho = float(np.clip(correlation_rho, 0.0, 0.999))
    z_common = rng.standard_normal(n)
    eps = rng.standard_normal((n, k_proposers))
    latent = tau[:, None] + np.sqrt(rho) * z_common[:, None] + np.sqrt(1.0 - rho) * eps
    proposer_correct = (latent > 0.0).astype(np.int8)
    n_correct = np.sum(proposer_correct, axis=1)

    # Aggregator synthesis accuracy conditioned on number of correct proposers
    p_agg = np.empty(n, dtype=float)
    p_agg[n_correct == k_proposers] = 0.995
    p_agg[n_correct == 0] = unanimous_wrong_override
    maj_right = (n_correct > 0) & (n_correct < k_proposers) & (n_correct > k_proposers / 2.0)
    min_right = (n_correct > 0) & (n_correct < k_proposers) & (n_correct <= k_proposers / 2.0)
    p_agg[maj_right] = min(0.995, aggregator_discrimination + 0.5 * (1.0 - aggregator_discrimination))
    p_agg[min_right] = aggregator_discrimination * (1.0 - aggregator_sycophancy)

    moa_correct = (rng.random(n) < p_agg).astype(np.int8)

    # Exact cost accounting: K proposers + 1 aggregator seeing K*L_out extra input tokens
    costs = np.empty(n, dtype=float)
    agg_in_toks = np.empty(n, dtype=float)
    for i in range(n):
        c_i, a_in = moa_exact_cost_and_latency(
            k_proposers=k_proposers,
            proposer_tier_cost_in=proposer_model.input_cost_per_1m,
            proposer_tier_cost_out=proposer_model.output_cost_per_1m,
            aggregator_tier_cost_in=aggregator_model.input_cost_per_1m,
            aggregator_tier_cost_out=aggregator_model.output_cost_per_1m,
            input_tokens=in_toks[i],
            output_tokens=out_toks[i],
        )
        costs[i] = c_i
        agg_in_toks[i] = a_in

    # Latency: parallel proposers (max of K straggler latencies) + serial aggregator
    prop_lats = np.column_stack(
        [proposer_model.sample_latency_ms(rng, n, in_toks, out_toks) for _ in range(k_proposers)]
    )
    max_prop_lat = np.max(prop_lats, axis=1)
    agg_lat = aggregator_model.sample_latency_ms(rng, n, agg_in_toks, out_toks)
    total_lat = max_prop_lat + agg_lat

    return _summarize_metrics(
        name=f"MoA(K={k_proposers}x{proposer_model.name}+{aggregator_model.name},rho={rho:.2f})",
        correct=moa_correct,
        cost_usd=costs,
        latency_ms=total_lat,
        frontier_correct=dataset.correct[frontier_name][idx],
        escalation_rate=1.0,
        tier_usage={proposer_model.name: float(k_proposers), aggregator_model.name: 1.0},
    )
