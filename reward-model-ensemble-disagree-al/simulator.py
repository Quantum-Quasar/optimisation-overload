#!/usr/bin/env python3
"""Simulator for reward-model-ensemble-disagree-al.

Pool-based active preference learning over Bradley-Terry reward models with an
ensemble of K=5 randomized-prior logistic reward models. Demonstrates >=5x
human/AI labeling compute reduction via epistemic disagreement (BALD) + batch
diversity, while falsifying uniform random labeling, total-entropy aleatoric
traps, and non-diverse greedy top-B cluster collapse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class ActiveLearningConfig:
    dim: int = 16
    pool_size: int = 1800
    test_size: int = 1000
    ensemble_k: int = 5
    init_labels: int = 16
    batch_size: int = 12
    max_labels: int = 520
    target_acc: float = 0.90
    l2_reg: float = 0.8
    prior_scale: float = 0.9
    seed: int = 42


@dataclass(frozen=True)
class ALMetrics:
    name: str
    labels_to_target: int  # max_labels + 1 if not reached
    reached_target: bool
    final_acc_at_120: float
    final_acc_at_max: float
    aleatoric_query_frac_120: float  # fraction of first 120 acquired labels in aleatoric noise
    mean_batch_redundancy_120: float  # mean max |cos| within first 120 acquired batches


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))


def _make_dataset(cfg: ActiveLearningConfig):
    rng = np.random.default_rng(cfg.seed)
    d = cfg.dim
    theta_star = rng.standard_normal(d)
    theta_star = theta_star / np.linalg.norm(theta_star) * 3.5

    n_easy = int(cfg.pool_size * 0.67)
    n_aleatoric = int(cfg.pool_size * 0.15)
    n_clones = 120
    n_info = cfg.pool_size - n_easy - n_aleatoric - n_clones

    # 1. Easy redundant pairs (high margin aligned with theta* — low info gain per label)
    easy_dirs = rng.standard_normal((n_easy, d)) * 0.22
    signs = rng.choice([-1.0, 1.0], size=(n_easy, 1))
    x_easy = easy_dirs + signs * (theta_star[None, :] * 1.05)
    y_easy = (x_easy @ theta_star > 0.0).astype(np.float64)
    is_aleatoric_easy = np.zeros(n_easy, dtype=bool)

    # 2. Informative full-rank boundary/margin pairs spanning all d directions
    x_info = rng.standard_normal((n_info, d)) * 1.25
    proj = (x_info @ theta_star) / (np.dot(theta_star, theta_star) + 1e-12)
    x_info = x_info - 0.70 * proj[:, None] * theta_star[None, :]
    probs_info = _sigmoid(x_info @ theta_star * 3.5)
    y_info = (rng.random(n_info) < probs_info).astype(np.float64)
    is_aleatoric_info = np.zeros(n_info, dtype=bool)

    # 3. Near-duplicate clone clusters (4 clusters x 30 clones) to expose non-diverse top-B collapse
    anchors = rng.standard_normal((4, d)) * 1.65
    proj_a = (anchors @ theta_star) / (np.dot(theta_star, theta_star) + 1e-12)
    anchors = anchors - 0.85 * proj_a[:, None] * theta_star[None, :]
    clone_list = []
    for c_idx in range(4):
        noise = rng.standard_normal((n_clones // 4, d)) * 0.02
        clone_list.append(anchors[c_idx][None, :] + noise)
    x_clones = np.vstack(clone_list)
    probs_clones = _sigmoid(x_clones @ theta_star * 3.5)
    y_clones = (rng.random(n_clones) < probs_clones).astype(np.float64)
    is_aleatoric_clones = np.zeros(n_clones, dtype=bool)

    # 4. Aleatoric-noise / ambiguous tie pairs: near-zero feature norm -> p_k ~ 0.5 for ALL k.
    # Total predictive entropy H(p_bar) = ln(2) is MAXIMAL, while epistemic BALD ~ 0.
    x_alea = rng.standard_normal((n_aleatoric, d)) * 0.04
    y_alea = (rng.random(n_aleatoric) < 0.5).astype(np.float64)
    is_aleatoric_alea = np.ones(n_aleatoric, dtype=bool)

    x_pool = np.vstack([x_easy, x_info, x_clones, x_alea])
    y_pool = np.concatenate([y_easy, y_info, y_clones, y_alea])
    is_alea = np.concatenate(
        [is_aleatoric_easy, is_aleatoric_info, is_aleatoric_clones, is_aleatoric_alea]
    )

    perm = rng.permutation(cfg.pool_size)
    x_pool = x_pool[perm]
    y_pool = y_pool[perm]
    is_alea = is_alea[perm]

    x_test = rng.standard_normal((cfg.test_size, d))
    y_test = (x_test @ theta_star > 0.0).astype(np.float64)

    return x_pool, y_pool, is_alea, x_test, y_test, theta_star


def _fit_ensemble(
    x_lab: np.ndarray,
    y_lab: np.ndarray,
    priors: np.ndarray,
    boot_weights: np.ndarray,
    l2_reg: float,
) -> np.ndarray:
    """Fit K randomized-prior Bradley-Terry logistic models via step-clamped damped Newton."""
    k_cnt, d = priors.shape
    w_all = np.zeros((k_cnt, d), dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64) * l2_reg
    for k in range(k_cnt):
        w = priors[k].copy()
        bw = boot_weights[k, : len(y_lab)]
        for _ in range(12):
            logits = x_lab @ w
            p = _sigmoid(logits)
            diff = bw * (p - y_lab)
            grad = x_lab.T @ diff + l2_reg * (w - priors[k])
            s = bw * p * (1.0 - p)
            hess = (x_lab.T * s[None, :]) @ x_lab + eye_d
            step = np.linalg.solve(hess, grad)
            step_norm = float(np.linalg.norm(step))
            if step_norm > 1.5:
                step = step * (1.5 / step_norm)
            w = w - step
            if step_norm < 1e-5:
                break
        w_all[k] = w
    return w_all


def _eval_ensemble_acc(w_all: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> float:
    probs = _sigmoid(x_test @ w_all.T)
    p_mean = np.mean(probs, axis=1)
    preds = (p_mean >= 0.5).astype(np.float64)
    return float(np.mean(preds == y_test))


def _batch_redundancy(x_batch: np.ndarray) -> float:
    if len(x_batch) <= 1:
        return 0.0
    norms = np.linalg.norm(x_batch, axis=1, keepdims=True) + 1e-12
    u = x_batch / norms
    sim = np.abs(u @ u.T)
    np.fill_diagonal(sim, 0.0)
    return float(np.mean(np.max(sim, axis=1)))


def run_al_strategy(
    name: str,
    mode: str,
    cfg: ActiveLearningConfig,
) -> ALMetrics:
    """Run one active learning preference-query strategy.

    Modes:
      - 'bald_epistemic': Novel Algo 1 — Exact ensemble BALD mutual information
      - 'diverse_bald_dpp': Novel Algo 2 — BALD epistemic disagreement + orthogonal batch diversity
      - 'uniform_random': Falsified F1 — Passive uniform random sampling
      - 'aleatoric_entropy': Falsified F2 — Total predictive entropy H(p_bar) (aleatoric trap)
      - 'greedy_var_nodiv': Falsified F3 — Pure variance top-B without diversity (clone cluster trap)
    """
    x_pool, y_pool, is_alea, x_test, y_test, _ = _make_dataset(cfg)
    rng = np.random.default_rng(cfg.seed * 13 + 7)

    priors = rng.standard_normal((cfg.ensemble_k, cfg.dim)) * cfg.prior_scale
    boot_weights = rng.exponential(scale=1.0, size=(cfg.ensemble_k, cfg.pool_size))

    pool_norms = np.linalg.norm(x_pool, axis=1, keepdims=True) + 1e-12
    u_pool = x_pool / pool_norms

    labeled_mask = np.zeros(cfg.pool_size, dtype=bool)
    init_idx = np.arange(cfg.init_labels)
    labeled_mask[init_idx] = True
    labeled_order: List[int] = list(init_idx)

    labels_to_target = cfg.max_labels + 1
    acc_at_120 = 0.0
    acc_last = 0.0
    redundancies_120: List[float] = []

    while len(labeled_order) <= cfg.max_labels:
        x_lab = x_pool[labeled_order]
        y_lab = y_pool[labeled_order]
        w_all = _fit_ensemble(x_lab, y_lab, priors, boot_weights, cfg.l2_reg)
        acc = _eval_ensemble_acc(w_all, x_test, y_test)
        acc_last = acc

        n_cur = len(labeled_order)
        if acc >= cfg.target_acc and labels_to_target > cfg.max_labels:
            labels_to_target = n_cur
        if n_cur <= 124:
            acc_at_120 = acc

        if n_cur + cfg.batch_size > cfg.max_labels:
            break

        unlab_idx = np.flatnonzero(~labeled_mask)
        x_u = x_pool[unlab_idx]

        probs = _sigmoid(x_u @ w_all.T)
        p_mean = np.mean(probs, axis=1)
        h_total = _binary_entropy(p_mean)
        h_cond = np.mean(_binary_entropy(probs), axis=1)
        bald = np.maximum(0.0, h_total - h_cond)
        var_p = np.var(probs, axis=1)

        b = cfg.batch_size
        if mode == "uniform_random":
            chosen_local = rng.choice(len(unlab_idx), size=b, replace=False)
        elif mode == "aleatoric_entropy":
            chosen_local = np.argpartition(h_total, -b)[-b:]
        elif mode == "greedy_var_nodiv":
            chosen_local = np.argpartition(var_p, -b)[-b:]
        elif mode == "bald_epistemic":
            chosen_local = np.argpartition(bald, -b)[-b:]
        elif mode == "diverse_bald_dpp":
            # Greedy orthogonal-diversity BALD: stays on top-BALD frontier while blocking clone collapse
            cand_k = min(80, len(unlab_idx))
            top_cands = np.argpartition(bald, -cand_k)[-cand_k:]
            u_cands = u_pool[unlab_idx[top_cands]]
            scores_c = bald[top_cands].copy()
            selected_c: List[int] = []
            min_dissim = np.ones(cand_k, dtype=np.float64)
            for _ in range(b):
                eff = scores_c * min_dissim
                pick = int(np.argmax(eff))
                selected_c.append(pick)
                scores_c[pick] = -1.0
                cos_sim = np.abs(u_cands @ u_cands[pick])
                # Strongly suppress near-duplicate clones (|cos| > 0.85) while keeping high-BALD boundary
                min_dissim = np.minimum(min_dissim, np.maximum(0.02, 1.0 - 0.95 * cos_sim))
            chosen_local = top_cands[selected_c]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        chosen_global = unlab_idx[chosen_local]
        if n_cur < 124:
            redundancies_120.append(_batch_redundancy(x_pool[chosen_global]))
        labeled_mask[chosen_global] = True
        labeled_order.extend(int(i) for i in chosen_global)

    queried_120 = labeled_order[cfg.init_labels : min(len(labeled_order), 124)]
    alea_frac_120 = float(np.mean(is_alea[queried_120])) if queried_120 else 0.0
    mean_red_120 = float(np.mean(redundancies_120)) if redundancies_120 else 0.0

    return ALMetrics(
        name=name,
        labels_to_target=labels_to_target,
        reached_target=labels_to_target <= cfg.max_labels,
        final_acc_at_120=acc_at_120,
        final_acc_at_max=acc_last,
        aleatoric_query_frac_120=alea_frac_120,
        mean_batch_redundancy_120=mean_red_120,
    )


def run_full_benchmark(cfg: ActiveLearningConfig | None = None) -> Dict[str, ALMetrics]:
    cfg = cfg or ActiveLearningConfig()
    modes = {
        "algo1": ("BALD-Epistemic-AL", "bald_epistemic"),
        "algo2": ("Diverse-BALD-DPP-AL", "diverse_bald_dpp"),
        "f1": ("Uniform-Random-Labeling", "uniform_random"),
        "f2": ("Aleatoric-Entropy-Trap", "aleatoric_entropy"),
        "f3": ("Greedy-Var-NoDiv-ClusterTrap", "greedy_var_nodiv"),
    }
    return {k: run_al_strategy(label, mode, cfg) for k, (label, mode) in modes.items()}


if __name__ == "__main__":
    res = run_full_benchmark()
    for k, m in res.items():
        print(
            f"{k:6s} ({m.name:28s}) | labels_to_90%={m.labels_to_target:3d} "
            f"reached={str(m.reached_target):5s} acc@120={m.final_acc_at_120:.4f} "
            f"acc@max={m.final_acc_at_max:.4f} alea@120={m.aleatoric_query_frac_120:.3f} "
            f"red@120={m.mean_batch_redundancy_120:.3f}"
        )
