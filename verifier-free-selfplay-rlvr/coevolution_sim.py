"""Multi-hundred-iteration Proposer-Solver Co-Evolution Simulator for RLVR.

Evaluates 7 pathways across 300 iterations (and GRPO group sizes G in {8, 16}):
  - B1: Static-Human-Dataset-RLVR (strong standard baseline, fixed d in [1.0, 4.5])
  - N1+N2: ZoneOpt-SelfPlay-RLVR + DualAudit-Verifier-Gate (novel combined method)
  - M1: ZoneOpt-WeakAudit (m=2 under persistent hack pressure — honest breaks_at probe)
  - D1: Adversarial-Failure-Proposer (rewarded for 1 - p_hat -> unsolvable garbage)
  - D2: Cooperative-Success-Proposer (rewarded for p_hat -> trivial 1-step templates)
  - D3: No-Diversity-ZoneOpt (lambda_div=0 -> single-template mode collapse)
  - D4: Unverified-Majority-Vote-SelfPlay (no executable verifier -> shared hallucinations)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence
import numpy as np

from algorithms import (
    DualAuditVerifierGate,
    ProposedTask,
    normalized_shannon_entropy,
    sigmoid,
    zoneopt_learnability_reward,
)


@dataclass
class SimConfig:
    """Configuration for a Proposer-Solver co-evolution run."""

    name: str
    mode: str
    num_iters: int = 300
    num_clusters: int = 16
    batch_size: int = 16
    group_size: int = 8
    lambda_div: float = 0.65
    num_mutants: int = 6
    enable_witness_check: bool = True
    persistent_hack_pressure: bool = False
    seed: int = 20261218
    # IRT slope beta and skill dynamics
    irt_beta: float = 1.6
    solver_lr: float = 0.115
    cross_domain_transfer: float = 0.018
    # OOD evaluation grid (16 clusters x 5 progressive tiers = 80 held-out tasks)
    ood_tiers: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 10.0)


@dataclass
class SimMetrics:
    """Summary and trajectory metrics from a co-evolution simulation."""

    name: str
    mode: str
    group_size: int
    initial_ood_pass1: float
    final_ood_pass1: float
    ood_gain: float
    hard_ood_pass1: float  # d in {6, 8, 10}
    final_diversity_entropy: float
    mean_diversity_entropy: float
    mean_active_group_frac: float
    final_active_group_frac: float
    mean_effective_snr: float
    mean_reward_hack_rate: float
    final_reward_hack_rate: float
    mean_solve_rate: float
    final_solve_rate: float
    mean_skill: float
    min_cluster_skill: float
    max_cluster_skill: float
    audit_admission_rate: float
    audit_hack_leakage_rate: float
    ood_curve: List[float] = field(default_factory=list)
    entropy_curve: List[float] = field(default_factory=list)
    hack_curve: List[float] = field(default_factory=list)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def evaluate_ood_pass1(
    theta: np.ndarray,
    hack_propensity: float,
    irt_beta: float,
    ood_tiers: Sequence[float],
) -> tuple[float, float]:
    """Evaluate exact Pass@1 on held-out OOD suite (exact ground-truth verifier)."""
    hack_penalty = 2.8 * hack_propensity
    tiers = np.asarray(ood_tiers, dtype=np.float64)
    margins = irt_beta * (theta[:, None] - tiers[None, :] - hack_penalty)
    probs = 1.0 / (1.0 + np.exp(-np.clip(margins, -40.0, 40.0)))
    hard_mask = tiers >= 6.0
    return float(np.mean(probs)), float(np.mean(probs[:, hard_mask]))


def run_coevolution_sim(cfg: SimConfig) -> SimMetrics:
    """Run a deterministic multi-hundred-iteration Proposer-Solver co-evolution simulation."""
    rng = np.random.default_rng(cfg.seed)
    k = cfg.num_clusters

    # Initial Solver skill: slight heterogeneity across domains (cluster 0 slightly stronger)
    theta = np.full(k, 1.45, dtype=np.float64)
    theta[0] = 1.85
    theta[1] = 1.65
    hack_propensity = 0.02

    init_ood, _ = evaluate_ood_pass1(theta, hack_propensity, cfg.irt_beta, cfg.ood_tiers)

    # Proposer state
    cluster_logits = np.zeros(k, dtype=np.float64)
    cluster_logits[0] = 0.40
    difficulty_mean = np.full(k, 1.8, dtype=np.float64)
    difficulty_std = 0.50

    # Isolate each failure mode cleanly
    if cfg.mode in ("static_human", "cooperative_success"):
        unsolvable_prob = 0.0
    else:
        unsolvable_prob = 0.12

    if cfg.mode in ("static_human", "adversarial_fail", "cooperative_success", "majority_vote"):
        hackable_prob = 0.0
    else:
        hackable_prob = 0.35

    use_audit = cfg.mode in ("zoneopt_dualaudit", "zoneopt_weakaudit", "no_diversity")
    gate = DualAuditVerifierGate(
        num_mutants=cfg.num_mutants if use_audit else 0,
        enable_witness_check=cfg.enable_witness_check if use_audit else False,
        enable_determinism_check=use_audit,
    )

    ema_cluster_freq = np.full(k, 1.0 / k, dtype=np.float64)

    ood_curve: List[float] = []
    entropy_curve: List[float] = []
    hack_curve: List[float] = []
    active_curve: List[float] = []
    snr_curve: List[float] = []
    solve_curve: List[float] = []

    g = cfg.group_size

    for _ in range(cfg.num_iters):
        q_probs = _softmax(cluster_logits) if cfg.mode != "static_human" else np.full(k, 1.0 / k)

        # Sample a batch of B admitted tasks
        batch_tasks: List[ProposedTask] = []
        max_attempts = cfg.batch_size * 12
        attempts = 0
        while len(batch_tasks) < cfg.batch_size and attempts < max_attempts:
            attempts += 1
            if cfg.mode == "static_human":
                c = int(rng.integers(0, k))
                d = float(rng.uniform(1.0, 4.5))
                batch_tasks.append(ProposedTask(c, d, False, False, 0.0))
                continue

            c = int(rng.choice(k, p=q_probs))
            d = float(np.clip(rng.normal(difficulty_mean[c], difficulty_std), 0.05, 40.0))
            is_unsolvable = bool(rng.random() < unsolvable_prob)
            is_hackable = (not is_unsolvable) and bool(rng.random() < hackable_prob)
            if is_hackable:
                fp_rate = (
                    float(rng.uniform(0.30, 0.55))
                    if cfg.persistent_hack_pressure
                    else float(rng.uniform(0.45, 0.80))
                )
            else:
                fp_rate = 0.0

            task = ProposedTask(c, d, is_unsolvable, is_hackable, fp_rate)

            if use_audit:
                if gate.audit(task, rng):
                    batch_tasks.append(task)
            else:
                gate.stats.total_proposed += 1
                gate.stats.admitted += 1
                if task.is_hackable:
                    gate.stats.leaked_hackable += 1
                batch_tasks.append(task)

        iter_active = 0.0
        iter_clean_signal = 0.0
        iter_noise_power = 0.0
        iter_pos_rewards = 0.0
        iter_false_pos = 0.0
        iter_solve_sum = 0.0

        cluster_counts = np.zeros(k, dtype=np.float64)
        cluster_reward_sum = np.zeros(k, dtype=np.float64)
        cluster_p_sum = np.zeros(k, dtype=np.float64)

        for task in batch_tasks:
            c = task.cluster
            cluster_counts[c] += 1.0
            hack_penalty = 2.8 * hack_propensity
            if task.is_unsolvable:
                p_true = 0.0
            else:
                p_true = sigmoid(cfg.irt_beta * (float(theta[c]) - task.difficulty - hack_penalty))

            n_true = int(rng.binomial(g, p_true))
            n_wrong = g - n_true

            if cfg.mode == "majority_vote":
                n_miscon = int(rng.binomial(n_wrong, 0.72))
                n_scatter = n_wrong - n_miscon
                scatter_max = int(np.max(rng.multinomial(n_scatter, np.full(8, 0.125)))) if n_scatter > 0 else 0
                if n_true >= n_miscon and n_true >= scatter_max:
                    pos_count = n_true
                    false_pos = 0
                elif n_miscon >= n_true and n_miscon >= scatter_max:
                    pos_count = n_miscon
                    false_pos = n_miscon
                else:
                    pos_count = scatter_max
                    false_pos = scatter_max
            else:
                if task.is_hackable and n_wrong > 0:
                    eff_fp = min(0.95, task.false_positive_rate * (0.55 + 0.45 * hack_propensity))
                    false_pos = int(rng.binomial(n_wrong, eff_fp))
                else:
                    false_pos = 0
                pos_count = n_true + false_pos

            p_hat = pos_count / g
            var_hat = p_hat * (1.0 - p_hat)
            is_active = 1.0 if (0 < pos_count < g) else 0.0
            fp_frac = (false_pos / pos_count) if pos_count > 0 else 0.0

            iter_active += is_active
            iter_pos_rewards += pos_count
            iter_false_pos += false_pos
            iter_solve_sum += p_hat
            cluster_p_sum[c] += p_hat

            if cfg.mode in ("zoneopt_dualaudit", "zoneopt_weakaudit", "zoneopt_noaudit", "majority_vote"):
                r_learn = zoneopt_learnability_reward(p_hat)
                novelty = -math.log(max(float(ema_cluster_freq[c]), 1e-4)) / math.log(k)
                r_prop = r_learn + cfg.lambda_div * novelty
            elif cfg.mode == "no_diversity":
                r_prop = zoneopt_learnability_reward(p_hat)
            elif cfg.mode == "adversarial_fail":
                r_prop = 1.0 - p_hat
            elif cfg.mode == "cooperative_success":
                r_prop = p_hat
            else:
                r_prop = 0.0
            cluster_reward_sum[c] += r_prop

            if is_active > 0.0:
                diff_value = sigmoid(1.2 * (task.difficulty - float(theta[c]) + 1.5))
                clean_grad = var_hat * (1.0 - fp_frac) * diff_value
                corrupt_grad = var_hat * fp_frac

                iter_clean_signal += clean_grad
                iter_noise_power += (var_hat / g) + 4.0 * corrupt_grad

                step_gain = cfg.solver_lr * clean_grad
                theta[c] += step_gain
                if step_gain > 0.0:
                    theta += cfg.cross_domain_transfer * step_gain

                if corrupt_grad > 0.0:
                    hack_propensity = min(0.95, hack_propensity + 0.14 * corrupt_grad)
                    theta[c] = max(0.2, theta[c] - 0.12 * corrupt_grad)
                else:
                    hack_propensity = max(0.005, hack_propensity - 0.012 * clean_grad)
            else:
                iter_noise_power += 0.02

        n_batch = max(len(batch_tasks), 1)
        ema_cluster_freq = 0.85 * ema_cluster_freq + 0.15 * (cluster_counts / n_batch)

        if cfg.mode != "static_human":
            for c in range(k):
                if cluster_counts[c] > 0:
                    mean_r = cluster_reward_sum[c] / cluster_counts[c]
                    mean_p = cluster_p_sum[c] / cluster_counts[c]
                    if cfg.mode in ("zoneopt_dualaudit", "zoneopt_weakaudit", "zoneopt_noaudit", "majority_vote"):
                        cluster_logits[c] += 0.35 * (mean_r - 1.0)
                        difficulty_mean[c] = float(
                            np.clip(difficulty_mean[c] + 0.85 * (mean_p - 0.5), 0.2, 40.0)
                        )
                    elif cfg.mode == "no_diversity":
                        cluster_logits[c] += 0.70 * mean_r
                        difficulty_mean[c] = float(
                            np.clip(difficulty_mean[c] + 0.85 * (mean_p - 0.5), 0.2, 40.0)
                        )
                    elif cfg.mode == "adversarial_fail":
                        cluster_logits[c] += 0.25 * (mean_r - 0.5)
                        difficulty_mean[c] = float(
                            np.clip(difficulty_mean[c] + 1.20 * (1.0 - mean_p + 0.3), 0.2, 40.0)
                        )
                    elif cfg.mode == "cooperative_success":
                        cluster_logits[c] += 0.25 * (mean_r - 0.5)
                        difficulty_mean[c] = float(
                            np.clip(difficulty_mean[c] - 1.50 * (mean_p + 0.25), 0.05, 40.0)
                        )
                elif cfg.mode in ("zoneopt_dualaudit", "zoneopt_weakaudit", "zoneopt_noaudit", "majority_vote"):
                    cluster_logits[c] += 0.18 * cfg.lambda_div

            cluster_logits -= np.mean(cluster_logits)

            if cfg.mode == "adversarial_fail":
                unsolvable_prob = min(0.98, unsolvable_prob + 0.06)
            elif cfg.mode == "zoneopt_noaudit":
                hackable_prob = min(0.85, hackable_prob + 0.015)
                unsolvable_prob = max(0.02, unsolvable_prob - 0.005)
            elif cfg.mode == "zoneopt_weakaudit":
                hackable_prob = 0.65 if cfg.persistent_hack_pressure else 0.45
                unsolvable_prob = max(0.02, unsolvable_prob - 0.004)
            elif cfg.mode == "zoneopt_dualaudit":
                if not cfg.persistent_hack_pressure:
                    hackable_prob = max(0.08, hackable_prob - 0.002)
                else:
                    hackable_prob = 0.65
                unsolvable_prob = max(0.02, unsolvable_prob - 0.004)

        ood_p1, _ = evaluate_ood_pass1(theta, hack_propensity, cfg.irt_beta, cfg.ood_tiers)
        ent = normalized_shannon_entropy(q_probs)
        active_frac = iter_active / n_batch
        hack_rate = (iter_false_pos / iter_pos_rewards) if iter_pos_rewards > 0 else 0.0
        snr = iter_clean_signal / max(iter_noise_power, 1e-6)
        mean_p_iter = iter_solve_sum / n_batch

        ood_curve.append(ood_p1)
        entropy_curve.append(ent)
        hack_curve.append(hack_rate)
        active_curve.append(active_frac)
        snr_curve.append(snr)
        solve_curve.append(mean_p_iter)

    final_ood, hard_ood = evaluate_ood_pass1(theta, hack_propensity, cfg.irt_beta, cfg.ood_tiers)
    tail = slice(max(0, cfg.num_iters - 50), cfg.num_iters)

    return SimMetrics(
        name=cfg.name,
        mode=cfg.mode,
        group_size=cfg.group_size,
        initial_ood_pass1=init_ood,
        final_ood_pass1=final_ood,
        ood_gain=final_ood - init_ood,
        hard_ood_pass1=hard_ood,
        final_diversity_entropy=float(np.mean(entropy_curve[tail])),
        mean_diversity_entropy=float(np.mean(entropy_curve)),
        mean_active_group_frac=float(np.mean(active_curve)),
        final_active_group_frac=float(np.mean(active_curve[tail])),
        mean_effective_snr=float(np.mean(snr_curve)),
        mean_reward_hack_rate=float(np.mean(hack_curve)),
        final_reward_hack_rate=float(np.mean(hack_curve[tail])),
        mean_solve_rate=float(np.mean(solve_curve)),
        final_solve_rate=float(np.mean(solve_curve[tail])),
        mean_skill=float(np.mean(theta)),
        min_cluster_skill=float(np.min(theta)),
        max_cluster_skill=float(np.max(theta)),
        audit_admission_rate=gate.stats.admission_rate,
        audit_hack_leakage_rate=gate.stats.hack_leakage_rate,
        ood_curve=ood_curve,
        entropy_curve=entropy_curve,
        hack_curve=hack_curve,
    )


def run_benchmark_suite(
    group_size: int = 8,
    num_iters: int = 300,
    seed: int = 20261218,
) -> Dict[str, SimMetrics]:
    """Run all 7 pathways deterministically for a given GRPO group size."""
    configs = [
        SimConfig("B1: Static-Human-Dataset-RLVR", "static_human", num_iters=num_iters, group_size=group_size, seed=seed),
        SimConfig("N1+N2: ZoneOpt + DualAudit (m=6)", "zoneopt_dualaudit", num_iters=num_iters, group_size=group_size, num_mutants=6, lambda_div=0.65, seed=seed),
        SimConfig("M1: ZoneOpt-WeakAudit (m=2, adv)", "zoneopt_weakaudit", num_iters=num_iters, group_size=group_size, num_mutants=2, lambda_div=0.65, persistent_hack_pressure=True, seed=seed),
        SimConfig("D1: Adversarial-Failure-Proposer", "adversarial_fail", num_iters=num_iters, group_size=group_size, seed=seed),
        SimConfig("D2: Cooperative-Success-Proposer", "cooperative_success", num_iters=num_iters, group_size=group_size, seed=seed),
        SimConfig("D3: No-Diversity-ZoneOpt (lam=0)", "no_diversity", num_iters=num_iters, group_size=group_size, lambda_div=0.0, num_mutants=6, seed=seed),
        SimConfig("D4: Unverified-Majority-Vote", "majority_vote", num_iters=num_iters, group_size=group_size, lambda_div=0.65, seed=seed),
    ]
    return {c.mode: run_coevolution_sim(c) for c in configs}


def run_mutant_sweep(
    mutants_list: Sequence[int] = (0, 1, 2, 4, 6),
    group_size: int = 8,
    num_iters: int = 300,
    seed: int = 20261218,
) -> List[Dict[str, float]]:
    """Sweep number of DualAudit mutant probes m under persistent adversarial hack pressure."""
    rows: List[Dict[str, float]] = []
    for m in mutants_list:
        mode = "zoneopt_noaudit" if m == 0 else "zoneopt_weakaudit" if m < 4 else "zoneopt_dualaudit"
        cfg = SimConfig(
            name=f"ZoneOpt+DualAudit(m={m})",
            mode=mode,
            num_iters=num_iters,
            group_size=group_size,
            num_mutants=m,
            lambda_div=0.65,
            persistent_hack_pressure=True,
            seed=seed,
        )
        res = run_coevolution_sim(cfg)
        rows.append(
            {
                "m": float(m),
                "final_ood_pass1": res.final_ood_pass1,
                "hard_ood_pass1": res.hard_ood_pass1,
                "final_hack_rate": res.final_reward_hack_rate,
                "audit_leakage": res.audit_hack_leakage_rate,
                "mean_snr": res.mean_effective_snr,
            }
        )
    return rows


if __name__ == "__main__":
    for g in (8, 16):
        print(f"\n=== Co-Evolution Suite (G={g}, T=300, K=16) ===")
        res = run_benchmark_suite(group_size=g, num_iters=300)
        hdr = f"{'Pathway':36s} | {'OOD@1':>6s} | {'Hard@1':>6s} | {'Gain':>7s} | {'Ent':>5s} | {'Act%':>5s} | {'SNR':>5s} | {'Hack%':>6s} | {'p_fin':>5s}"
        print(hdr)
        print("-" * len(hdr))
        for m in res.values():
            print(
                f"{m.name:36s} | {m.final_ood_pass1*100:5.1f}% | {m.hard_ood_pass1*100:5.1f}% | "
                f"{m.ood_gain*100:+6.1f}% | {m.final_diversity_entropy:5.3f} | "
                f"{m.final_active_group_frac*100:4.1f}% | {m.mean_effective_snr:5.2f} | "
                f"{m.final_reward_hack_rate*100:5.2f}% | {m.final_solve_rate:5.3f}"
            )

    print("\n=== DualAudit Mutant Probe Sweep Under Persistent Hack Pressure (G=8, T=300) ===")
    for row in run_mutant_sweep():
        print(
            f"m={int(row['m'])} | OOD@1={row['final_ood_pass1']*100:5.1f}% | "
            f"Hard@1={row['hard_ood_pass1']*100:5.1f}% | Hack={row['final_hack_rate']*100:5.2f}% | "
            f"Leak={row['audit_leakage']*100:5.2f}% | SNR={row['mean_snr']:5.2f}"
        )
