"""
autonomous-sci-discovery-selfplay/simulator.py

Novel Algorithm 1: `CoEvolve-FormalSim-SelfPlay`
Coupled multi-domain autonomous scientific discovery engine composing:
  - ZoneOpt-SelfPlay-RLVR (p* = 0.5 Bernoulli variance frontier + diversity entropy)
  - DualAudit-Verifier-Gate (witness + m-mutant anti-tautology & invariance filter)
  - VTrace-KLTrust-RLVR (clipped token-level IS in [0.45, 1.35], Kantorovich ESS >= 75%,
    KL-trust step gating at async staleness tau in {4, 6, 8})
  - MultiOracle-BudgetPareto-Router (exact discrete concave allocation across
    AsyncProof-PUCT-RAG, FlashTri-DP-Chunk, and HubSplit-BSR-GraphTC)

Evaluates all pathways under an apples-to-apples FIXED EXASCALE COMPUTE BUDGET
(4,000 GPU-hours on a 1,024x B200-SXM cluster) as well as GPU-hours-to-75% OOD.
Pure Python + NumPy, fully deterministic, zero wall-clock assertions.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from oracles import (
    BiomolecularOracleConfig,
    FormalOracleConfig,
    MaterialsOracleConfig,
    dual_audit_analytical_leakage,
    grpo_active_group_prob,
    kantorovich_ess,
)
from router import OracleYieldCurve, allocate_discrete_exact


DOMAIN_NAMES = ("Formal-Lean4", "Bio-FlashTri", "Mat-HubSplitBSR")


@dataclass(frozen=True)
class PathwaySpec:
    name: str
    use_pareto_router: bool = True
    use_accel_oracles: bool = True
    use_vtrace_kltrust: bool = True
    use_dual_audit: bool = True
    open_loop_ungrounded: bool = False
    sync_sequential: bool = False
    staleness_tau: int = 6
    m_mutant_probes: int = 6
    use_cross_oracle_transfer: bool = True


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def build_ood_frontier_suite(seed: int = 20261218) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic held-out OOD Frontier Discovery Suite:
    3 domains x 30 problems = 90 frontier scientific problems spanning
    difficulties d in [3.2, 9.6]. Hard Frontier subset: d >= 7.5.
    """
    rng = np.random.default_rng(seed)
    base = np.linspace(3.2, 9.6, 30)
    diffs = np.zeros((3, 30), dtype=np.float64)
    # Domain difficulty offsets: Bio-FlashTri (N=5120 complexes) & Formal-Lean4 are harder than Materials
    domain_offsets = np.array([0.35, 0.65, -0.35], dtype=np.float64)
    for k in range(3):
        jitter = rng.uniform(-0.18, 0.18, size=30)
        diffs[k] = np.clip(base + domain_offsets[k] + jitter, 2.8, 9.9)
    hard_mask = diffs >= 7.5
    return diffs, hard_mask


def evaluate_ood_discovery(
    theta: np.ndarray,
    diffs: np.ndarray,
    hard_mask: np.ndarray,
) -> Tuple[float, float, List[float]]:
    """Exact expected Pass@1 discovery rate on held-out OOD suite and Hard Frontier subset."""
    probs = _sigmoid(1.30 * (theta[:, None] - diffs))
    overall = float(np.mean(probs))
    hard = float(np.mean(probs[hard_mask]))
    per_domain = [float(np.mean(probs[k])) for k in range(3)]
    return overall, hard, per_domain


def simulate_pathway(
    spec: PathwaySpec,
    compute_budget_gpu_hours: float = 4000.0,
    group_size: int = 16,
    hypotheses_per_step: int = 24,
    seed: int = 20261218,
) -> Dict[str, object]:
    """
    Simulate autonomous scientific discovery co-evolution under an exact fixed
    exascale compute budget (`compute_budget_gpu_hours` on 1,024x B200-SXM GPUs).
    """
    name_offset = int.from_bytes(hashlib.sha256(spec.name.encode("utf-8")).digest()[:4], "little") % 100000
    rng = np.random.default_rng(seed + name_offset)
    diffs, hard_mask = build_ood_frontier_suite(seed=seed)

    formal_cfg = FormalOracleConfig()
    bio_cfg = BiomolecularOracleConfig()
    mat_cfg = MaterialsOracleConfig()

    # Accelerated vs unaccelerated oracle throughput multipliers
    if spec.use_accel_oracles:
        q_oracles = np.array([
            formal_cfg.throughput_multiplier(use_subgoal=True),  # ~11.90x
            bio_cfg.throughput_multiplier(),                     # ~17.49x
            mat_cfg.throughput_multiplier(),                     # ~14.32x
        ], dtype=np.float64)
        if spec.sync_sequential:
            cluster_util = 0.225  # Sync barrier + tail stragglers across 3 oracles
        else:
            cluster_util = 0.962  # Async VTrace-KLTrust-RLVR + AsyncProof-PUCT-RAG (W >= W*)
    else:
        q_oracles = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        cluster_util = formal_cfg.sync_1tactic_gpu_utilization()  # 13.33%

    # Heterogeneous initial Solver competence: Materials starts stronger, Bio & Formal lag
    theta = np.array([2.10, 1.55, 3.60], dtype=np.float64)
    # Heterogeneous domain learning difficulty (Bio N=5120 needs more samples per unit skill than Mat)
    domain_step_scale = np.array([0.92, 0.76, 1.28], dtype=np.float64)
    init_ood, init_hard, _ = evaluate_ood_discovery(theta, diffs, hard_mask)

    # RLVR & DualAudit physical parameters
    c_min, c_max = 0.45, 1.35
    d_kl_step = 0.16
    beta_kl = 0.35
    p_hack_pressure = 0.60
    p_catch = 0.70

    if spec.open_loop_ungrounded:
        leakage_prob = 1.0
    elif spec.use_dual_audit:
        leakage_prob = dual_audit_analytical_leakage(p_catch, spec.m_mutant_probes)
    else:
        leakage_prob = 1.0

    # Base step compute cost in GPU-hours on 1,024x B200-SXM:
    # At accelerated async (mean_q=14.57, util=0.962), 1 step = 15.36 GPU-hours -> 260 steps in 4,000 GPU-h.
    # Synchronous or unaccelerated pathways pay exact (14.57/mean_q) * (0.962/cluster_util) step cost.
    mean_q = float(np.mean(q_oracles))
    step_gpu_hours = 15.36 * (14.57 / mean_q) * (0.962 / cluster_util)
    n_steps = max(1, int(math.floor(compute_budget_gpu_hours / step_gpu_hours)))

    ess_history: List[float] = []
    active_group_history: List[float] = []
    solve_rate_history: List[float] = []
    hack_rate_history: List[float] = []
    snr_history: List[float] = []
    alloc_totals = np.zeros(3, dtype=np.int64)
    verified_discoveries = 0.0
    total_gpu_hours = 0.0
    gpu_hours_to_75_ood: float | None = None
    collapsed = False

    for step in range(n_steps):
        _, _, per_dom_ood = evaluate_ood_discovery(theta, diffs, hard_mask)

        # 1. Allocate hypotheses across the 3 scientific oracles
        if spec.use_pareto_router:
            # Concave frontier yield curves prioritizing domains with highest remaining OOD headroom
            curves = []
            for k in range(3):
                headroom = max(0.04, (1.0 - per_dom_ood[k]) ** 1.35)
                # Rate reflects diminishing returns within step for domain k
                mu_k = 0.095 * domain_step_scale[k]
                curves.append(OracleYieldCurve(DOMAIN_NAMES[k], headroom, mu_k, 1.0))
            alloc, _ = allocate_discrete_exact(curves, hypotheses_per_step)
        elif spec.sync_sequential:
            alloc = [0, 0, 0]
            alloc[step % 3] = hypotheses_per_step
        else:
            # Static uniform allocation [8, 8, 8]
            q_div = hypotheses_per_step // 3
            alloc = [q_div, q_div, hypotheses_per_step - 2 * q_div]

        alloc_totals += np.array(alloc, dtype=np.int64)

        # 2. Off-policy importance sampling ESS & KL-trust gating
        tau = spec.staleness_tau
        if tau == 0:
            step_ess = 1.0
            lr_scale = 1.0
            clip_bias_factor = 1.0
            is_var_shock = 0.0
        elif spec.use_vtrace_kltrust:
            sigma = math.sqrt(2.0 * tau * d_kl_step)
            log_r = rng.normal(-0.5 * sigma * sigma, sigma, size=256)
            raw_r = np.exp(np.clip(log_r, -20.0, 20.0))
            weights = np.clip(raw_r, c_min, c_max)
            step_ess = kantorovich_ess(weights)
            kl_drift = tau * d_kl_step
            lr_scale = 1.0 / (1.0 + beta_kl * kl_drift)
            if kl_drift <= 1.6:
                clip_bias_factor = 1.0 - 0.04 * kl_drift
            else:
                clip_bias_factor = max(0.08, 0.936 * math.exp(-0.95 * (kl_drift - 1.6)))
            is_var_shock = 0.0
        else:
            # Dead End D3: Raw unclipped sequence-level IS at tau >= 4
            sigma_seq = math.sqrt(4.0 * tau * d_kl_step)
            log_r = rng.normal(-0.5 * sigma_seq * sigma_seq, sigma_seq, size=256)
            weights = np.exp(np.clip(log_r, -30.0, 12.0))
            step_ess = kantorovich_ess(weights)
            lr_scale = 1.0
            clip_bias_factor = 1.0
            is_var_shock = 0.45 * (1.0 / max(0.01, step_ess) - 1.0)

        ess_history.append(step_ess)

        # 3. ZoneOpt-SelfPlay-RLVR solve rate, active GRPO groups, & DualAudit hack rate
        if spec.open_loop_ungrounded:
            p_true = float(np.clip(0.28 + 0.03 * (np.mean(theta) - 2.0), 0.05, 0.45))
            hack_frac = float(np.clip(0.88 + 0.10 * (1.0 - p_true), 0.0, 1.0))
            p_eff = p_true
            active_frac = float(grpo_active_group_prob(p_eff, group_size))
            clean_signal = -0.025
            step_snr = 0.02
        else:
            p_eff = float(np.clip(0.50 + rng.normal(0.0, 0.035), 0.15, 0.85))
            active_frac = float(grpo_active_group_prob(p_eff, group_size))
            acc_hack = p_hack_pressure * leakage_prob
            acc_clean = (1.0 - p_hack_pressure) * active_frac
            hack_frac = acc_hack / max(1e-12, acc_hack + acc_clean)
            bernoulli_var = p_eff * (1.0 - p_eff)
            purity = max(0.0, 1.0 - 1.45 * hack_frac)
            step_snr = 48.0 * bernoulli_var * step_ess * purity * clip_bias_factor
            clean_signal = 0.054 * (4.0 * bernoulli_var) * active_frac * step_ess * clip_bias_factor

        solve_rate_history.append(p_eff)
        active_group_history.append(active_frac)
        hack_rate_history.append(hack_frac)
        snr_history.append(max(0.0, step_snr))

        # 4. Update Solver competence per domain
        xfer_mult = 1.0
        if (
            spec.use_cross_oracle_transfer
            and not spec.open_loop_ungrounded
            and hack_frac < 0.05
            and not spec.sync_sequential
        ):
            min_gain = max(0.0, float(np.min(theta)) - 1.6)
            xfer_mult = 1.0 + 0.24 * min(1.0, min_gain / 4.0)

        for k in range(3):
            share_k = alloc[k] / float(hypotheses_per_step)
            if spec.open_loop_ungrounded:
                theta[k] = max(0.2, theta[k] + clean_signal * (0.5 + share_k))
            elif not spec.use_vtrace_kltrust and tau >= 4:
                theta[k] = max(0.3, theta[k] + 0.02 * share_k - 0.032 * min(2.0, is_var_shock))
                if theta[k] < 1.0:
                    collapsed = True
            else:
                # Concave within-step return on allocated hypotheses for domain k
                domain_gain = (
                    clean_signal
                    * lr_scale
                    * xfer_mult
                    * domain_step_scale[k]
                    * ((share_k * 3.0) ** 0.78)
                    * (1.0 - 1.35 * hack_frac)
                )
                ceiling_damp = max(0.08, 1.0 - max(0.0, theta[k] - 5.5) / 6.2)
                hack_decay = 0.045 * hack_frac
                theta[k] = float(np.clip(theta[k] + domain_gain * ceiling_damp - hack_decay, 0.2, 10.8))

        # 5. Verified novel discovery yield & GPU-hour accounting
        total_gpu_hours += step_gpu_hours
        if not spec.open_loop_ungrounded and not collapsed:
            step_yield = (
                sum(
                    alloc[k] * max(0.0, 1.0 - hack_frac) * _sigmoid(0.9 * (theta[k] - 5.5))
                    for k in range(3)
                )
                * (1.0 if spec.use_accel_oracles else 0.25)
                * xfer_mult
            )
            verified_discoveries += float(step_yield)

        ood_after, _, _ = evaluate_ood_discovery(theta, diffs, hard_mask)
        if gpu_hours_to_75_ood is None and ood_after >= 0.75:
            gpu_hours_to_75_ood = total_gpu_hours

    final_ood, final_hard, final_per_domain = evaluate_ood_discovery(theta, diffs, hard_mask)
    min_ess = float(np.min(ess_history))
    mean_ess = float(np.mean(ess_history))
    mean_active = float(np.mean(active_group_history))
    mean_hack = float(np.mean(hack_rate_history))
    mean_snr = float(np.mean(snr_history))
    discoveries_per_1k_gpu_h = 1000.0 * verified_discoveries / max(1e-9, total_gpu_hours)

    return {
        "pathway": spec.name,
        "steps_completed": n_steps,
        "step_gpu_hours": step_gpu_hours,
        "init_ood_pass1": init_ood,
        "final_ood_pass1": final_ood,
        "final_hard_ood_pass1": final_hard,
        "final_per_domain_ood": {
            DOMAIN_NAMES[k]: final_per_domain[k] for k in range(3)
        },
        "final_theta": theta.tolist(),
        "min_ess": min_ess,
        "mean_ess": mean_ess,
        "mean_active_group_frac": mean_active,
        "mean_hack_rate": mean_hack,
        "dual_audit_leakage": leakage_prob,
        "mean_effective_snr": mean_snr,
        "cluster_utilization": cluster_util,
        "total_gpu_hours": total_gpu_hours,
        "gpu_hours_to_75_ood": gpu_hours_to_75_ood if gpu_hours_to_75_ood is not None else float("inf"),
        "verified_discoveries": verified_discoveries,
        "discoveries_per_1k_gpu_h": discoveries_per_1k_gpu_h,
        "alloc_totals": alloc_totals.tolist(),
        "collapsed": collapsed,
    }


def run_all_pathways(
    compute_budget_gpu_hours: float = 4000.0,
    seed: int = 20261218,
) -> Dict[str, Dict[str, object]]:
    """Run the full 9-pathway head-to-head exascale discovery benchmark suite."""
    specs = [
        PathwaySpec(
            name="CoEvolve-FormalSim-SelfPlay + MultiOracle-BudgetPareto-Router (tau=6, m=6)",
            use_pareto_router=True,
            use_accel_oracles=True,
            use_vtrace_kltrust=True,
            use_dual_audit=True,
            staleness_tau=6,
            m_mutant_probes=6,
        ),
        PathwaySpec(
            name="CoEvolve-FormalSim-SelfPlay (tau=6, m=6, Uniform Budget)",
            use_pareto_router=False,
            use_accel_oracles=True,
            use_vtrace_kltrust=True,
            use_dual_audit=True,
            staleness_tau=6,
            m_mutant_probes=6,
        ),
        PathwaySpec(
            name="Strong-Baseline-Sync-Accelerated (tau=0, Accel Oracles + DualAudit)",
            use_pareto_router=False,
            use_accel_oracles=True,
            use_vtrace_kltrust=True,
            use_dual_audit=True,
            sync_sequential=True,
            staleness_tau=0,
            m_mutant_probes=6,
            use_cross_oracle_transfer=False,
        ),
        PathwaySpec(
            name="DeadEnd-D1-OpenLoop-Ungrounded-LLM",
            use_pareto_router=False,
            use_accel_oracles=True,
            use_vtrace_kltrust=True,
            use_dual_audit=False,
            open_loop_ungrounded=True,
            staleness_tau=0,
            m_mutant_probes=0,
            use_cross_oracle_transfer=False,
        ),
        PathwaySpec(
            name="DeadEnd-D2-Sync-SingleOracle-Sequential-Unaccel",
            use_pareto_router=False,
            use_accel_oracles=False,
            use_vtrace_kltrust=True,
            use_dual_audit=True,
            sync_sequential=True,
            staleness_tau=0,
            m_mutant_probes=6,
            use_cross_oracle_transfer=False,
        ),
        PathwaySpec(
            name="DeadEnd-D3-Async-RawIS-StalenessCollapse (tau=6)",
            use_pareto_router=True,
            use_accel_oracles=True,
            use_vtrace_kltrust=False,
            use_dual_audit=True,
            staleness_tau=6,
            m_mutant_probes=6,
        ),
        PathwaySpec(
            name="DeadEnd-D4-NoDualAudit-RewardHack (m=0)",
            use_pareto_router=True,
            use_accel_oracles=True,
            use_vtrace_kltrust=True,
            use_dual_audit=False,
            staleness_tau=6,
            m_mutant_probes=0,
        ),
        PathwaySpec(
            name="Boundary-ExtremeStaleness (tau=16, VTrace-KLTrust)",
            use_pareto_router=True,
            use_accel_oracles=True,
            use_vtrace_kltrust=True,
            use_dual_audit=True,
            staleness_tau=16,
            m_mutant_probes=6,
        ),
        PathwaySpec(
            name="Boundary-LowMutantProbes (m=2, DualAudit)",
            use_pareto_router=True,
            use_accel_oracles=True,
            use_vtrace_kltrust=True,
            use_dual_audit=True,
            staleness_tau=6,
            m_mutant_probes=2,
        ),
    ]
    return {
        s.name: simulate_pathway(s, compute_budget_gpu_hours=compute_budget_gpu_hours, seed=seed)
        for s in specs
    }
