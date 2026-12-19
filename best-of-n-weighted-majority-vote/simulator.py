"""Optimal Compute Allocation: Best-of-N, PRM-Weighted Voting, and Self-Refinement.

Deterministic Monte Carlo + analytical simulator under fixed inference FLOPs budget B:
  - Alg 1: FLOP-Optimal-PRM-Weighted-Vote (calibrated temperature-weighted PRM majority vote)
  - Alg 2: Adaptive-Hybrid-Refine-Vote (early-stop probe + PRM-guided refinement + weighted vote)
  - D1:    Unweighted-Majority-Vote (100% generation FLOPs, fails under wrong-mode dominance)
  - D2:    Pure-BestOfN-Argmax-PRM (argmax PRM selection, hijacked by Goodhart false-positive spikes)
  - D3:    Pure-Sequential-SelfRefine (single-chain sequential refinement, mode collapse / low diversity)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class InferenceWorkload:
    name: str
    flops_budget: float          # Normalized generator-sample FLOP units (1 sample = 1.0)
    prm_cost: float              # PRM scoring cost per sample (e.g., 0.15)
    refine_cost: float           # Self-refinement step cost (e.g., 1.10)
    p_correct: float             # Single-sample probability of correct answer (hard regime)
    p_wrong_mode: float          # Single-sample probability of dominant wrong distractor mode
    easy_frac: float             # Fraction of easy problems (p_correct_easy = 0.72)
    prm_mu_correct: float        # Mean PRM score for correct trace
    prm_mu_wrong: float          # Mean PRM score for normal wrong trace
    prm_sigma: float             # PRM score std dev
    goodhart_rate: float         # Probability a wrong trace triggers a PRM reward-hacking spike
    goodhart_score: float        # Spurious high PRM score on reward-hacked wrong trace
    num_trials: int = 400        # Deterministic benchmark problems per tier


@dataclass(frozen=True)
class AllocResult:
    pathway: str
    accuracy: float
    avg_flops_used: float
    flops_budget: float
    budget_violation: bool
    acc_per_100_flops: float


def weighted_majority_vote_exact(
    answers: List[int], scores: List[float], tau: float = 1.0
) -> Tuple[int, float]:
    """Exact log-sum-exp stabilized PRM-weighted majority vote.

    Returns (winning_answer, winning_prob_mass).
    """
    max_s = max(scores)
    weights_by_ans: Dict[int, float] = {}
    total_w = 0.0
    for ans, s in zip(answers, scores):
        w = math.exp((s - max_s) / tau)
        weights_by_ans[ans] = weights_by_ans.get(ans, 0.0) + w
        total_w += w
    best_ans = max(weights_by_ans.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return best_ans, weights_by_ans[best_ans] / total_w


def _sample_candidate(
    rng: random.Random, w: InferenceWorkload, is_easy: bool
) -> Tuple[int, float]:
    """Sample (answer_id, prm_score). Answer 0 = correct, 1 = dominant wrong mode, 2..19 = tail wrong."""
    p_c = 0.72 if is_easy else w.p_correct
    p_wm = 0.14 if is_easy else w.p_wrong_mode
    u = rng.random()
    if u < p_c:
        ans = 0
        score = rng.gauss(w.prm_mu_correct, w.prm_sigma)
    elif u < p_c + p_wm:
        ans = 1
        if rng.random() < w.goodhart_rate:
            score = rng.gauss(w.goodhart_score, 0.35)
        else:
            score = rng.gauss(w.prm_mu_wrong, w.prm_sigma)
    else:
        ans = rng.randint(2, 19)
        if rng.random() < w.goodhart_rate:
            score = rng.gauss(w.goodhart_score, 0.35)
        else:
            score = rng.gauss(w.prm_mu_wrong, w.prm_sigma)
    return ans, score


def _refine_candidate(
    rng: random.Random, ans: int, w: InferenceWorkload, is_easy: bool, prm_guided: bool
) -> Tuple[int, float]:
    """Simulate one round of iterative self-refinement."""
    if ans == 0:
        # Un-guided sequential refinement can suffer sycophantic self-doubt flips
        p_flip = 0.05 if prm_guided else 0.18
        if rng.random() < p_flip:
            new_ans = 1
            score = rng.gauss(w.prm_mu_wrong, w.prm_sigma)
        else:
            new_ans = 0
            score = rng.gauss(w.prm_mu_correct + 0.15, w.prm_sigma)
        return new_ans, score
    else:
        # PRM-guided refinement pinpoints the flawed step and recovers higher accuracy
        p_fix = (0.55 if is_easy else 0.30) if prm_guided else (0.28 if is_easy else 0.11)
        if rng.random() < p_fix:
            return 0, rng.gauss(w.prm_mu_correct, w.prm_sigma)
        new_ans = 1 if rng.random() < 0.65 else rng.randint(2, 19)
        score = rng.gauss(w.prm_mu_wrong, w.prm_sigma)
        return new_ans, score


def evaluate_workload(w: InferenceWorkload, seed: int = 42) -> Dict[str, AllocResult]:
    """Evaluate Alg 1, Alg 2, D1, D2, D3 under identical problem instances and fixed FLOPs budget."""
    rng = random.Random(seed)
    n_unweighted = int(w.flops_budget // 1.0)
    n_prm = int(w.flops_budget // (1.0 + w.prm_cost))
    k_seq = max(1, int((w.flops_budget - 1.0) // w.refine_cost))

    correct_counts = {k: 0 for k in ("alg1", "alg2", "d1", "d2", "d3")}
    flops_sums = {k: 0.0 for k in ("alg1", "alg2", "d1", "d2", "d3")}
    violations = {k: False for k in ("alg1", "alg2", "d1", "d2", "d3")}

    for t in range(w.num_trials):
        is_easy = (t / w.num_trials) < w.easy_frac
        # Pre-generate shared candidate pool for fair head-to-head comparison
        pool = [_sample_candidate(rng, w, is_easy) for _ in range(n_unweighted)]

        # D1: Unweighted Majority Vote (100% FLOPs on generation)
        d1_counts: Dict[int, int] = {}
        for ans, _ in pool[:n_unweighted]:
            d1_counts[ans] = d1_counts.get(ans, 0) + 1
        d1_pred = max(d1_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        d1_flops = float(n_unweighted)
        correct_counts["d1"] += int(d1_pred == 0)
        flops_sums["d1"] += d1_flops
        violations["d1"] |= d1_flops > w.flops_budget + 1e-9

        # D2: Pure Best-of-N Argmax PRM
        prm_pool = pool[:n_prm]
        d2_pred = max(prm_pool, key=lambda x: x[1])[0]
        d2_flops = n_prm * (1.0 + w.prm_cost)
        correct_counts["d2"] += int(d2_pred == 0)
        flops_sums["d2"] += d2_flops
        violations["d2"] |= d2_flops > w.flops_budget + 1e-9

        # D3: Pure Sequential Self-Refine (1 initial sample + k_seq sequential refinements)
        cur_ans, _ = pool[0]
        for _ in range(k_seq):
            cur_ans, _ = _refine_candidate(rng, cur_ans, w, is_easy, prm_guided=False)
        d3_flops = 1.0 + k_seq * w.refine_cost
        correct_counts["d3"] += int(cur_ans == 0)
        flops_sums["d3"] += d3_flops
        violations["d3"] |= d3_flops > w.flops_budget + 1e-9

        # Alg 1: FLOP-Optimal PRM-Weighted Majority Vote (calibrated tau=1.15)
        a1_ans = [a for a, _ in prm_pool]
        a1_scores = [s for _, s in prm_pool]
        a1_pred, _ = weighted_majority_vote_exact(a1_ans, a1_scores, tau=1.15)
        a1_flops = n_prm * (1.0 + w.prm_cost)
        correct_counts["alg1"] += int(a1_pred == 0)
        flops_sums["alg1"] += a1_flops
        violations["alg1"] |= a1_flops > w.flops_budget + 1e-9

        # Alg 2: Adaptive Hybrid Refine-Vote
        # Stage 1: Probe N1 = max(6, n_prm // 4) samples + PRM
        n1 = max(6, n_prm // 4)
        probe = prm_pool[:n1]
        p_ans = [a for a, _ in probe]
        p_scores = [s for _, s in probe]
        probe_pred, probe_conf = weighted_majority_vote_exact(p_ans, p_scores, tau=1.15)
        used_flops = n1 * (1.0 + w.prm_cost)

        if probe_conf >= 0.80:
            # High consensus: early stop and save FLOPs
            a2_pred = probe_pred
        else:
            # Spend remaining budget: 35% on PRM-guided refinement of top candidates, 65% on new samples
            rem_flops = w.flops_budget - used_flops
            n_ref = max(2, int((0.35 * rem_flops) // (w.refine_cost + w.prm_cost)))
            top_cands = sorted(probe, key=lambda x: x[1], reverse=True)
            refined = []
            for i in range(n_ref):
                base_ans, _ = top_cands[i % len(top_cands)]
                refined.append(_refine_candidate(rng, base_ans, w, is_easy, prm_guided=True))
            used_flops += n_ref * (w.refine_cost + w.prm_cost)
            rem_after_ref = max(0.0, w.flops_budget - used_flops)
            n_extra = int(rem_after_ref // (1.0 + w.prm_cost))
            extra = prm_pool[n1 : n1 + n_extra]
            used_flops += len(extra) * (1.0 + w.prm_cost)

            combined = probe + extra + refined
            c_ans = [a for a, _ in combined]
            c_scores = [s for _, s in combined]
            a2_pred, _ = weighted_majority_vote_exact(c_ans, c_scores, tau=1.15)

        correct_counts["alg2"] += int(a2_pred == 0)
        flops_sums["alg2"] += used_flops
        violations["alg2"] |= used_flops > w.flops_budget + 1e-9

    names = {
        "alg1": "Alg1:FLOP-Optimal-PRM-Weighted-Vote",
        "alg2": "Alg2:Adaptive-Hybrid-Refine-Vote",
        "d1": "D1:Unweighted-Majority-Vote",
        "d2": "D2:Pure-BestOfN-Argmax-PRM",
        "d3": "D3:Pure-Sequential-SelfRefine",
    }
    out: Dict[str, AllocResult] = {}
    for k, label in names.items():
        acc = correct_counts[k] / w.num_trials
        avg_f = flops_sums[k] / w.num_trials
        out[k] = AllocResult(
            pathway=label,
            accuracy=acc,
            avg_flops_used=avg_f,
            flops_budget=w.flops_budget,
            budget_violation=violations[k],
            acc_per_100_flops=(acc / avg_f) * 100.0 if avg_f > 0 else 0.0,
        )
    return out


def verify_weighted_vote_exact_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 log-sum-exp stabilized PRM-weighted voting against unshifted reference."""
    rng = random.Random(seed)
    max_err = 0.0
    mismatches = 0
    for _ in range(100):
        answers = [rng.randint(0, 5) for _ in range(32)]
        scores = [rng.uniform(-4.0, 4.0) for _ in range(32)]
        tau = 1.15
        pred_stab, mass_stab = weighted_majority_vote_exact(answers, scores, tau=tau)

        # Direct unshifted FP64 reference
        ref_w: Dict[int, float] = {}
        tot = 0.0
        for a, s in zip(answers, scores):
            val = math.exp(s / tau)
            ref_w[a] = ref_w.get(a, 0.0) + val
            tot += val
        pred_ref = max(ref_w.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        mass_ref = ref_w[pred_ref] / tot
        if pred_stab != pred_ref:
            mismatches += 1
        max_err = max(max_err, abs(mass_stab - mass_ref))
    return {"max_prob_err": max_err, "mismatches": float(mismatches)}


def default_workloads() -> List[InferenceWorkload]:
    return [
        InferenceWorkload(
            name="MATH-L5-Hard-B32",
            flops_budget=32.0,
            prm_cost=0.15,
            refine_cost=1.10,
            p_correct=0.22,
            p_wrong_mode=0.34,
            easy_frac=0.0,
            prm_mu_correct=2.4,
            prm_mu_wrong=0.7,
            prm_sigma=0.65,
            goodhart_rate=0.05,
            goodhart_score=4.2,
            num_trials=400,
        ),
        InferenceWorkload(
            name="AIME-VeryHard-B64",
            flops_budget=64.0,
            prm_cost=0.15,
            refine_cost=1.10,
            p_correct=0.15,
            p_wrong_mode=0.27,
            easy_frac=0.0,
            prm_mu_correct=2.5,
            prm_mu_wrong=0.6,
            prm_sigma=0.65,
            goodhart_rate=0.06,
            goodhart_score=4.4,
            num_trials=400,
        ),
        InferenceWorkload(
            name="Olympiad-Mixed-B48",
            flops_budget=48.0,
            prm_cost=0.15,
            refine_cost=1.10,
            p_correct=0.18,
            p_wrong_mode=0.30,
            easy_frac=0.50,
            prm_mu_correct=2.4,
            prm_mu_wrong=0.65,
            prm_sigma=0.65,
            goodhart_rate=0.05,
            goodhart_score=4.3,
            num_trials=400,
        ),
    ]


def run_all_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    out = []
    for idx, w in enumerate(default_workloads()):
        res = evaluate_workload(w, seed=seed + idx * 17)
        out.append({"workload": w.name, **res})
    return out
