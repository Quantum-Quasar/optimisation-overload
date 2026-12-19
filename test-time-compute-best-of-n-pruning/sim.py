"""
Deterministic NumPy Test-Time Compute Scaling Simulator for `CalibPrune-TTC`:
Calibrated Early-Stopping Best-of-N & Beam Pruning across Easy/Medium/Hard prompts.

Compares 4 primary methods across compute budgets N in {4, 8, 16, 32, 64, 128}:
  1. uniform_bon          — Uniform Best-of-N (full rollouts on all prompts)
  2. majority_voting      — Uncalibrated Majority Voting / Self-Consistency
  3. naive_greedy_pruning — Aggressive uncalibrated prefix pruning (no difficulty routing)
  4. calib_prune_ttc      — Novel CalibPrune-TTC (calibrated early-stop + difficulty-adaptive
                            budget reallocation + calibrated PRM beam pruning + weighted vote)

Plus graveyard ablation:
  5. noisy_verifier_bon   — High-noise uncalibrated verifier (Goodharting collapse at high N)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class DifficultySpec:
    name: str
    p_correct: float      # Per-sample base accuracy
    p_trap: float         # Probability of hitting a systematic wrong-answer trap mode
    prm_sep: float        # Early-prefix PRM separation (mean_corr - mean_wrong)
    prm_std: float        # Early-prefix PRM noise std
    orm_sep: float        # Final ORM separation (mean_corr - mean_wrong)
    orm_std: float        # Final ORM noise std


DIFFICULTIES = (
    DifficultySpec("easy",   p_correct=0.78, p_trap=0.05, prm_sep=2.2, prm_std=0.8, orm_sep=2.8, orm_std=0.85),
    DifficultySpec("medium", p_correct=0.30, p_trap=0.18, prm_sep=1.7, prm_std=0.9, orm_sep=2.4, orm_std=0.95),
    DifficultySpec("hard",   p_correct=0.05, p_trap=0.28, prm_sep=1.4, prm_std=1.0, orm_sep=2.2, orm_std=1.00),
)

FULL_LEN = 512
PREFIX_LEN = 160  # 31.25% prefix checkpoint for PRM beam pruning


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _sample_chains(
    rng: np.random.Generator,
    spec: DifficultySpec,
    num_prompts: int,
    max_samples: int,
    orm_std_override: float | None = None,
) -> Dict[str, np.ndarray]:
    """Sample deterministic reasoning chains for `num_prompts` prompts x `max_samples`.

    Answer IDs:
      0       -> correct answer
      1       -> systematic wrong trap mode (prob = p_trap)
      2..99   -> distinct non-systematic wrong answers
    """
    u = rng.random((num_prompts, max_samples))
    answers = np.empty((num_prompts, max_samples), dtype=np.int32)
    is_correct = u < spec.p_correct
    is_trap = (~is_correct) & (u < spec.p_correct + spec.p_trap)
    other_wrong = rng.integers(2, 100, size=(num_prompts, max_samples), dtype=np.int32)

    answers[:] = other_wrong
    answers[is_trap] = 1
    answers[is_correct] = 0

    # Early-prefix PRM score (at PREFIX_LEN = 160 tokens)
    prm_mean = np.where(is_correct, 0.5 * spec.prm_sep, -0.5 * spec.prm_sep)
    # Trap answers look slightly plausible at prefix (+0.25 bias)
    prm_mean = np.where(is_trap, prm_mean + 0.25, prm_mean)
    prm_scores = prm_mean + spec.prm_std * rng.standard_normal((num_prompts, max_samples))

    # Final ORM score (at FULL_LEN = 512 tokens)
    o_std = spec.orm_std if orm_std_override is None else orm_std_override
    orm_mean = np.where(is_correct, 0.5 * spec.orm_sep, -0.5 * spec.orm_sep)
    # Trap answers carry mild residual verifier bias (+0.20)
    orm_mean = np.where(is_trap, orm_mean + 0.20, orm_mean)
    orm_scores = orm_mean + o_std * rng.standard_normal((num_prompts, max_samples))

    # Calibrated probability estimate from ORM score (Platt-scaled)
    calib_prob = _sigmoid(orm_scores * (spec.orm_sep / max(o_std ** 2, 0.25)))

    return {
        "answers": answers,
        "is_correct": is_correct,
        "prm_scores": prm_scores,
        "orm_scores": orm_scores,
        "calib_prob": calib_prob,
    }


def _weighted_vote_select(answers: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Select answer ID with highest total weight for each prompt (row)."""
    P = answers.shape[0]
    chosen = np.zeros(P, dtype=np.int32)
    for i in range(P):
        ans_row = answers[i]
        w_row = weights[i]
        best_a = -1
        best_w = -1.0
        # Fast dict accumulation per prompt
        totals: Dict[int, float] = {}
        for a, w in zip(ans_row, w_row):
            ai = int(a)
            totals[ai] = totals.get(ai, 0.0) + float(w)
        for a, w in totals.items():
            if w > best_w:
                best_w = w
                best_a = a
        chosen[i] = best_a
    return chosen


def evaluate_budget(
    N: int,
    num_prompts_per_tier: int = 200,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Evaluate all methods at nominal compute budget N (tokens/prompt = N * FULL_LEN)."""
    rng = np.random.default_rng(seed + N * 17)
    # Max candidate prefixes needed for hard tier reallocation in CalibPrune-TTC
    max_hard_prefixes = max(int(math.ceil(3.0 * N)), 12)

    tier_data = {
        spec.name: _sample_chains(rng, spec, num_prompts_per_tier, max_hard_prefixes)
        for spec in DIFFICULTIES
    }
    # Separate high-noise verifier dataset for Goodhart graveyard ablation
    rng_noisy = np.random.default_rng(seed + N * 17 + 999)
    noisy_data = {
        spec.name: _sample_chains(rng_noisy, spec, num_prompts_per_tier, N, orm_std_override=3.5)
        for spec in DIFFICULTIES
    }

    results: Dict[str, Dict[str, float]] = {}

    # 1. Uniform Best-of-N
    acc_tiers = {}
    for name, dat in tier_data.items():
        idx = np.argmax(dat["orm_scores"][:, :N], axis=1)
        chosen = dat["answers"][np.arange(num_prompts_per_tier), idx]
        acc_tiers[name] = float(np.mean(chosen == 0))
    results["uniform_bon"] = {
        "N": float(N),
        "avg_tokens": float(N * FULL_LEN),
        "rel_compute": 1.0,
        "overall_acc": round(float(np.mean(list(acc_tiers.values()))), 4),
        "easy_acc": round(acc_tiers["easy"], 4),
        "medium_acc": round(acc_tiers["medium"], 4),
        "hard_acc": round(acc_tiers["hard"], 4),
    }

    # 2. Uncalibrated Majority Voting
    acc_tiers = {}
    for name, dat in tier_data.items():
        ones = np.ones((num_prompts_per_tier, N), dtype=np.float64)
        chosen = _weighted_vote_select(dat["answers"][:, :N], ones)
        acc_tiers[name] = float(np.mean(chosen == 0))
    results["majority_voting"] = {
        "N": float(N),
        "avg_tokens": float(N * FULL_LEN),
        "rel_compute": 1.0,
        "overall_acc": round(float(np.mean(list(acc_tiers.values()))), 4),
        "easy_acc": round(acc_tiers["easy"], 4),
        "medium_acc": round(acc_tiers["medium"], 4),
        "hard_acc": round(acc_tiers["hard"], 4),
    }

    # 3. Naive Greedy Pruning (drops 75% of chains at PREFIX_LEN without difficulty routing)
    keep_naive = max(1, N // 8)
    acc_tiers = {}
    for name, dat in tier_data.items():
        prm = dat["prm_scores"][:, :N]
        top_idx = np.argpartition(prm, -keep_naive, axis=1)[:, -keep_naive:]
        rows = np.arange(num_prompts_per_tier)[:, None]
        sub_orm = dat["orm_scores"][rows, top_idx]
        sub_ans = dat["answers"][rows, top_idx]
        best_local = np.argmax(sub_orm, axis=1)
        chosen = sub_ans[np.arange(num_prompts_per_tier), best_local]
        acc_tiers[name] = float(np.mean(chosen == 0))
    naive_tokens = float((N - keep_naive) * PREFIX_LEN + keep_naive * FULL_LEN)
    results["naive_greedy_pruning"] = {
        "N": float(N),
        "avg_tokens": round(naive_tokens, 1),
        "rel_compute": round(naive_tokens / (N * FULL_LEN), 4),
        "overall_acc": round(float(np.mean(list(acc_tiers.values()))), 4),
        "easy_acc": round(acc_tiers["easy"], 4),
        "medium_acc": round(acc_tiers["medium"], 4),
        "hard_acc": round(acc_tiers["hard"], 4),
    }

    # 4. CalibPrune-TTC (Novel: Calibrated Early-Stop + Difficulty-Adaptive Allocation +
    #    Calibrated PRM Beam Pruning + Calibrated Verifier-Weighted Voting)
    # Probe 2 chains first; route remaining compute from confident early-stopped prompts
    # into deeper prefix beams on hard prompts while keeping total avg tokens < N * FULL_LEN.
    acc_tiers = {}
    tier_tokens = {}
    probe_k = min(2, N)

    for name, dat in tier_data.items():
        P = num_prompts_per_tier
        chosen = np.zeros(P, dtype=np.int32)
        toks = np.zeros(P, dtype=np.float64)

        for i in range(P):
            # Step 1: Calibrated 2-chain probe
            p_ans = dat["answers"][i, :probe_k]
            p_prob = dat["calib_prob"][i, :probe_k]
            # Early stop if probe chains agree AND calibrated confidence >= 0.85
            if probe_k >= 2 and p_ans[0] == p_ans[1] and float(np.mean(p_prob)) >= 0.85:
                chosen[i] = p_ans[0]
                toks[i] = float(probe_k * FULL_LEN)
                continue

            # Step 2: Estimate difficulty from probe confidence
            max_p = float(np.max(p_prob))
            if max_p >= 0.72:
                # Medium regime: N prefixes, keep top 35% past PREFIX_LEN
                n_pref = N
                n_keep = max(2, int(math.ceil(0.35 * n_pref)))
            else:
                # Hard regime: reallocate saved easy-prompt budget -> 2.2x N prefixes,
                # keep top 25% past PREFIX_LEN (overall avg compute ~ 0.65x-0.88x N*L!)
                n_pref = min(max_hard_prefixes, max(N, int(round(2.2 * N))))
                n_keep = max(2, int(math.ceil(0.25 * n_pref)))

            # Prefix PRM beam pruning on additional chains (probe_k..n_pref)
            add_pref = n_pref - probe_k
            if add_pref > 0:
                add_keep = max(1, n_keep - probe_k)
                add_keep = min(add_keep, add_pref)
                prm_slice = dat["prm_scores"][i, probe_k:n_pref]
                top_local = np.argpartition(prm_slice, -add_keep)[-add_keep:] + probe_k
                surv_idx = np.concatenate([np.arange(probe_k), top_local])
                pruned_cnt = add_pref - add_keep
            else:
                surv_idx = np.arange(probe_k)
                pruned_cnt = 0

            # Thresholded calibrated verifier-weighted voting over surviving full chains
            # (prevents many low-confidence trap chains from outvoting a certified solution)
            s_ans = dat["answers"][i, surv_idx]
            s_p = dat["calib_prob"][i, surv_idx]
            s_w = np.where(s_p >= 0.60, s_p ** 3, 0.0)
            if float(np.sum(s_w)) <= 0.0:
                best_pos = int(np.argmax(dat["orm_scores"][i, surv_idx]))
                chosen[i] = int(s_ans[best_pos])
            else:
                totals: Dict[int, float] = {}
                for a, w in zip(s_ans, s_w):
                    if w > 0.0:
                        ai = int(a)
                        totals[ai] = totals.get(ai, 0.0) + float(w)
                chosen[i] = max(totals.items(), key=lambda kv: kv[1])[0]
            toks[i] = float(len(surv_idx) * FULL_LEN + pruned_cnt * PREFIX_LEN)

        acc_tiers[name] = float(np.mean(chosen == 0))
        tier_tokens[name] = float(np.mean(toks))

    avg_tok_calib = float(np.mean(list(tier_tokens.values())))
    results["calib_prune_ttc"] = {
        "N": float(N),
        "avg_tokens": round(avg_tok_calib, 1),
        "rel_compute": round(avg_tok_calib / (N * FULL_LEN), 4),
        "overall_acc": round(float(np.mean(list(acc_tiers.values()))), 4),
        "easy_acc": round(acc_tiers["easy"], 4),
        "medium_acc": round(acc_tiers["medium"], 4),
        "hard_acc": round(acc_tiers["hard"], 4),
    }

    # 5. Graveyard Ablation: Noisy Uncalibrated Verifier BoN (Goodharting)
    acc_tiers = {}
    for name, dat in noisy_data.items():
        idx = np.argmax(dat["orm_scores"][:, :N], axis=1)
        chosen = dat["answers"][np.arange(num_prompts_per_tier), idx]
        acc_tiers[name] = float(np.mean(chosen == 0))
    results["noisy_verifier_bon"] = {
        "N": float(N),
        "avg_tokens": float(N * FULL_LEN),
        "rel_compute": 1.0,
        "overall_acc": round(float(np.mean(list(acc_tiers.values()))), 4),
        "easy_acc": round(acc_tiers["easy"], 4),
        "medium_acc": round(acc_tiers["medium"], 4),
        "hard_acc": round(acc_tiers["hard"], 4),
    }

    return results


def run_scaling_sweep(
    budgets: Tuple[int, ...] = (4, 8, 16, 32, 64, 128),
    num_prompts_per_tier: int = 200,
    seed: int = 2026,
) -> Dict[int, Dict[str, Dict[str, float]]]:
    return {N: evaluate_budget(N, num_prompts_per_tier=num_prompts_per_tier, seed=seed) for N in budgets}


if __name__ == "__main__":
    sweep = run_scaling_sweep()
    print(f"{'N':>4} | {'Method':<22} | {'AvgTok':>8} | {'RelC':>6} | {'Overall':>7} | {'Easy':>6} | {'Med':>6} | {'Hard':>6}")
    print("-" * 86)
    for N, res in sweep.items():
        for m in ("uniform_bon", "majority_voting", "naive_greedy_pruning", "calib_prune_ttc", "noisy_verifier_bon"):
            r = res[m]
            print(
                f"{N:>4d} | {m:<22} | {r['avg_tokens']:>8.0f} | {r['rel_compute']:>5.2f}x | "
                f"{r['overall_acc']*100:>6.2f}% | {r['easy_acc']*100:>5.1f}% | "
                f"{r['medium_acc']*100:>5.1f}% | {r['hard_acc']*100:>5.1f}%"
            )
        print("-" * 86)
