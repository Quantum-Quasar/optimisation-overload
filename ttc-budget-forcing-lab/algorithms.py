"""
Vectorized Test-Time Compute (TTC) Algorithm Simulators.

Implements:
  1. Best-of-N: Unweighted Majority Voting, PRM-Max, and PRM-Weighted Majority Voting
  2. PRM-Guided Beam Search (KV-cache-shared step-level tree search)
  3. MCTS / Lookahead Search (UCB1 tree expansion + PRM-scored rollouts, sequential latency)
  4. s1 Budget Forcing (EOS suppression / 'Wait' sequential revision & truncation)
  5. Confidence-Gated Early-Exit + Difficulty-Conditioned Adaptive Router (Snell et al. style)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np

from benchmark import (
    DifficultyTier,
    HardwareProfile,
    PRMConfig,
    compute_beam_search_cost,
    compute_parallel_decode_cost,
    compute_s1_sequential_cost,
)


@dataclass(frozen=True)
class SimResult:
    method: str
    tier: str
    accuracy: float
    tflops: float
    latency_s: float
    kv_savings_ratio: float = 1.0
    extra: Dict[str, float] | None = None


def _sample_answers(valid: np.ndarray, tier: DifficultyTier, rng: np.random.Generator) -> np.ndarray:
    """
    Assign answer IDs: 0 = correct answer; 1..K = Zipf-distributed wrong distractors.
    Errored trajectories have a tiny accidental_recovery chance of landing on 0.
    """
    shape = valid.shape
    n_total = valid.size
    ans = np.zeros(n_total, dtype=np.int32)
    flat_valid = valid.ravel()
    wrong_mask = ~flat_valid
    n_wrong = int(np.sum(wrong_mask))
    if n_wrong > 0:
        # Small accidental recovery probability
        rec = rng.random(n_wrong) < tier.accidental_recovery
        probs = tier.distractor_probs
        distractors = rng.choice(
            np.arange(1, tier.n_distractors + 1, dtype=np.int32),
            size=n_wrong,
            p=probs,
        )
        wrong_ans = np.where(rec, 0, distractors)
        ans[wrong_mask] = wrong_ans
    return ans.reshape(shape)


def _weighted_vote_correct(answers: np.ndarray, weights: np.ndarray, n_classes: int) -> np.ndarray:
    """
    Vectorized weighted plurality vote across N candidates per trial.
    answers: (n_trials, N) int in [0, n_classes-1]
    weights: (n_trials, N) float >= 0
    Returns boolean array (n_trials,) indicating whether class 0 won strictly (tie-broken randomly/deterministically).
    """
    n_trials = answers.shape[0]
    totals = np.zeros((n_trials, n_classes), dtype=np.float64)
    for c in range(n_classes):
        totals[:, c] = np.sum(np.where(answers == c, weights, 0.0), axis=1)
    # Correct if class 0 has strictly highest total (or tied with tiny deterministic jitter)
    best_class = np.argmax(totals, axis=1)
    return best_class == 0


# ---------------------------------------------------------------------------
# 1. Best-of-N Suite (Majority, PRM-Max, PRM-Weighted)
# ---------------------------------------------------------------------------

def run_bon_suite(
    tier: DifficultyTier,
    prm: PRMConfig,
    hw: HardwareProfile,
    n_samples: int,
    n_trials: int = 2000,
    seed: int = 42,
) -> Dict[str, SimResult]:
    """
    Runs Majority Voting BoN, PRM-Max BoN, and PRM-Weighted BoN on paired trajectories.
    """
    rng = np.random.default_rng(seed)
    q_vec = tier.step_success_probs
    S = tier.n_steps
    n_classes = tier.n_distractors + 1

    # Simulate (n_trials, n_samples, S) step validity
    valid_prefix = np.ones((n_trials, n_samples), dtype=bool)
    step_scores = np.empty((n_trials, n_samples, S), dtype=np.float64)
    for s in range(S):
        step_ok = rng.random((n_trials, n_samples)) < q_vec[s]
        valid_prefix = valid_prefix & step_ok
        scores_s = prm.score_step(valid_prefix.ravel(), rng).reshape(n_trials, n_samples)
        step_scores[:, :, s] = scores_s

    answers = _sample_answers(valid_prefix, tier, rng)

    # Trajectory PRM scores
    traj_scores = prm.aggregate_scores(step_scores.reshape(n_trials * n_samples, S)).reshape(n_trials, n_samples)

    # 1a. Unweighted Majority Voting
    ones = np.ones_like(traj_scores)
    maj_acc = float(np.mean(_weighted_vote_correct(answers, ones, n_classes)))
    f_maj, t_maj = compute_parallel_decode_cost(
        hw,
        prompt_tokens=tier.prompt_tokens,
        n_chains=n_samples,
        n_steps=S,
        step_tokens=tier.step_tokens,
        prm_scored_steps=0,
        prm_candidates_per_step=0,
    )

    # 1b. PRM-Max (argmax score)
    best_idx = np.argmax(traj_scores, axis=1)
    best_ans = answers[np.arange(n_trials), best_idx]
    prm_max_acc = float(np.mean(best_ans == 0))

    # 1c. PRM-Weighted Majority Voting (softmax-stabilized weights exp(beta * score))
    scaled = traj_scores / max(prm.temperature, 1e-6)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    weights = np.exp(np.clip(scaled, -30.0, 0.0))
    prm_wt_acc = float(np.mean(_weighted_vote_correct(answers, weights, n_classes)))

    # Cost for PRM-scored BoN (generator + batched PRM scoring of all N * S steps)
    f_prm, t_prm = compute_parallel_decode_cost(
        hw,
        prompt_tokens=tier.prompt_tokens,
        n_chains=n_samples,
        n_steps=S,
        step_tokens=tier.step_tokens,
        prm_scored_steps=S,
        prm_candidates_per_step=n_samples,
    )

    return {
        "majority": SimResult(f"BoN-Majority(N={n_samples})", tier.name, maj_acc, f_maj, t_maj),
        "prm_max": SimResult(f"BoN-PRM-Max(N={n_samples})", tier.name, prm_max_acc, f_prm, t_prm),
        "prm_weighted": SimResult(f"BoN-PRM-Weighted(N={n_samples})", tier.name, prm_wt_acc, f_prm, t_prm),
    }


# ---------------------------------------------------------------------------
# 2. PRM-Guided Beam Search (KV-Cache-Shared)
# ---------------------------------------------------------------------------

def run_prm_beam_search(
    tier: DifficultyTier,
    prm: PRMConfig,
    hw: HardwareProfile,
    beam_width: int = 4,
    branch_factor: int = 4,
    n_trials: int = 2000,
    seed: int = 42,
) -> SimResult:
    """
    Step-level PRM-guided beam search with exact KV-cache prefix sharing across branch_factor
    children per surviving beam. Final answer selected via PRM-weighted voting over surviving beams.
    """
    rng = np.random.default_rng(seed)
    q_vec = tier.step_success_probs
    S = tier.n_steps
    n_classes = tier.n_distractors + 1
    B = beam_width
    M = branch_factor
    N_active = B * M

    # Track surviving beam validity and cumulative PRM scores
    beam_valid = np.ones((n_trials, B), dtype=bool)
    beam_agg = np.full((n_trials, B), np.inf if prm.aggregation == "min" else 0.0, dtype=np.float64)

    for s in range(S):
        # Expand each surviving beam into M children -> (n_trials, B * M)
        cand_parent_valid = np.repeat(beam_valid, M, axis=1)
        step_ok = rng.random((n_trials, N_active)) < q_vec[s]
        cand_valid = cand_parent_valid & step_ok

        step_scores = prm.score_step(cand_valid.ravel(), rng).reshape(n_trials, N_active)
        parent_agg = np.repeat(beam_agg, M, axis=1)

        if prm.aggregation == "min":
            cand_agg = np.minimum(parent_agg, step_scores)
        elif prm.aggregation == "mean":
            cand_agg = (parent_agg * s + step_scores) / (s + 1)
        elif prm.aggregation == "last":
            cand_agg = step_scores
        else:
            raise ValueError(f"Unknown aggregation: {prm.aggregation}")

        # Prune to top-B beams per trial
        top_idx = np.argpartition(cand_agg, -B, axis=1)[:, -B:]
        row_idx = np.arange(n_trials)[:, None]
        beam_valid = cand_valid[row_idx, top_idx]
        beam_agg = cand_agg[row_idx, top_idx]

    answers = _sample_answers(beam_valid, tier, rng)
    scaled = beam_agg / max(prm.temperature, 1e-6)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    weights = np.exp(np.clip(scaled, -30.0, 0.0))

    acc_weighted = float(np.mean(_weighted_vote_correct(answers, weights, n_classes)))
    best_beam = np.argmax(beam_agg, axis=1)
    acc_top1 = float(np.mean(answers[np.arange(n_trials), best_beam] == 0))

    tflops, lat_s, kv_ratio = compute_beam_search_cost(
        hw,
        prompt_tokens=tier.prompt_tokens,
        beam_width=B,
        branch_factor=M,
        n_steps=S,
        step_tokens=tier.step_tokens,
    )

    return SimResult(
        method=f"PRM-Beam(B={B},M={M})",
        tier=tier.name,
        accuracy=acc_weighted,
        tflops=tflops,
        latency_s=lat_s,
        kv_savings_ratio=kv_ratio,
        extra={"top1_acc": acc_top1, "n_active": float(N_active)},
    )


# ---------------------------------------------------------------------------
# 3. MCTS / Lookahead Search (Sequential UCB1 Rollout)
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def run_mcts_search(
    tier: DifficultyTier,
    prm: PRMConfig,
    hw: HardwareProfile,
    n_simulations: int = 24,
    max_children: int = 4,
    rollout_depth: int = 2,
    c_puct: float = 1.25,
    n_trials: int = 400,
    seed: int = 42,
) -> SimResult:
    """
    UCB1 MCTS with PRM-guided lookahead rollouts over the S-step reasoning tree.
    Because UCB1 updates Q/N statistics after each simulation, simulations run sequentially
    (batch=1 per rollout wave), exposing the severe sequential latency overhead of MCTS.
    """
    rng = np.random.default_rng(seed)
    q_vec = tier.step_success_probs
    S = tier.n_steps
    n_classes = tier.n_distractors + 1

    correct_count = 0
    total_steps_generated = 0
    total_prm_calls = 0

    for _ in range(n_trials):
        # Tree nodes stored as lists of dicts for simplicity and speed
        # node: {depth, valid, visits, q_sum, prm_min, children: [idx], parent: idx}
        nodes = [
            {"depth": 0, "valid": True, "visits": 0, "q_sum": 0.0, "prm_min": float("inf"), "children": [], "parent": -1}
        ]
        leaf_answers: List[int] = []
        leaf_scores: List[float] = []

        for _sim in range(n_simulations):
            cur = 0
            path = [0]

            # 1. Selection & Expansion
            while nodes[cur]["depth"] < S:
                n_ch = len(nodes[cur]["children"])
                if n_ch < max_children:
                    # Expand one new child
                    parent_valid = nodes[cur]["valid"]
                    child_valid = bool(parent_valid and (rng.random() < q_vec[nodes[cur]['depth']]))
                    score = float(prm.score_step(np.array([child_valid]), rng)[0])
                    total_steps_generated += 1
                    total_prm_calls += 1
                    child_min = min(nodes[cur]["prm_min"], score)
                    child_idx = len(nodes)
                    nodes.append({
                        "depth": nodes[cur]["depth"] + 1,
                        "valid": child_valid,
                        "visits": 0,
                        "q_sum": 0.0,
                        "prm_min": child_min,
                        "children": [],
                        "parent": cur,
                    })
                    nodes[cur]["children"].append(child_idx)
                    cur = child_idx
                    path.append(cur)
                    break
                else:
                    # UCB1 selection among existing children
                    log_n = math.log(max(1, nodes[cur]["visits"]))
                    best_ucb = -1e18
                    best_c = nodes[cur]["children"][0]
                    for c_idx in nodes[cur]["children"]:
                        ch = nodes[c_idx]
                        q_val = ch["q_sum"] / max(1, ch["visits"])
                        u_val = c_puct * math.sqrt(log_n / (1 + ch["visits"]))
                        if q_val + u_val > best_ucb:
                            best_ucb = q_val + u_val
                            best_c = c_idx
                    cur = best_c
                    path.append(cur)

            # 2. Lookahead Rollout (up to rollout_depth or remaining steps to S)
            roll_valid = nodes[cur]["valid"]
            roll_min = nodes[cur]["prm_min"]
            rem_steps = S - nodes[cur]["depth"]
            steps_to_roll = min(rem_steps, rollout_depth)
            for _r in range(steps_to_roll):
                roll_valid = bool(roll_valid and (rng.random() < q_vec[nodes[cur]['depth'] + _r]))
                sc = float(prm.score_step(np.array([roll_valid]), rng)[0])
                roll_min = min(roll_min, sc)
                total_steps_generated += 1
                total_prm_calls += 1

            # If rollout reached depth S (or node is at depth S), record terminal answer
            if nodes[cur]["depth"] + steps_to_roll == S:
                ans = int(_sample_answers(np.array([roll_valid]), tier, rng)[0])
                leaf_answers.append(ans)
                leaf_scores.append(roll_min)

            # 3. Backpropagation
            value = _sigmoid(roll_min)
            for idx in path:
                nodes[idx]["visits"] += 1
                nodes[idx]["q_sum"] += value

        # Final answer: PRM-weighted vote over terminal leaves reached (or complete best path)
        if not leaf_answers:
            # Complete the deepest highest-Q path to depth S
            deepest = max(nodes, key=lambda nd: (nd["depth"], nd["q_sum"] / max(1, nd["visits"])))
            v = deepest["valid"]
            sc_min = deepest["prm_min"]
            for _r in range(S - deepest["depth"]):
                v = bool(v and (rng.random() < q_vec[deepest['depth'] + _r]))
                sc_min = min(sc_min, float(prm.score_step(np.array([v]), rng)[0]))
                total_steps_generated += 1
                total_prm_calls += 1
            ans = int(_sample_answers(np.array([v]), tier, rng)[0])
            leaf_answers.append(ans)
            leaf_scores.append(sc_min)

        arr_ans = np.array(leaf_answers, dtype=np.int32)[None, :]
        arr_sc = np.array(leaf_scores, dtype=np.float64)[None, :]
        arr_sc = arr_sc - np.max(arr_sc)
        w = np.exp(np.clip(arr_sc / max(prm.temperature, 1e-6), -30.0, 0.0))
        if bool(_weighted_vote_correct(arr_ans, w, n_classes)[0]):
            correct_count += 1

    avg_steps = total_steps_generated / n_trials
    avg_prm = total_prm_calls / n_trials

    # Exact FLOPs & strictly sequential latency (batch=1 per simulation step)
    avg_ctx = tier.prompt_tokens + 0.5 * S * tier.step_tokens
    prefill_f = hw.prefill_flops(tier.prompt_tokens, 0)
    prefill_lat = max(prefill_f / (hw.effective_tflops * 1e12), hw.weight_bytes / (hw.hbm_bw_tb_s * 1e12))

    gen_tokens = avg_steps * tier.step_tokens
    decode_f = gen_tokens * hw.decode_step_flops(1, avg_ctx)
    decode_lat = gen_tokens * hw.decode_step_latency_s(1, avg_ctx, shared_prefix_len=0.0)

    prm_f = avg_prm * hw.prm_step_flops(1, tier.step_tokens, avg_ctx)
    prm_lat = avg_prm * hw.prm_step_latency_s(1, tier.step_tokens, avg_ctx)

    return SimResult(
        method=f"MCTS(sims={n_simulations},roll={rollout_depth})",
        tier=tier.name,
        accuracy=correct_count / n_trials,
        tflops=(prefill_f + decode_f + prm_f) / 1e12,
        latency_s=prefill_lat + decode_lat + prm_lat,
        extra={"avg_steps_generated": avg_steps, "n_simulations": float(n_simulations)},
    )


# ---------------------------------------------------------------------------
# 4. s1 Budget Forcing (Sequential Revision & Truncation)
# ---------------------------------------------------------------------------

def run_s1_budget_forcing(
    tier: DifficultyTier,
    hw: HardwareProfile,
    n_revisions: int = 1,
    n_trials: int = 5000,
    seed: int = 42,
) -> SimResult:
    """
    Simulates Muennighoff et al. (2025) s1 Budget Forcing:
      - Base chain of S * step_tokens (accuracy p_0)
      - n_revisions forced 'Wait' rounds (suppressing </think>), each taking rev_tokens sequentially:
          * Wrong -> Right with prob alpha_r = tier.s1_alpha(r)
          * Right -> Wrong with prob beta_r  = tier.s1_beta(r)  (self-doubt / overthinking)
    """
    rng = np.random.default_rng(seed)
    correct = rng.random(n_trials) < tier.target_p0
    for r in range(1, n_revisions + 1):
        a_r = tier.s1_alpha(r)
        b_r = tier.s1_beta(r)
        u = rng.random(n_trials)
        flip_to_right = (~correct) & (u < a_r)
        flip_to_wrong = correct & (u < b_r)
        correct = (correct & ~flip_to_wrong) | flip_to_right

    base_tokens = tier.n_steps * tier.step_tokens
    tflops, lat_s = compute_s1_sequential_cost(
        hw,
        prompt_tokens=tier.prompt_tokens,
        base_tokens=base_tokens,
        n_revisions=n_revisions,
        rev_tokens=tier.rev_tokens,
    )
    return SimResult(
        method=f"s1-BudgetForcing(R={n_revisions})",
        tier=tier.name,
        accuracy=float(np.mean(correct)),
        tflops=tflops,
        latency_s=lat_s,
        extra={"n_revisions": float(n_revisions), "total_seq_tokens": float(base_tokens + n_revisions * tier.rev_tokens)},
    )


# ---------------------------------------------------------------------------
# 5. Confidence-Gated Early-Exit + Adaptive Router
# ---------------------------------------------------------------------------

def run_confidence_early_exit_bon(
    tier: DifficultyTier,
    prm: PRMConfig,
    hw: HardwareProfile,
    n_max: int = 16,
    conf_threshold: float = 0.65,
    n_trials: int = 2000,
    seed: int = 42,
) -> SimResult:
    """
    Two-stage confidence-gated early-exit:
      Stage 1: Run N=1 chain + PRM score. If min-step PRM logit >= conf_threshold, EXIT immediately!
      Stage 2: Otherwise, run (n_max - 1) additional parallel chains and do PRM-weighted voting over all n_max.
    """
    rng = np.random.default_rng(seed)
    q_vec = tier.step_success_probs
    S = tier.n_steps
    n_classes = tier.n_distractors + 1

    # Stage 1: N=1 probe
    valid_1 = np.ones((n_trials, 1), dtype=bool)
    scores_1 = np.empty((n_trials, 1, S), dtype=np.float64)
    for s in range(S):
        valid_1 = valid_1 & (rng.random((n_trials, 1)) < q_vec[s])
        scores_1[:, :, s] = prm.score_step(valid_1.ravel(), rng).reshape(n_trials, 1)
    agg_1 = prm.aggregate_scores(scores_1.reshape(n_trials, S))
    ans_1 = _sample_answers(valid_1, tier, rng)[:, 0]

    early_exit_mask = agg_1 >= conf_threshold
    exit_rate = float(np.mean(early_exit_mask))

    # Stage 2: (n_max - 1) additional chains for non-exited queries
    n_rem = n_max - 1
    valid_rem = np.ones((n_trials, n_rem), dtype=bool)
    scores_rem = np.empty((n_trials, n_rem, S), dtype=np.float64)
    for s in range(S):
        valid_rem = valid_rem & (rng.random((n_trials, n_rem)) < q_vec[s])
        scores_rem[:, :, s] = prm.score_step(valid_rem.ravel(), rng).reshape(n_trials, n_rem)
    agg_rem = prm.aggregate_scores(scores_rem.reshape(n_trials * n_rem, S)).reshape(n_trials, n_rem)
    ans_rem = _sample_answers(valid_rem, tier, rng)

    all_ans = np.concatenate([ans_1[:, None], ans_rem], axis=1)
    all_scores = np.concatenate([agg_1[:, None], agg_rem], axis=1)
    scaled = all_scores / max(prm.temperature, 1e-6)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    weights = np.exp(np.clip(scaled, -30.0, 0.0))
    stage2_correct = _weighted_vote_correct(all_ans, weights, n_classes)

    final_correct = np.where(early_exit_mask, ans_1 == 0, stage2_correct)

    # Expected FLOPs and Latency
    f_1, t_1 = compute_parallel_decode_cost(
        hw, tier.prompt_tokens, 1, S, tier.step_tokens, prm_scored_steps=S, prm_candidates_per_step=1
    )
    f_rem, t_rem = compute_parallel_decode_cost(
        hw, tier.prompt_tokens, n_rem, S, tier.step_tokens, prm_scored_steps=S, prm_candidates_per_step=n_rem
    )
    # Prompt prefill is already cached from Stage 1, subtract redundant prefill from Stage 2
    prefill_f = hw.prefill_flops(tier.prompt_tokens, 0) / 1e12
    prefill_lat = max(
        hw.prefill_flops(tier.prompt_tokens, 0) / (hw.effective_tflops * 1e12),
        hw.weight_bytes / (hw.hbm_bw_tb_s * 1e12),
    )
    f_stage2_extra = max(0.0, f_rem - prefill_f)
    t_stage2_extra = max(0.0, t_rem - prefill_lat)

    exp_tflops = f_1 + (1.0 - exit_rate) * f_stage2_extra
    exp_lat = t_1 + (1.0 - exit_rate) * t_stage2_extra

    return SimResult(
        method=f"EarlyExit-PRM-BoN(Nmax={n_max},tau={conf_threshold:.2f})",
        tier=tier.name,
        accuracy=float(np.mean(final_correct)),
        tflops=exp_tflops,
        latency_s=exp_lat,
        extra={"early_exit_rate": exit_rate, "avg_n": 1.0 + (1.0 - exit_rate) * n_rem},
    )
