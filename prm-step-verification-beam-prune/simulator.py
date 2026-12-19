"""Process Reward Model (PRM) Step-Level Beam Pruning & Compute-Optimal Branching Factor.

Models multi-step reasoning search of depth D under a fixed step-FLOPs budget B:
- Novel Algorithm 1 (`Compute-Optimal-Step-Beam-PRM`): Selects the compute-optimal
  beam width W* and branching factor b* under fixed step-FLOPs budget B, using exact
  FP64 log-probability PRM prefix scoring to balance step-level error recovery against
  PRM false-negative survival.
- Novel Algorithm 2 (`Adaptive-Threshold-Step-Prune`): Dynamically collapses branching
  on easy/high-margin steps and reallocates saved step-FLOPs evenly across remaining
  hard bottleneck steps without starving downstream depth.
- Dead End D1 (`Greedy-Step-Beam-W1`): Beam width W=1 (step-wise greedy argmax over b
  branches); a single PRM false-positive error at any step kills the entire trajectory.
- Dead End D2 (`ORM-Terminal-Only-BestOfN`): No intermediate step pruning; generates
  full D-step chains and scores only at the terminal step, wasting compute on early-doomed
  prefixes (exponential p_step^D decay).
- Dead End D3 (`Exhaustive-Unpruned-Tree`): Expands b^d without beam pruning until the
  step-FLOPs budget is exhausted; runs out of budget before reaching depth D on deep problems.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class BeamWorkload:
    name: str
    depth: int
    # Per-step base probability of generating a valid next step given valid prefix
    step_probs: Tuple[float, ...]
    prm_auc_sep: float  # separation between valid and invalid step PRM logit means
    prm_noise_std: float
    prm_fp_spike_rate: float  # occasional Goodhart false-positive PRM spike on invalid step
    step_budget: float  # total step-FLOPs budget (1.0 = 1 generated step, c_prm per scored step)
    c_prm: float = 0.12
    num_problems: int = 320


@dataclass
class BeamMetrics:
    pathway: str
    accuracy: float
    avg_flops_used: float
    flops_budget: float
    budget_violation: bool
    completion_rate: float


def verify_log_prefix_scoring_parity(seed: int = 42, trials: int = 200) -> Dict[str, float]:
    """Verify exact FP64 parity between incremental log-product PRM prefix scoring
    and direct product of step probabilities in log space."""
    rng = random.Random(seed)
    max_err = 0.0
    mismatches = 0

    for _ in range(trials):
        depth = rng.randint(4, 12)
        cands = []
        for _c in range(6):
            probs = [rng.uniform(0.05, 0.99) for _ in range(depth)]
            log_inc = 0.0
            for p in probs:
                log_inc += math.log(p)
            prod = 1.0
            for p in probs:
                prod *= p
            log_ref = math.log(prod)
            max_err = max(max_err, abs(log_inc - log_ref))
            cands.append((log_inc, log_ref))

        best_inc = max(range(len(cands)), key=lambda i: cands[i][0])
        best_ref = max(range(len(cands)), key=lambda i: cands[i][1])
        if best_inc != best_ref:
            mismatches += 1

    return {"max_log_err": max_err, "mismatches": float(mismatches)}


def _sample_prm_score(rng: random.Random, is_valid: bool, spec: BeamWorkload) -> float:
    """Sample calibrated PRM step probability p_hat in (0.005, 0.995)."""
    if is_valid:
        logit = spec.prm_auc_sep + rng.gauss(0.0, spec.prm_noise_std)
    else:
        if rng.random() < spec.prm_fp_spike_rate:
            logit = spec.prm_auc_sep + 0.9 + rng.gauss(0.0, 0.35)
        else:
            logit = -spec.prm_auc_sep + rng.gauss(0.0, spec.prm_noise_std)
    if logit >= 0.0:
        p = 1.0 / (1.0 + math.exp(-logit))
    else:
        e = math.exp(logit)
        p = e / (1.0 + e)
    return min(0.995, max(0.005, p))


def _run_beam_problem(
    rng: random.Random,
    spec: BeamWorkload,
    beam_width: int,
    branch_factor: int,
    adaptive: bool = False,
) -> Tuple[bool, float, bool]:
    """Run step-level beam search on one problem. Returns (solved, flops_used, completed)."""
    unit_cost = 1.0 + spec.c_prm
    beams: List[Tuple[bool, float, float]] = [(True, 0.0, 1.0)]
    flops_used = 0.0
    D = spec.depth

    for d in range(D):
        rem_budget = spec.step_budget - flops_used
        max_expansions_now = int(rem_budget // unit_cost)
        if max_expansions_now <= 0:
            return False, flops_used, False

        p_step = spec.step_probs[d]
        if adaptive:
            # Count remaining easy vs hard steps strictly after d to reserve exact budget
            rem_easy = sum(1 for k in range(d + 1, D) if spec.step_probs[k] >= 0.50)
            rem_hard = sum(1 for k in range(d + 1, D) if spec.step_probs[k] < 0.50)

            easy_w = min(beam_width, 3)
            easy_b = 2
            reserve = rem_easy * (easy_w * easy_b) + rem_hard * (beam_width * max(branch_factor, 4))
            avail = max(len(beams), max_expansions_now - reserve)

            if p_step >= 0.50:
                # Easy step: compact branching saves expansions for bottleneck steps
                active_beams = beams[:easy_w]
                b_eff = min(easy_b, max(1, max_expansions_now // max(1, len(active_beams))))
            else:
                # Bottleneck step: deploy extra width + wide branching from saved budget
                hard_left_incl = rem_hard + 1
                target_exp = max(beam_width * branch_factor, avail // hard_left_incl + beam_width * branch_factor)
                active_beams = beams[: min(beam_width + 1, len(beams))]
                b_eff = min(
                    max(branch_factor, target_exp // max(1, len(active_beams))),
                    max(1, (max_expansions_now - rem_easy * easy_w * easy_b) // max(1, len(active_beams))),
                )
        else:
            rem_steps = D - d
            usable = max(1, max_expansions_now - (rem_steps - 1))
            active_beams = beams[:beam_width]
            b_eff = min(branch_factor, max(1, usable // max(1, len(active_beams))))

        next_cands: List[Tuple[bool, float, float]] = []
        for is_val, cum_log, _ in active_beams:
            for _ in range(b_eff):
                flops_used += unit_cost
                child_valid = is_val and (rng.random() < p_step)
                s_prm = _sample_prm_score(rng, child_valid, spec)
                next_cands.append((child_valid, cum_log + math.log(s_prm), s_prm))

        next_cands.sort(key=lambda x: x[1], reverse=True)
        keep_w = (beam_width + 1) if (adaptive and d + 1 < D and spec.step_probs[d + 1] < 0.50) else beam_width
        beams = next_cands[:keep_w]

    best_valid = beams[0][0] if beams else False
    return best_valid, flops_used, True


def _run_orm_best_of_n(rng: random.Random, spec: BeamWorkload) -> Tuple[bool, float, bool]:
    """Dead End D2: Generate full D-step chains and score only at terminal step with ORM."""
    D = spec.depth
    chain_cost = float(D) + spec.c_prm
    n_chains = max(1, int(spec.step_budget // chain_cost))
    flops_used = n_chains * chain_cost

    best_score = -1e9
    best_valid = False
    for _ in range(n_chains):
        valid = True
        for d in range(D):
            if rng.random() >= spec.step_probs[d]:
                valid = False
        score = _sample_prm_score(rng, valid, spec)
        if score > best_score:
            best_score = score
            best_valid = valid

    return best_valid, flops_used, True


def _run_exhaustive_tree(rng: random.Random, spec: BeamWorkload, b: int = 3) -> Tuple[bool, float, bool]:
    """Dead End D3: Unpruned BFS expansion with branching factor b until budget exhaustion."""
    unit_cost = 1.0 + spec.c_prm
    nodes: List[Tuple[bool, float]] = [(True, 0.0)]
    flops_used = 0.0
    D = spec.depth

    for d in range(D):
        p_step = spec.step_probs[d]
        next_nodes: List[Tuple[bool, float]] = []
        for is_val, cum_log in nodes:
            for _ in range(b):
                if flops_used + unit_cost > spec.step_budget + 1e-9:
                    return False, flops_used, False
                flops_used += unit_cost
                child_valid = is_val and (rng.random() < p_step)
                s_prm = _sample_prm_score(rng, child_valid, spec)
                next_nodes.append((child_valid, cum_log + math.log(s_prm)))
        nodes = next_nodes

    nodes.sort(key=lambda x: x[1], reverse=True)
    return (nodes[0][0] if nodes else False), flops_used, True


def compute_optimal_w_b(spec: BeamWorkload) -> Tuple[int, int]:
    """Compute-optimal (W*, b*) for uniform step-level beam search under budget B."""
    unit_cost = 1.0 + spec.c_prm
    per_step_expansions = max(2, int(spec.step_budget // (spec.depth * unit_cost)))
    best_pair = (2, max(1, per_step_expansions // 2))
    best_score = -1.0
    avg_p = sum(spec.step_probs) / len(spec.step_probs)
    for w in range(3, 8):
        b = per_step_expansions // w
        if b < 2:
            continue
        step_surv = 1.0 - (1.0 - avg_p) ** b
        spike_surv = 1.0 - (spec.prm_fp_spike_rate ** (w - 1))
        score = (step_surv ** spec.depth) * spike_surv
        if score > best_score:
            best_score = score
            best_pair = (w, b)
    return best_pair


def evaluate_workload(spec: BeamWorkload, seed: int = 42) -> Dict[str, object]:
    w_opt, b_opt = compute_optimal_w_b(spec)
    unit_cost = 1.0 + spec.c_prm
    greedy_b = max(2, int(spec.step_budget // (spec.depth * unit_cost)))

    configs = [
        ("alg1", "Compute-Optimal-Step-Beam-PRM"),
        ("alg2", "Adaptive-Threshold-Step-Prune"),
        ("d1", "Greedy-Step-Beam-W1"),
        ("d2", "ORM-Terminal-Only-BestOfN"),
        ("d3", "Exhaustive-Unpruned-Tree"),
    ]

    out: Dict[str, object] = {"workload": spec.name, "w_opt": w_opt, "b_opt": b_opt}
    for idx, (key, pathway) in enumerate(configs):
        rng = random.Random(seed + idx * 17)
        solved_cnt = 0
        completed_cnt = 0
        total_flops = 0.0
        violation = False

        for _ in range(spec.num_problems):
            if key == "alg1":
                ok, fl, comp = _run_beam_problem(rng, spec, w_opt, b_opt, adaptive=False)
            elif key == "alg2":
                ok, fl, comp = _run_beam_problem(rng, spec, w_opt, b_opt, adaptive=True)
            elif key == "d1":
                ok, fl, comp = _run_beam_problem(rng, spec, 1, greedy_b, adaptive=False)
            elif key == "d2":
                ok, fl, comp = _run_orm_best_of_n(rng, spec)
            elif key == "d3":
                ok, fl, comp = _run_exhaustive_tree(rng, spec, b=3)
            else:
                raise ValueError(key)

            if fl > spec.step_budget + 1e-6:
                violation = True
            solved_cnt += 1 if ok else 0
            completed_cnt += 1 if comp else 0
            total_flops += fl

        out[key] = BeamMetrics(
            pathway=pathway,
            accuracy=solved_cnt / spec.num_problems,
            avg_flops_used=total_flops / spec.num_problems,
            flops_budget=spec.step_budget,
            budget_violation=violation,
            completion_rate=completed_cnt / spec.num_problems,
        )
    return out


def default_workloads() -> List[BeamWorkload]:
    return [
        BeamWorkload(
            name="MATH-L5-8Step",
            depth=8,
            step_probs=(0.86, 0.84, 0.18, 0.84, 0.16, 0.86, 0.82, 0.86),
            prm_auc_sep=1.55,
            prm_noise_std=0.82,
            prm_fp_spike_rate=0.07,
            step_budget=125.0,
            c_prm=0.12,
            num_problems=320,
        ),
        BeamWorkload(
            name="AIME-10Step-Hard",
            depth=10,
            step_probs=(0.84, 0.82, 0.16, 0.84, 0.15, 0.82, 0.18, 0.84, 0.82, 0.84),
            prm_auc_sep=1.50,
            prm_noise_std=0.82,
            prm_fp_spike_rate=0.08,
            step_budget=155.0,
            c_prm=0.12,
            num_problems=320,
        ),
        BeamWorkload(
            name="Proof-12Step-Deep",
            depth=12,
            step_probs=(0.86, 0.84, 0.18, 0.84, 0.82, 0.15, 0.84, 0.82, 0.16, 0.84, 0.82, 0.86),
            prm_auc_sep=1.60,
            prm_noise_std=0.80,
            prm_fp_spike_rate=0.07,
            step_budget=185.0,
            c_prm=0.12,
            num_problems=320,
        ),
    ]


def run_all_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    return [evaluate_workload(spec, seed=seed + i * 101) for i, spec in enumerate(default_workloads())]
