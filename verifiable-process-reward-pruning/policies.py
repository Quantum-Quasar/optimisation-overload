"""Tree-search test-time compute policies with neural PRM and sound symbolic pruning."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from search_model import (
    ComputeConfig,
    ProblemConfig,
    StepNode,
    expand_node,
    symbolic_verify_node,
)


@dataclass(frozen=True)
class ProblemOutcome:
    """Per-problem search metrics."""

    solved: bool
    steps_generated: int
    prm_evals: int
    sym_calls: int
    sym_batches: int
    sym_false_negatives: int  # Must be 0 for sound symbolic verifier
    prm_valid_pruned: int  # Valid nodes pruned by neural PRM before symbolic check
    total_flops: float
    wall_latency_ms: float


def _root_node() -> StepNode:
    return StepNode(depth=0, is_valid=True, is_hack_trap=False, prm_score=1.0, cum_prm_score=0.0)


def run_best_of_n(
    n_samples: int,
    c_cfg: ComputeConfig,
    p_cfg: ProblemConfig,
    rng: np.random.Generator,
) -> ProblemOutcome:
    """Baseline 1: Unpruned Best-of-N with final-answer verifier only."""
    solved = False
    steps_gen = 0
    for _ in range(n_samples):
        cur = _root_node()
        for _ in range(c_cfg.depth):
            cur = expand_node(cur, 1, p_cfg, rng)[0]
            steps_gen += 1
        if cur.is_valid:
            solved = True

    # GPU generates N trajectories in parallel batches of 16; final verifier checks N leaves in parallel
    gen_batches = math.ceil(n_samples / 16.0)
    wall_ms = gen_batches * c_cfg.depth * c_cfg.t_gen_ms + c_cfg.t_final_ms * math.ceil(n_samples / 16.0)
    total_flops = steps_gen * c_cfg.c_gen_flops
    return ProblemOutcome(
        solved=solved,
        steps_generated=steps_gen,
        prm_evals=0,
        sym_calls=n_samples,
        sym_batches=math.ceil(n_samples / 16.0),
        sym_false_negatives=0,
        prm_valid_pruned=0,
        total_flops=total_flops,
        wall_latency_ms=wall_ms,
    )


def run_neural_prm_beam(
    beam_width: int,
    branching_k: int,
    c_cfg: ComputeConfig,
    p_cfg: ProblemConfig,
    rng: np.random.Generator,
) -> ProblemOutcome:
    """Baseline 2: Neural-PRM Beam Search (fast, no intermediate symbolic verifier)."""
    beam = [_root_node()]
    steps_gen = 0
    prm_evals = 0
    prm_valid_pruned = 0
    wall_ms = 0.0

    for _ in range(c_cfg.depth):
        candidates: list[StepNode] = []
        for node in beam:
            children = expand_node(node, branching_k, p_cfg, rng)
            candidates.extend(children)
            steps_gen += len(children)

        prm_evals += len(candidates)
        # GPU parallel step generation + batched PRM scoring
        gen_waves = math.ceil(len(candidates) / 16.0)
        wall_ms += gen_waves * c_cfg.t_gen_ms + c_cfg.t_prm_ms * math.ceil(len(candidates) / 32.0)

        candidates.sort(key=lambda n: n.cum_prm_score, reverse=True)
        kept = candidates[:beam_width]
        dropped = candidates[beam_width:]
        prm_valid_pruned += sum(1 for n in dropped if n.is_valid)
        beam = kept

    # Final-answer verifier on surviving leaves
    wall_ms += c_cfg.t_final_ms
    solved = any(n.is_valid for n in beam)
    total_flops = steps_gen * c_cfg.c_gen_flops + prm_evals * c_cfg.c_prm_flops
    return ProblemOutcome(
        solved=solved,
        steps_generated=steps_gen,
        prm_evals=prm_evals,
        sym_calls=len(beam),
        sym_batches=1,
        sym_false_negatives=0,
        prm_valid_pruned=prm_valid_pruned,
        total_flops=total_flops,
        wall_latency_ms=wall_ms,
    )


def run_sync_symbolic_step(
    beam_width: int,
    branching_k: int,
    c_cfg: ComputeConfig,
    p_cfg: ProblemConfig,
    rng: np.random.Generator,
) -> ProblemOutcome:
    """Baseline 3: Synchronous heavy symbolic verifier at every step (m=1, no pre-filter, no async)."""
    beam = [_root_node()]
    steps_gen = 0
    sym_calls = 0
    sym_batches = 0
    sym_fn = 0
    wall_ms = 0.0

    for _ in range(c_cfg.depth):
        if not beam:
            break
        candidates: list[StepNode] = []
        for node in beam:
            children = expand_node(node, branching_k, p_cfg, rng)
            candidates.extend(children)
            steps_gen += len(children)

        gen_waves = math.ceil(len(candidates) / 16.0)
        wall_ms += gen_waves * c_cfg.t_gen_ms

        # Synchronous per-candidate heavy symbolic check (no batch amortization, no async overlap)
        survivors: list[StepNode] = []
        for cand in candidates:
            passed = symbolic_verify_node(cand)
            sym_calls += 1
            sym_batches += 1
            wall_ms += c_cfg.t_sym_ms
            if cand.is_valid and not passed:
                sym_fn += 1
            if passed:
                survivors.append(cand)

        if not survivors:
            beam = []
            break
        survivors.sort(key=lambda n: n.cum_prm_score, reverse=True)
        beam = survivors[:beam_width]

    solved = any(n.is_valid for n in beam)
    total_flops = steps_gen * c_cfg.c_gen_flops
    return ProblemOutcome(
        solved=solved,
        steps_generated=steps_gen,
        prm_evals=0,
        sym_calls=sym_calls,
        sym_batches=sym_batches,
        sym_false_negatives=sym_fn,
        prm_valid_pruned=0,
        total_flops=total_flops,
        wall_latency_ms=wall_ms,
    )


def run_hybsym_stepprune(
    beam_width: int,
    branching_k: int,
    checkpoint_m: int,
    c_cfg: ComputeConfig,
    p_cfg: ProblemConfig,
    rng: np.random.Generator,
    prefilter_ratio: float = 0.65,
) -> ProblemOutcome:
    """Novel HybSym-StepPrune:
    Stage 1: Conservative cheap neural-PRM pre-filter (widens automatically under high PRM dispersion).
    Stage 2: Asynchronous batched sound symbolic checkpoint verifier every `checkpoint_m` steps.
    """
    beam = [_root_node()]
    steps_gen = 0
    prm_evals = 0
    sym_calls = 0
    sym_batches = 0
    sym_fn = 0
    prm_valid_pruned = 0
    wall_ms = 0.0

    for d in range(1, c_cfg.depth + 1):
        if not beam:
            break
        candidates: list[StepNode] = []
        for node in beam:
            children = expand_node(node, branching_k, p_cfg, rng)
            candidates.extend(children)
            steps_gen += len(children)

        prm_evals += len(candidates)
        gen_waves = math.ceil(len(candidates) / 16.0)
        wall_ms += gen_waves * c_cfg.t_gen_ms + c_cfg.t_prm_ms * math.ceil(len(candidates) / 32.0)

        candidates.sort(key=lambda n: n.cum_prm_score, reverse=True)
        is_checkpoint = (d % checkpoint_m == 0) or (d == c_cfg.depth)

        if is_checkpoint:
            # Stage 1: Conservative PRM pre-filter; widen automatically if score std signals OOD noise/hacking
            scores = np.array([c.prm_score for c in candidates], dtype=np.float64)
            eff_ratio = prefilter_ratio
            if len(scores) >= 2 and float(np.std(scores)) > 0.35:
                eff_ratio = min(1.0, prefilter_ratio + 0.25)
            k_keep = max(beam_width * 2, int(math.ceil(len(candidates) * eff_ratio)))
            k_keep = min(len(candidates), k_keep)

            to_verify = candidates[:k_keep]
            pre_dropped = candidates[k_keep:]
            prm_valid_pruned += sum(1 for n in pre_dropped if n.is_valid)

            # Stage 2: Asynchronous batched sound symbolic checkpoint verification
            survivors: list[StepNode] = []
            for cand in to_verify:
                passed = symbolic_verify_node(cand)
                sym_calls += 1
                if cand.is_valid and not passed:
                    sym_fn += 1
                if passed:
                    survivors.append(cand)
            sym_batches += 1
            wall_ms += c_cfg.batched_sym_ms(len(to_verify), async_overlap=True)

            if not survivors:
                beam = []
                break
            beam = survivors[:beam_width]
        else:
            # Non-checkpoint step: keep wider intermediate beam (2 * beam_width) to avoid premature PRM false negatives
            keep_n = min(len(candidates), max(beam_width, min(len(candidates), beam_width * 2)))
            dropped = candidates[keep_n:]
            prm_valid_pruned += sum(1 for n in dropped if n.is_valid)
            beam = candidates[:keep_n]

    solved = any(n.is_valid for n in beam)
    total_flops = steps_gen * c_cfg.c_gen_flops + prm_evals * c_cfg.c_prm_flops
    return ProblemOutcome(
        solved=solved,
        steps_generated=steps_gen,
        prm_evals=prm_evals,
        sym_calls=sym_calls,
        sym_batches=sym_batches,
        sym_false_negatives=sym_fn,
        prm_valid_pruned=prm_valid_pruned,
        total_flops=total_flops,
        wall_latency_ms=wall_ms,
    )


def run_hybsym_mcts(
    step_budget: int,
    branching_k: int,
    checkpoint_m: int,
    c_cfg: ComputeConfig,
    p_cfg: ProblemConfig,
    rng: np.random.Generator,
) -> ProblemOutcome:
    """MCTS variant of HybSym-StepPrune: UCT selection with PRM value prior + checkpoint symbolic dead-end pruning."""

    @dataclass
    class _MCTSNode:
        step: StepNode
        parent: _MCTSNode | None = None
        children: list[_MCTSNode] | None = None
        visits: int = 0
        value_sum: float = 0.0
        dead: bool = False

    root = _MCTSNode(step=_root_node())
    steps_gen = 0
    prm_evals = 0
    sym_calls = 0
    sym_batches = 0
    sym_fn = 0
    wall_ms = 0.0
    solved = False

    while steps_gen < step_budget and not root.dead and not solved:
        # 1. Selection via UCT
        cur = root
        while cur.children is not None and len(cur.children) > 0:
            alive = [ch for ch in cur.children if not ch.dead]
            if not alive:
                cur.dead = True
                break
            log_n = math.log(max(1, cur.visits) + 1.0)
            best_ch = max(
                alive,
                key=lambda ch: (ch.value_sum / max(1, ch.visits))
                + 0.45 * ch.step.prm_score
                + 1.10 * math.sqrt(log_n / (ch.visits + 1.0)),
            )
            cur = best_ch

        if cur.dead:
            continue

        # 2. Expansion
        rem_budget = step_budget - steps_gen
        k_exp = min(branching_k, max(1, rem_budget))
        child_steps = expand_node(cur.step, k_exp, p_cfg, rng)
        steps_gen += len(child_steps)
        prm_evals += len(child_steps)
        wall_ms += c_cfg.t_gen_ms + c_cfg.t_prm_ms

        cur.children = [_MCTSNode(step=s, parent=cur) for s in child_steps]

        # 3. Checkpoint symbolic verification on newly expanded children
        next_depth = cur.step.depth + 1
        is_checkpoint = (next_depth % checkpoint_m == 0) or (next_depth == c_cfg.depth)
        reward = 0.0
        if is_checkpoint:
            # Conservative PRM pre-filter: check top ceil(0.75 * k) children in one async batch
            sorted_ch = sorted(cur.children, key=lambda n: n.step.prm_score, reverse=True)
            k_check = max(1, int(math.ceil(len(sorted_ch) * 0.75)))
            to_check = sorted_ch[:k_check]
            sym_batches += 1
            wall_ms += c_cfg.batched_sym_ms(len(to_check), async_overlap=True)
            any_alive = False
            for ch in to_check:
                passed = symbolic_verify_node(ch.step)
                sym_calls += 1
                if ch.step.is_valid and not passed:
                    sym_fn += 1
                if not passed:
                    ch.dead = True
                else:
                    any_alive = True
                    if ch.step.depth == c_cfg.depth and ch.step.is_valid:
                        solved = True
            for ch in sorted_ch[k_check:]:
                # Unchecked tail marked dead to save budget
                ch.dead = True
            if not any_alive:
                cur.dead = True
                reward = 0.0
            else:
                reward = 1.0 if solved else 0.75
        else:
            reward = max(ch.step.prm_score for ch in cur.children)

        # 4. Backpropagation
        bp: _MCTSNode | None = cur
        while bp is not None:
            bp.visits += 1
            bp.value_sum += reward
            bp = bp.parent

    total_flops = steps_gen * c_cfg.c_gen_flops + prm_evals * c_cfg.c_prm_flops
    return ProblemOutcome(
        solved=solved,
        steps_generated=steps_gen,
        prm_evals=prm_evals,
        sym_calls=sym_calls,
        sym_batches=sym_batches,
        sym_false_negatives=sym_fn,
        prm_valid_pruned=0,
        total_flops=total_flops,
        wall_latency_ms=wall_ms,
    )
