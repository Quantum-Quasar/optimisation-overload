"""Deterministic benchmark suite for verifiable-process-reward-pruning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from policies import (
    ProblemOutcome,
    run_best_of_n,
    run_hybsym_mcts,
    run_hybsym_stepprune,
    run_neural_prm_beam,
    run_sync_symbolic_step,
)
from search_model import ComputeConfig, ProblemConfig


@dataclass(frozen=True)
class EvalSummary:
    method: str
    num_problems: int
    pass_at_1: float
    mean_steps_gen: float
    mean_sym_calls: float
    total_sym_fn: int
    mean_prm_valid_pruned: float
    mean_flops: float
    mean_latency_ms: float
    flops_per_solved: float


def evaluate_method(
    name: str,
    runner: Callable[[np.random.Generator], ProblemOutcome],
    num_problems: int = 120,
    seed: int = 42,
) -> EvalSummary:
    """Run a method deterministically over `num_problems` independent reasoning trees."""
    rng = np.random.default_rng(seed)
    outcomes = [runner(rng) for _ in range(num_problems)]
    solved_cnt = sum(1 for o in outcomes if o.solved)
    pass1 = solved_cnt / num_problems
    mean_flops = float(np.mean([o.total_flops for o in outcomes]))
    return EvalSummary(
        method=name,
        num_problems=num_problems,
        pass_at_1=pass1,
        mean_steps_gen=float(np.mean([o.steps_generated for o in outcomes])),
        mean_sym_calls=float(np.mean([o.sym_calls for o in outcomes])),
        total_sym_fn=sum(o.sym_false_negatives for o in outcomes),
        mean_prm_valid_pruned=float(np.mean([o.prm_valid_pruned for o in outcomes])),
        mean_flops=mean_flops,
        mean_latency_ms=float(np.mean([o.wall_latency_ms for o in outcomes])),
        flops_per_solved=mean_flops / max(1e-6, pass1),
    )


def run_benchmark_suite(seed: int = 42) -> dict[str, dict[str, EvalSummary]]:
    """Run full ID/OOD comparison, latency wall sweep, PRM noise sweep, k* sweep, and W=1 cliff."""
    results: dict[str, dict[str, EvalSummary]] = {}
    c_cfg = ComputeConfig(depth=8, t_sym_ms=60.0)

    # 1. Core comparison: In-Distribution (ID) Math/Code reasoning trees
    p_id = ProblemConfig(p_step_valid=0.45, prm_sigma=0.20, ood_hack_rate=0.0, domain="math_code_id")
    results["main_id"] = {
        "best_of_n_32": evaluate_method("best_of_n_32", lambda r: run_best_of_n(32, c_cfg, p_id, r), 120, seed),
        "neural_prm_beam": evaluate_method("neural_prm_beam", lambda r: run_neural_prm_beam(4, 4, c_cfg, p_id, r), 120, seed),
        "sync_sym_step": evaluate_method("sync_sym_step", lambda r: run_sync_symbolic_step(4, 4, c_cfg, p_id, r), 120, seed),
        "hybsym_stepprune": evaluate_method("hybsym_stepprune", lambda r: run_hybsym_stepprune(4, 4, 2, c_cfg, p_id, r), 120, seed),
        "hybsym_mcts": evaluate_method("hybsym_mcts", lambda r: run_hybsym_mcts(128, 4, 2, c_cfg, p_id, r), 120, seed),
    }

    # 2. Core comparison: OOD Adversarial Reward-Hacking Math/Code reasoning trees
    p_ood = ProblemConfig(p_step_valid=0.45, prm_sigma=0.50, ood_hack_rate=0.35, ood_hack_bias=0.70, domain="math_code_ood")
    results["main_ood"] = {
        "best_of_n_32": evaluate_method("best_of_n_32", lambda r: run_best_of_n(32, c_cfg, p_ood, r), 120, seed),
        "neural_prm_beam": evaluate_method("neural_prm_beam", lambda r: run_neural_prm_beam(4, 4, c_cfg, p_ood, r), 120, seed),
        "sync_sym_step": evaluate_method("sync_sym_step", lambda r: run_sync_symbolic_step(4, 4, c_cfg, p_ood, r), 120, seed),
        "hybsym_stepprune": evaluate_method("hybsym_stepprune", lambda r: run_hybsym_stepprune(4, 4, 2, c_cfg, p_ood, r), 120, seed),
        "hybsym_mcts": evaluate_method("hybsym_mcts", lambda r: run_hybsym_mcts(128, 4, 2, c_cfg, p_ood, r), 120, seed),
    }

    # 3. Verifier Latency Wall Sweep (t_v in 5, 20, 45, 80, 140 ms)
    lat_sweep: dict[str, EvalSummary] = {}
    for tv in (5.0, 20.0, 45.0, 80.0, 140.0):
        c_tv = ComputeConfig(depth=8, t_sym_ms=tv)
        lat_sweep[f"sync_tv{int(tv)}"] = evaluate_method(
            f"sync_tv{int(tv)}", lambda r, c=c_tv: run_sync_symbolic_step(4, 4, c, p_ood, r), 80, seed
        )
        lat_sweep[f"hybsym_tv{int(tv)}"] = evaluate_method(
            f"hybsym_tv{int(tv)}", lambda r, c=c_tv: run_hybsym_stepprune(4, 4, 2, c, p_ood, r), 80, seed
        )
    results["latency_wall_sweep"] = lat_sweep

    # 4. Neural PRM Noise & OOD Reward-Hacking Sweep (sigma in 0.10, 0.25, 0.45, 0.70)
    noise_sweep: dict[str, EvalSummary] = {}
    for sig, hr in ((0.10, 0.0), (0.25, 0.15), (0.45, 0.30), (0.70, 0.40)):
        p_s = ProblemConfig(p_step_valid=0.45, prm_sigma=sig, ood_hack_rate=hr, ood_hack_bias=0.70)
        noise_sweep[f"prm_sig{sig:.2f}"] = evaluate_method(
            f"prm_sig{sig:.2f}", lambda r, p=p_s: run_neural_prm_beam(4, 4, c_cfg, p, r), 100, seed
        )
        noise_sweep[f"hybsym_sig{sig:.2f}"] = evaluate_method(
            f"hybsym_sig{sig:.2f}", lambda r, p=p_s: run_hybsym_stepprune(4, 4, 2, c_cfg, p, r), 100, seed
        )
    results["prm_noise_sweep"] = noise_sweep

    # 5. Compute-Optimal Branching Factor k* Sweep under fixed compute budget (~128 step gens)
    k_sweep: dict[str, EvalSummary] = {}
    for k in (2, 3, 4, 6, 8):
        # Match total step budget ~128 across depth 8 -> W * k ≈ 16
        w = max(2, round(16 / k))
        k_sweep[f"hybsym_k{k}_w{w}"] = evaluate_method(
            f"hybsym_k{k}_w{w}", lambda r, w_=w, k_=k: run_hybsym_stepprune(w_, k_, 2, c_cfg, p_ood, r), 120, seed
        )
    results["branching_k_sweep"] = k_sweep

    # 6. Over-Aggressive Beam Width W=1 Pruning Cliff
    w_sweep: dict[str, EvalSummary] = {}
    for w in (1, 2, 4, 8):
        w_sweep[f"prm_w{w}"] = evaluate_method(
            f"prm_w{w}", lambda r, w_=w: run_neural_prm_beam(w_, 4, c_cfg, p_ood, r), 120, seed
        )
        w_sweep[f"hybsym_w{w}"] = evaluate_method(
            f"hybsym_w{w}", lambda r, w_=w: run_hybsym_stepprune(w_, 4, 2, c_cfg, p_ood, r), 120, seed
        )
    results["beam_width_sweep"] = w_sweep

    return results
