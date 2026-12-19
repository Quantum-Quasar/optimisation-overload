"""Unit and invariant tests for verifiable-process-reward-pruning."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from policies import (  # noqa: E402
    run_best_of_n,
    run_hybsym_mcts,
    run_hybsym_stepprune,
    run_neural_prm_beam,
    run_sync_symbolic_step,
)
from search_model import (  # noqa: E402
    ComputeConfig,
    ProblemConfig,
    StepNode,
    expand_node,
    symbolic_verify_node,
)
from simulator import evaluate_method, run_benchmark_suite  # noqa: E402


def test_sound_verifier_zero_false_negatives() -> None:
    rng = np.random.default_rng(42)
    p_cfg = ProblemConfig(p_step_valid=0.5, prm_sigma=0.6, ood_hack_rate=0.4)
    root = StepNode(depth=0, is_valid=True, is_hack_trap=False, prm_score=1.0, cum_prm_score=0.0)
    children = expand_node(root, 200, p_cfg, rng)
    for ch in children:
        passed = symbolic_verify_node(ch)
        if ch.is_valid:
            assert passed is True
        else:
            assert passed is False


def test_theoretical_latency_wall_formula() -> None:
    c_cfg = ComputeConfig(depth=8, t_gen_ms=12.0, t_sym_ms=60.0)
    tv_star = c_cfg.theoretical_latency_wall_ms(survival_rate=0.45, remaining_steps=4.0)
    assert abs(tv_star - (0.55 * 4.0 * 12.0)) < 1e-9
    assert c_cfg.batched_sym_ms(16, async_overlap=True) < c_cfg.batched_sym_ms(16, async_overlap=False)


def test_hybsym_beats_prm_ood_and_sync_latency() -> None:
    c_cfg = ComputeConfig(depth=8, t_sym_ms=60.0)
    p_ood = ProblemConfig(p_step_valid=0.45, prm_sigma=0.50, ood_hack_rate=0.35, ood_hack_bias=0.70)

    prm = evaluate_method("prm", lambda r: run_neural_prm_beam(4, 4, c_cfg, p_ood, r), 60, seed=42)
    sync = evaluate_method("sync", lambda r: run_sync_symbolic_step(4, 4, c_cfg, p_ood, r), 60, seed=42)
    hyb = evaluate_method("hyb", lambda r: run_hybsym_stepprune(4, 4, 2, c_cfg, p_ood, r), 60, seed=42)
    bon = evaluate_method("bon", lambda r: run_best_of_n(32, c_cfg, p_ood, r), 60, seed=42)

    assert hyb.total_sym_fn == 0
    assert sync.total_sym_fn == 0
    assert hyb.pass_at_1 > 0.80
    assert prm.pass_at_1 < 0.05
    assert bon.pass_at_1 < 0.15
    assert sync.mean_latency_ms / hyb.mean_latency_ms > 20.0


def test_hybsym_mcts_sound_and_flop_efficient() -> None:
    c_cfg = ComputeConfig(depth=8, t_sym_ms=60.0)
    p_id = ProblemConfig(p_step_valid=0.45, prm_sigma=0.20, ood_hack_rate=0.0)
    mcts = evaluate_method("mcts", lambda r: run_hybsym_mcts(128, 4, 2, c_cfg, p_id, r), 60, seed=42)
    bon = evaluate_method("bon", lambda r: run_best_of_n(32, c_cfg, p_id, r), 60, seed=42)
    assert mcts.total_sym_fn == 0
    assert mcts.pass_at_1 > 0.70
    assert mcts.flops_per_solved < bon.flops_per_solved / 30.0


def test_graveyard_w1_pruning_cliff() -> None:
    c_cfg = ComputeConfig(depth=8, t_sym_ms=60.0)
    p_ood = ProblemConfig(p_step_valid=0.45, prm_sigma=0.50, ood_hack_rate=0.35, ood_hack_bias=0.70)
    w1 = evaluate_method("w1", lambda r: run_hybsym_stepprune(1, 4, 2, c_cfg, p_ood, r), 80, seed=42)
    w4 = evaluate_method("w4", lambda r: run_hybsym_stepprune(4, 4, 2, c_cfg, p_ood, r), 80, seed=42)
    assert w4.pass_at_1 - w1.pass_at_1 > 0.50


def test_benchmark_suite_deterministic() -> None:
    r1 = run_benchmark_suite(seed=42)
    r2 = run_benchmark_suite(seed=42)
    assert r1.keys() == r2.keys()
    for k in r1:
        for m in r1[k]:
            assert r1[k][m] == r2[k][m]
