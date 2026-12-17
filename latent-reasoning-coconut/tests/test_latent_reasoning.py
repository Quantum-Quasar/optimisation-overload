"""Deterministic pytest suite for `latent-reasoning-coconut/`."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from benchmarks_data import (
    generate_modular_chain_dataset,
    generate_prosqa_dag_dataset,
    verify_dag_reachability,
)
from experiments import (
    run_gradient_check,
    run_modular_carry_experiment,
    run_prosqa_dag_experiment,
    run_roofline_experiment,
    run_stability_experiment,
)
from models import superposition_capacity_experiment
from roofline import H100_SXM5, MODEL_SPECS, compare_end_to_end_reasoning, step_latency_ms


def test_prosqa_dag_ground_truth_reachability() -> None:
    dags = generate_prosqa_dag_dataset(num_samples=50, num_nodes=16, depth=4, branching=3, seed=7)
    for inst in dags:
        assert verify_dag_reachability(inst.adj, inst.source, inst.target_pos, inst.depth)
        assert not verify_dag_reachability(inst.adj, inst.source, inst.target_neg, inst.depth)
        assert inst.candidates[inst.label] == inst.target_pos
        assert len(inst.true_path) == inst.depth + 1
        assert len(inst.distractor_paths) == inst.branching - 1


def test_modular_chain_bijectivity_and_exactness() -> None:
    ds = generate_modular_chain_dataset(num_samples=40, modulus=16, horizon=8, seed=11)
    for inst in ds:
        x = inst.x0
        for t in range(inst.horizon):
            assert np.gcd(int(inst.a_seq[t]), inst.modulus) == 1
            x = (int(inst.a_seq[t]) * x + int(inst.b_seq[t])) % inst.modulus
            assert x == int(inst.states[t + 1])


def test_bptt_analytical_gradient_parity() -> None:
    max_rel_err = run_gradient_check()
    assert max_rel_err < 1e-8


def test_prosqa_curriculum_beats_greedy_and_direct_scratch() -> None:
    dag = run_prosqa_dag_experiment()
    assert dag["coconut_curriculum"]["accuracy"] == 1.0
    assert dag["coconut_direct_scratch"]["accuracy"] < 0.60
    assert dag["explicit_cot_greedy"]["accuracy"] <= 0.65
    assert dag["explicit_cot_dfs_backtracking"]["accuracy"] == 1.0
    assert dag["step_compression_vs_backtracking"] > 2.0
    assert dag["lm_head_reduction_vs_backtracking"] > 8.0


def test_superposition_capacity_jl_scaling() -> None:
    sup = superposition_capacity_experiment(
        dims=(16, 32, 64, 128), frontier_sizes=(4, 16, 32), trials=300, seed=7
    )
    assert sup["d=128"]["k=16"] > 0.95
    assert sup["d=16"]["k=32"] < 0.72
    assert sup["d=128"]["k=32"] > sup["d=64"]["k=32"] > sup["d=16"]["k=32"]


def test_rollout_stability_collapse_vs_residual_anchoring() -> None:
    stab = run_stability_experiment()
    # Unnormalized explodes in norm and collapses to rank ~1 by K=32
    assert stab["unnormalized"]["K=32"]["norm_ratio"] > 15.0
    assert stab["unnormalized"]["K=32"]["lyapunov_exp"] > 0.05
    assert stab["unnormalized"]["K=32"]["effective_rank"] < 1.5

    # RMSNorm alone bounds norm to 1.0, yet still suffers rank collapse
    assert stab["rmsnorm_only"]["K=32"]["norm_ratio"] == 1.0
    assert stab["rmsnorm_only"]["K=32"]["effective_rank"] < 2.0
    assert stab["rmsnorm_only"]["K=32"]["mean_abs_cosine"] > 0.95

    # RMSNorm + residual anchoring preserves norm AND high effective rank
    assert stab["rmsnorm_residual_anchored"]["K=32"]["norm_ratio"] == 1.0
    assert stab["rmsnorm_residual_anchored"]["K=32"]["effective_rank"] > 48.0
    assert stab["rmsnorm_residual_anchored"]["K=32"]["mean_abs_cosine"] < 0.15


def test_modular_carry_chain_discrete_error_correction_and_hybrid_anchoring() -> None:
    mc = run_modular_carry_experiment()
    for k in (1, 2, 4, 8, 16, 32):
        assert mc[f"K={k}"]["explicit_cot_p1"]["accuracy"] == 1.0
        assert mc[f"K={k}"]["hybrid_anchor_p2"]["accuracy"] == 1.0
    # Pure continuous latent collapses at long horizons
    assert mc["K=8"]["pure_latent"]["accuracy"] < 0.65
    assert mc["K=16"]["pure_latent"]["accuracy"] < 0.25
    assert mc["K=32"]["pure_latent"]["accuracy"] < 0.15
    # Hybrid p=2 saves 50% of LM-head projections while keeping 100% accuracy
    assert mc["K=32"]["hybrid_anchor_p2"]["lm_head_savings_pct"] == 50.0


def test_roofline_lm_head_and_eagle3_crossover() -> None:
    rf = run_roofline_experiment()
    # Smaller models benefit much more per-step from LM-head elimination (esp. FP8)
    fp8 = {r["model"]: r for r in rf["per_step_scales_b1_fp8"]}
    assert fp8["Llama-3-1B"]["per_step_speedup"] > 1.70
    assert fp8["Llama-3-8B"]["per_step_speedup"] > 1.15
    assert fp8["Llama-3-70B"]["per_step_speedup"] < 1.06

    # Exact crossover formula identity check: at R = R*, end_to_end_speedup == 1.0
    spec = MODEL_SPECS["Llama-3-8B"]
    t_cot = step_latency_ms(spec, H100_SXM5, 1, 1024, True, "bf16")["total_ms"]
    t_lat = step_latency_ms(spec, H100_SXM5, 1, 1024, False, "bf16")["total_ms"]
    K = 8
    eagle = 4.0
    r_star = eagle * (t_lat / t_cot + 1.0 / K)
    cmp = compare_end_to_end_reasoning(
        spec, H100_SXM5, batch_size=1, prompt_len=1024,
        cot_tokens=int(round(r_star * K)), latent_steps=K, dtype="bf16", eagle3_speedup=eagle
    )
    assert abs(cmp["end_to_end_speedup"] - 1.0) < 0.05

    # Low compression R=3 regresses below CoT + EAGLE-3
    assert rf["e2e_8b_bf16_short_R3_vs_eagle3_4x"]["end_to_end_speedup"] < 0.75
    assert rf["e2e_70b_fp8_short_R3_vs_eagle3_5x"]["end_to_end_speedup"] < 0.60
