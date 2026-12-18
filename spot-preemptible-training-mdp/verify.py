#!/usr/bin/env python3
"""Deterministic verification suite for `spot-preemptible-training-mdp`.

Checks:
  1. Pure Lean 4.36.0 core proofs (`proofs.lean`: 0 sorry, 0 custom axioms).
  2. Bellman MDP exactness (`max_bellman_residual < 1e-9`) & monotonicity.
  3. 30s-notice Async Cross-AZ Peer-Drain vs. Sync PFS & Single-AZ fan-in physics.
  4. Analytical Elastic vs. Static survival & Multi-AZ variance reduction parity.
  5. `MultiAZ-CorrSpread` Pareto optimization & cross-AZ buddy-ring bijection.
  6. 12-seed discrete-event Monte Carlo benchmark (Novel stack vs Pure-OD, Heuristic, & 4 Dead Ends).
  7. Spot discount sweep (60%-75%) verifying 2.2x-3.6x $/useful-FLOP dominance.

Zero fragile wall-clock assertions. Deterministic seeds. Exits 0 on PASS.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from eviction_models import (
    ClusterConfig,
    EvictionWaveParams,
    async_peer_drain_time_s,
    multi_az_capacity_variance,
    multi_az_variance_reduction_ratio,
    static_vs_elastic_survival_prob,
    sync_pfs_checkpoint_time_s,
)
from mdp_solver import optimize_multi_az_corr_spread, solve_correlated_spot_mdp
from simulator import run_benchmark_suite


def check_lean_proofs() -> None:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")
    # Strip comments before checking for sorry / axiom
    stripped = re.sub(r"/-.*?-/", "", text, flags=re.S)
    stripped = re.sub(r"--.*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped), "proofs.lean contains sorry!"
    assert not re.search(r"\baxiom\b", stripped), "proofs.lean contains custom axiom!"
    assert "import Mathlib" not in stripped, "proofs.lean must not import Mathlib!"

    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    assert lean_bin is not None, "lean binary not found on PATH or /usr/bin/lean"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] Gate 1: Lean 4.36.0 core proofs verified (0 sorry, 0 custom axioms).")


def check_analytical_and_mdp() -> None:
    cfg = ClusterConfig()
    params = EvictionWaveParams()

    # Gate 2: Bellman DP exactness & monotonicity
    maz = optimize_multi_az_corr_spread(cfg, params)
    pol = solve_correlated_spot_mdp(cfg, params, n_azs_override=maz.optimal_n_azs)
    assert pol.max_bellman_residual < 1e-9, f"Bellman residual too high: {pol.max_bellman_residual}"
    # Value function must be non-decreasing in remaining work w
    v_slice = pol.value_table[pol.n_time_steps, :, 0, -1]
    assert np.all(np.diff(v_slice) >= -1e-9), "Bellman value table not monotone in remaining work"
    # Higher Hawkes regime must tighten periodic checkpoint cadence
    assert pol.ckpt_interval_by_regime_s[2] < pol.ckpt_interval_by_regime_s[1] < pol.ckpt_interval_by_regime_s[0]
    print(
        f"[PASS] Gate 2: Bellman MDP exact (max_residual={pol.max_bellman_residual:.2e}, "
        f"monotone V(w), adaptive ckpt={pol.ckpt_interval_by_regime_s})."
    )

    # Gate 3: 30s-notice drain vs Sync PFS & Single-AZ fan-in
    t_async_4az = async_peer_drain_time_s(cfg, cross_az=True, n_evicting=13, n_surviving=51)
    t_async_1az = async_peer_drain_time_s(cfg, cross_az=False, n_evicting=51, n_surviving=13)
    t_pfs_8 = sync_pfs_checkpoint_time_s(8, cfg)
    t_pfs_16 = sync_pfs_checkpoint_time_s(16, cfg)
    t_pfs_51 = sync_pfs_checkpoint_time_s(51, cfg)
    assert t_async_4az < cfg.notice_window_s, f"Async peer-drain exceeded 30s: {t_async_4az}"
    assert t_async_1az > cfg.notice_window_s, f"Single-AZ 80% wave should saturate fan-in >30s: {t_async_1az}"
    assert t_pfs_8 > cfg.notice_window_s and t_pfs_16 > cfg.notice_window_s and t_pfs_51 > cfg.notice_window_s
    print(
        f"[PASS] Gate 3: 30s-notice physics verified "
        f"(Async Multi-AZ={t_async_4az:.2f}s < 30s; Single-AZ fan-in={t_async_1az:.2f}s > 30s; "
        f"Sync PFS 8/16/51 nodes={t_pfs_8:.1f}s/{t_pfs_16:.1f}s/{t_pfs_51:.1f}s >> 30s)."
    )

    # Gate 4: Elastic vs Static survival & Multi-AZ variance reduction
    p_st, p_el = static_vs_elastic_survival_prob(cfg.n_nodes, 0.98, cfg.n_min_nodes)
    assert p_st < 0.30 and p_el > 0.99999, f"Unexpected survival probs: {p_st}, {p_el}"
    var_1az = multi_az_capacity_variance(np.array([1.0]), 0.16, params.cross_az_corr)
    var_4az = multi_az_capacity_variance(np.full(4, 0.25), 0.16, params.cross_az_corr)
    ratio_emp = var_1az / var_4az
    ratio_exact = multi_az_variance_reduction_ratio(4, params.cross_az_corr)
    assert abs(ratio_emp - ratio_exact) < 1e-12, f"Variance ratio mismatch: {ratio_emp} vs {ratio_exact}"
    assert ratio_exact > 3.47
    print(
        f"[PASS] Gate 4: Analytical survival (static={p_st:.4f} vs elastic={p_el:.6f}) & "
        f"4-AZ variance reduction ({ratio_exact:.2f}x, parity err <1e-12)."
    )

    # Gate 5: MultiAZ-CorrSpread Pareto optimality & cross-AZ buddy-ring bijection
    assert 2 <= maz.optimal_n_azs <= 4, f"Expected multi-AZ optimum in [2,4], got {maz.optimal_n_azs}"
    assert len(maz.buddy_ring) == cfg.n_nodes
    assert len(set(maz.buddy_ring.values())) == cfg.n_nodes, "Buddy ring must be a bijection"
    for node_id, buddy_id in maz.buddy_ring.items():
        assert (node_id % maz.optimal_n_azs) != (buddy_id % maz.optimal_n_azs), "Buddy must be in distinct AZ"
    print(
        f"[PASS] Gate 5: MultiAZ-CorrSpread M*={maz.optimal_n_azs} "
        f"(var_red={maz.variance_reduction_vs_single_az:.2f}x, comm={maz.comm_overhead_frac*100:.2f}%, "
        f"cross-AZ buddy-ring bijection verified)."
    )


def check_monte_carlo_benchmarks() -> None:
    cfg = ClusterConfig()
    params = EvictionWaveParams()
    res = run_benchmark_suite(cfg, params, n_seeds=12, base_seed=20261218)

    od = res["pure_ondemand"]
    mdp = res["correlated_spot_mdp_elastic"]
    heur = res["heuristic_threshold_spot"]
    yd = res["dead_end_young_daly_poisson"]
    stat = res["dead_end_static_fixed_rank"]
    pfs = res["dead_end_sync_pfs_30s_notice"]
    saz = res["dead_end_single_az_spot"]

    # Novel stack dominance
    speedup_cost_vs_od = od["mean_cost_per_useful_gpu_hr"] / mdp["mean_cost_per_useful_gpu_hr"]
    assert speedup_cost_vs_od > 2.95, f"Expected ~3x cost dominance vs OD, got {speedup_cost_vs_od:.2f}x"
    assert mdp["deadline_met_pct"] == 100.0, f"MDP missed deadline: {mdp['deadline_met_pct']}%"
    assert mdp["mean_goodput_pct"] >= 93.0, f"MDP goodput too low: {mdp['mean_goodput_pct']:.1f}%"
    assert mdp["mean_drain_success_pct"] >= 99.5 and mdp["mean_sigkill_corrupt"] < 0.5
    assert mdp["mean_cost_per_useful_gpu_hr"] < heur["mean_cost_per_useful_gpu_hr"], (
        f"MDP+MultiAZ ({mdp['mean_cost_per_useful_gpu_hr']:.3f}) should beat Heuristic ({heur['mean_cost_per_useful_gpu_hr']:.3f})"
    )

    # Dead End 1: Young-Daly Poisson fails under correlated Hawkes waves
    assert yd["deadline_met_pct"] == 0.0 and yd["mean_goodput_pct"] < 70.0
    assert yd["mean_rollback_node_hrs"] > 1000.0
    assert yd["mean_cost_per_useful_gpu_hr"] > 1.5 * mdp["mean_cost_per_useful_gpu_hr"]

    # Dead End 2: Static fixed-rank loses >50% of progress
    assert stat["mean_goodput_pct"] < 45.0, f"Expected >55% progress loss, got {stat['mean_goodput_pct']:.1f}%"
    assert stat["deadline_met_pct"] == 0.0
    assert stat["mean_cost_per_useful_gpu_hr"] > 2.2 * mdp["mean_cost_per_useful_gpu_hr"]

    # Dead End 3: Sync PFS exceeds 30s notice -> SIGKILLed checkpoints
    assert pfs["mean_sigkill_corrupt"] > 30.0
    assert pfs["deadline_met_pct"] == 0.0
    assert pfs["mean_cost_per_useful_gpu_hr"] > 1.2 * mdp["mean_cost_per_useful_gpu_hr"]

    # Dead End 4: Single-AZ spot suffers wave SIGKILLs & higher cost/OD fallback
    assert saz["mean_sigkill_corrupt"] > 10.0
    assert saz["mean_od_fallback_pct"] > mdp["mean_od_fallback_pct"] * 1.5
    assert saz["mean_cost_per_useful_gpu_hr"] > mdp["mean_cost_per_useful_gpu_hr"] * 1.07

    print(
        f"[PASS] Gate 6: 12-seed Monte Carlo verified:\n"
        f"       Pure-OnDemand         : ${od['mean_cost_per_useful_gpu_hr']:.3f}/uGPU-hr | GP={od['mean_goodput_pct']:.1f}% | DL={od['deadline_met_pct']:.0f}%\n"
        f"       CorrelatedSpot-MDP+AZ : ${mdp['mean_cost_per_useful_gpu_hr']:.3f}/uGPU-hr ({speedup_cost_vs_od:.2f}x cheaper) | GP={mdp['mean_goodput_pct']:.1f}% | DL={mdp['deadline_met_pct']:.0f}% | OD={mdp['mean_od_fallback_pct']:.1f}% | SIGKILL={mdp['mean_sigkill_corrupt']:.1f}\n"
        f"       Heuristic-Threshold   : ${heur['mean_cost_per_useful_gpu_hr']:.3f}/uGPU-hr | GP={heur['mean_goodput_pct']:.1f}% | DL={heur['deadline_met_pct']:.0f}%\n"
        f"       [FALSIFIED] YoungDaly : ${yd['mean_cost_per_useful_gpu_hr']:.3f}/uGPU-hr | GP={yd['mean_goodput_pct']:.1f}% | DL={yd['deadline_met_pct']:.0f}% | Rollback={yd['mean_rollback_node_hrs']:.0f} node-hrs\n"
        f"       [FALSIFIED] StaticRank: ${stat['mean_cost_per_useful_gpu_hr']:.3f}/uGPU-hr | GP={stat['mean_goodput_pct']:.1f}% | DL={stat['deadline_met_pct']:.0f}% | Wall={stat['mean_wall_time_hrs']:.1f}h\n"
        f"       [FALSIFIED] SyncPFS30s: ${pfs['mean_cost_per_useful_gpu_hr']:.3f}/uGPU-hr | GP={pfs['mean_goodput_pct']:.1f}% | DL={pfs['deadline_met_pct']:.0f}% | SIGKILL={pfs['mean_sigkill_corrupt']:.1f}\n"
        f"       [FALSIFIED] Single-AZ : ${saz['mean_cost_per_useful_gpu_hr']:.3f}/uGPU-hr | GP={saz['mean_goodput_pct']:.1f}% | OD={saz['mean_od_fallback_pct']:.1f}% | SIGKILL={saz['mean_sigkill_corrupt']:.1f}"
    )

    # Gate 7: Spot discount sweep (60% and 75%)
    for disc, min_ratio in [(0.60, 2.25), (0.75, 3.40)]:
        cfg_d = ClusterConfig(spot_discount=disc)
        res_d = run_benchmark_suite(cfg_d, params, n_seeds=4, base_seed=20261218)
        ratio_d = (
            res_d["pure_ondemand"]["mean_cost_per_useful_gpu_hr"]
            / res_d["correlated_spot_mdp_elastic"]["mean_cost_per_useful_gpu_hr"]
        )
        assert ratio_d > min_ratio, f"At {disc*100:.0f}% discount, expected >{min_ratio}x, got {ratio_d:.2f}x"
        assert res_d["correlated_spot_mdp_elastic"]["deadline_met_pct"] == 100.0
    print("[PASS] Gate 7: Spot discount sweep (60%-75%) confirmed 2.25x-3.40x+ cost dominance at 100% SLA.")


def main() -> None:
    check_lean_proofs()
    check_analytical_and_mdp()
    check_monte_carlo_benchmarks()
    print("\nALL 7 VERIFICATION GATES PASSED.")


if __name__ == "__main__":
    main()
