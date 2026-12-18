"""Comprehensive Benchmark Suite for `async-rlvr-beyond-tau2` (Frontier #9).

Runs:
1. Full 4-regime 64-GPU RLVR matrix (H100/B200 x 70B/32B) comparing:
   - Sync GRPO (tau=0)
   - StaleGuard-StreamRL (tau<=2)
   - Novel `VTrace-KLTrust + CoEvolve-EAGLE3` at tau=4, tau=6, tau=8
   - Dead End D1: Raw Unclipped Async (tau=6)
   - Dead End D2: Naive Sequence Hard Truncation (tau=6)
   - Dead End D3: Frozen-Draft EAGLE-3 (tau=6)
   - Dead End D4: Lossy Unverified Draft (TVD>0, tau=6)
2. Staleness Sweep on 64x H100 Llama-3-70B across tau in {0, 2, 4, 6, 8, 12, 16}
   to characterize both the unlocked tau in {4, 6, 8} regime and our `breaks_at`
   boundary at tau >= 12-16.
3. Token-level Monte-Carlo IS / ESS / Kantorovich Lower Bound audit across tau.
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

from algorithms import (
    evaluate_is_estimators_monte_carlo,
    exact_rejection_sampling_marginal,
    kantorovich_ess_lower_bound,
    lossy_unverified_draft_tvd,
)
from cluster_sim import (
    B200_64,
    H100_64,
    MODEL_32B,
    MODEL_70B,
    AsyncRLVRConfig,
    ClusterSpec,
    ModelSpec,
    RunSummary,
    run_async_rlvr_simulation,
)


def build_regime_configs(cluster: ClusterSpec, model: ModelSpec) -> List[AsyncRLVRConfig]:
    return [
        AsyncRLVRConfig(
            name="B0: Sync-GRPO (tau=0)",
            cluster=cluster,
            model=model,
            disaggregated=False,
            elastic_ratio=False,
            target_tau=0,
            is_mode="sync",
            draft_mode="disabled",
            varopt_g=False,
            optimizer_speedup=1.00,
        ),
        AsyncRLVRConfig(
            name="B1: StaleGuard-StreamRL (tau<=2, CoEvolve)",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            target_tau=2,
            is_mode="staleguard_dapo",
            draft_mode="coevolve_exact",
            varopt_g=True,
            optimizer_speedup=1.78,
        ),
        AsyncRLVRConfig(
            name="N1: VTrace-KLTrust + CoEvolve-EAGLE3 (tau=4)",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            target_tau=4,
            is_mode="vtrace_kltrust",
            draft_mode="coevolve_exact",
            varopt_g=True,
            optimizer_speedup=1.78,
        ),
        AsyncRLVRConfig(
            name="N2: VTrace-KLTrust + CoEvolve-EAGLE3 (tau=6)",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            target_tau=6,
            is_mode="vtrace_kltrust",
            draft_mode="coevolve_exact",
            varopt_g=True,
            optimizer_speedup=1.78,
        ),
        AsyncRLVRConfig(
            name="N3: VTrace-KLTrust + CoEvolve-EAGLE3 (tau=8)",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            target_tau=8,
            is_mode="vtrace_kltrust",
            draft_mode="coevolve_exact",
            varopt_g=True,
            optimizer_speedup=1.78,
        ),
        AsyncRLVRConfig(
            name="D1: Raw Unclipped Async (tau=6)",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            target_tau=6,
            is_mode="raw_unclipped",
            draft_mode="coevolve_exact",
            varopt_g=True,
            optimizer_speedup=1.78,
        ),
        AsyncRLVRConfig(
            name="D2: Naive Seq Hard Truncation (tau=6)",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            target_tau=6,
            is_mode="naive_seq_trunc",
            draft_mode="coevolve_exact",
            varopt_g=True,
            optimizer_speedup=1.78,
        ),
        AsyncRLVRConfig(
            name="D3: Frozen-Draft EAGLE-3 (tau=6)",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            target_tau=6,
            is_mode="vtrace_kltrust",
            draft_mode="frozen_exact",
            varopt_g=True,
            optimizer_speedup=1.78,
        ),
        AsyncRLVRConfig(
            name="D4: Lossy Unverified Draft (TVD>0, tau=6)",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            target_tau=6,
            is_mode="vtrace_kltrust",
            draft_mode="lossy_unverified",
            varopt_g=True,
            optimizer_speedup=1.78,
        ),
    ]


def run_all_benchmarks() -> Dict[str, object]:
    regimes = [
        ("h100_70b", H100_64, MODEL_70B),
        ("b200_70b", B200_64, MODEL_70B),
        ("h100_32b", H100_64, MODEL_32B),
        ("b200_32b", B200_64, MODEL_32B),
    ]

    regime_results: Dict[str, List[RunSummary]] = {}
    for key, cluster, model in regimes:
        cfgs = build_regime_configs(cluster, model)
        regime_results[key] = [run_async_rlvr_simulation(c) for c in cfgs]

    # Staleness sweep on H100 70B (probing tau in {4, 6, 8} and breaks_at tau in {12, 16})
    tau_sweep: Dict[int, RunSummary] = {}
    for tau in [2, 4, 6, 8, 12, 16]:
        cfg = AsyncRLVRConfig(
            name=f"VTrace-KLTrust + CoEvolve (tau={tau})",
            cluster=H100_64,
            model=MODEL_70B,
            target_tau=tau,
            is_mode="vtrace_kltrust",
            draft_mode="coevolve_exact",
        )
        tau_sweep[tau] = run_async_rlvr_simulation(cfg)

    # Monte-Carlo token-level IS audit at tau in {2, 4, 6, 8}
    mc_audit = {
        tau: evaluate_is_estimators_monte_carlo(tau=float(tau), kl_per_step=0.24, seq_len=4096, seed=42)
        for tau in [2, 4, 6, 8]
    }

    # Exact rejection sampling FP64 TVD audit across 100 random vocab distributions
    rng = np.random.default_rng(123)
    max_exact_tvd = 0.0
    mean_lossy_tvd = 0.0
    for _ in range(100):
        logits_p = rng.normal(0.0, 2.0, size=256)
        logits_q = logits_p + rng.normal(0.0, 0.55, size=256)
        p = np.exp(logits_p - np.max(logits_p))
        q = np.exp(logits_q - np.max(logits_q))
        _, tvd_exact, _ = exact_rejection_sampling_marginal(p, q)
        max_exact_tvd = max(max_exact_tvd, tvd_exact)
        mean_lossy_tvd += lossy_unverified_draft_tvd(p, q)
    mean_lossy_tvd /= 100.0

    return {
        "regimes": regime_results,
        "tau_sweep_h100_70b": tau_sweep,
        "mc_audit": mc_audit,
        "max_exact_specdec_tvd": max_exact_tvd,
        "mean_lossy_specdec_tvd": mean_lossy_tvd,
        "kantorovich_floor": kantorovich_ess_lower_bound(0.45, 1.35),
    }


def print_summary_tables(data: Dict[str, object]) -> None:
    print("=" * 112)
    print("FRONTIER #9: ASYNC RLVR BEYOND tau <= 2 (`VTrace-KLTrust-RLVR` + `CoEvolve-EAGLE3`)")
    print("=" * 112)

    for key, runs in data["regimes"].items():
        sync_ttt = runs[0].time_to_target_h
        sg_ttt = runs[1].time_to_target_h
        print(f"\n--- Regime: {key.upper()} ({runs[0].cluster_name} | {runs[0].model_name}) ---")
        print(
            f"{'Pathway':<44} | {'tau':>4} | {'Pass@1':>6} | {'IS Var':>6} | {'ESS%':>5} | "
            f"{'Kept%':>5} | {'a_end':>5} | {'Util%':>5} | {'TTT(h)':>6} | {'vs Sync':>7} | {'vs SG2':>6}"
        )
        print("-" * 112)
        for r in runs:
            ttt_s = f"{r.time_to_target_h:6.3f}" if r.reached_target else "   INF"
            sp_sync = f"{sync_ttt / r.time_to_target_h:6.2f}x" if r.reached_target else "  FAIL"
            sp_sg = f"{sg_ttt / r.time_to_target_h:5.2f}x" if r.reached_target else "  FAIL"
            print(
                f"{r.config_name:<44} | {r.mean_effective_tau:4.2f} | {r.final_pass1*100:5.1f}% | "
                f"{r.mean_is_variance:6.2f} | {r.mean_ess_frac*100:4.1f}% | {r.mean_kept_traj_frac*100:4.1f}% | "
                f"{r.final_alpha:5.2f} | {r.mean_cluster_util*100:4.1f}% | {ttt_s} | {sp_sync:>7} | {sp_sg:>6}"
            )

    print("\n--- H100 70B Staleness Sweep (VTrace-KLTrust + CoEvolve-EAGLE3: tau = 2..16) ---")
    for tau, r in data["tau_sweep_h100_70b"].items():
        ttt_s = f"{r.time_to_target_h:.3f}h" if r.reached_target else "INF (stalled)"
        print(
            f"  tau={tau:2d} (eff={r.mean_effective_tau:5.2f}): Pass@1={r.final_pass1*100:5.1f}%, "
            f"Steps={r.steps_to_target:3d}, IS_Var={r.mean_is_variance:4.2f}, "
            f"ESS={r.mean_ess_frac*100:4.1f}%, alpha_end={r.final_alpha:.2f}, "
            f"Util={r.mean_cluster_util*100:4.1f}%, TTT={ttt_s}"
        )

    print("\n--- Monte-Carlo Token-Level IS Audit (L=4096, N=2000, Kantorovich Floor=75.0%) ---")
    for tau, res in data["mc_audit"].items():
        r_raw = res["raw_unclipped_is"]
        r_tr = res["naive_seq_hard_truncation"]
        r_vt = res["vtrace_kltrust_rlvr"]
        print(
            f"  tau={tau}: Raw(Var={r_raw.is_variance:6.2f}, ESS={r_raw.ess_fraction*100:4.1f}%) | "
            f"SeqTrunc(Kept={r_tr.kept_trajectory_fraction*100:4.1f}%, ESS={r_tr.ess_fraction*100:4.1f}%) | "
            f"VTrace-KLTrust(Var={r_vt.is_variance:5.3f}, ESS={r_vt.ess_fraction*100:4.1f}%, Kept={r_vt.kept_trajectory_fraction*100:5.1f}%)"
        )

    print(
        f"\nExact Rejection Sampling FP64 Max TVD: {data['max_exact_specdec_tvd']:.2e} "
        f"(Lossy unverified mean TVD: {data['mean_lossy_specdec_tvd']:.3f})"
    )


if __name__ == "__main__":
    results = run_all_benchmarks()
    print_summary_tables(results)
