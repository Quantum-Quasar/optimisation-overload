"""Full-stack RLVR Post-Training benchmark suite across 64x H100 and 64x B200.

Evaluates:
- S0: Colocated Sync GRPO baseline (uniform G=16, AR, AdamW, Sync PFS)
- S1: Static 50/50 StreamRL (tau<=2, AR, uniform G=16, AdamW, Sync PFS)
- S2: Composed RLVR Stack with Static 50/50 Split (StreamRL + EAGLE-3 + Adaptive-G + Muon-PE3 + Async P2P + XGrammar)
- S3: Novel `StaleGuard-StreamRL` + `VarOpt-AdaptiveG` (Elastic Ratio + Bounded Queue tau<=2 + Straggler Preemption + Exact EAGLE-3 + Dr. GRPO + Muon-PE3 + Async P2P + Async XGrammar)
- S3-SOAP: `StaleGuard-StreamRL` + `AdaFreq-SOAP-B1024` variant
- F1..F5: Destructive collisions & adversarial falsification scenarios
"""

from __future__ import annotations

import json
from typing import Dict, List

from hardware_models import (
    B200_64,
    H100_64,
    MODEL_32B,
    MODEL_70B,
    OPT_ADAFREQ_SOAP,
    OPT_ADAMW,
    OPT_MUON_PE3,
    ClusterSpec,
    ModelSpec,
)
from simulator import RLVRStackConfig, SimulationResult, run_rlvr_simulation


def build_benchmark_configs(
    cluster: ClusterSpec,
    model: ModelSpec,
    seed: int = 42,
) -> List[RLVRStackConfig]:
    """Build baseline, composed, novel, and destructive-collision stack configs."""
    return [
        # S0: Baseline Colocated Sync GRPO
        RLVRStackConfig(
            name="S0_Colocated_Sync_GRPO_Baseline",
            cluster=cluster,
            model=model,
            disaggregated=False,
            elastic_ratio=False,
            straggler_preemption=False,
            tau_max=0,
            queue_bounded=True,
            eagle_enabled=False,
            eagle_exact=True,
            grammar_mode="none",
            adaptive_g_mode="uniform",
            uniform_g=16,
            dr_grpo=False,
            dapo_clip_higher=False,
            optimizer=OPT_ADAMW,
            ckpt_mode="sync_pfs",
            seed=seed,
        ),
        # S1: Static 50/50 StreamRL (no EAGLE-3, uniform G=16, AdamW)
        RLVRStackConfig(
            name="S1_Static_50_50_StreamRL_AR",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=False,
            static_rollout_frac=0.50,
            straggler_preemption=True,
            tau_max=2,
            queue_bounded=True,
            eagle_enabled=False,
            eagle_exact=True,
            grammar_mode="none",
            adaptive_g_mode="uniform",
            uniform_g=16,
            dr_grpo=False,
            dapo_clip_higher=True,
            optimizer=OPT_ADAMW,
            ckpt_mode="sync_pfs",
            seed=seed,
        ),
        # S2: Composed RLVR Stack (Static 50/50 Split under 3x CoT growth)
        RLVRStackConfig(
            name="S2_Composed_Static_50_50_Stack",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=False,
            static_rollout_frac=0.50,
            straggler_preemption=True,
            tau_max=2,
            queue_bounded=True,
            eagle_enabled=True,
            eagle_exact=True,
            grammar_mode="async_xgrammar",
            adaptive_g_mode="varopt",
            uniform_g=16,
            dr_grpo=True,
            dapo_clip_higher=True,
            optimizer=OPT_MUON_PE3,
            ckpt_mode="async_p2p",
            seed=seed,
        ),
        # S3: Novel StaleGuard-StreamRL + VarOpt-AdaptiveG + Muon-PE3
        RLVRStackConfig(
            name="S3_StaleGuard_StreamRL_MuonPE3",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            straggler_preemption=True,
            tau_max=2,
            queue_bounded=True,
            eagle_enabled=True,
            eagle_exact=True,
            grammar_mode="async_xgrammar",
            adaptive_g_mode="varopt",
            uniform_g=16,
            dr_grpo=True,
            dapo_clip_higher=True,
            optimizer=OPT_MUON_PE3,
            ckpt_mode="async_p2p",
            seed=seed,
        ),
        # S3-SOAP: StaleGuard-StreamRL + AdaFreq-SOAP-B1024
        RLVRStackConfig(
            name="S3b_StaleGuard_StreamRL_AdaFreqSOAP",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            straggler_preemption=True,
            tau_max=2,
            queue_bounded=True,
            eagle_enabled=True,
            eagle_exact=True,
            grammar_mode="async_xgrammar",
            adaptive_g_mode="varopt",
            uniform_g=16,
            dr_grpo=True,
            dapo_clip_higher=True,
            optimizer=OPT_ADAFREQ_SOAP,
            ckpt_mode="async_p2p",
            seed=seed,
        ),
        # F2: Destructive Collision — Unbounded Async Staleness (tau=6)
        RLVRStackConfig(
            name="F2_Unbounded_Async_Staleness_Tau6",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            straggler_preemption=True,
            tau_max=6,
            queue_bounded=False,
            eagle_enabled=True,
            eagle_exact=True,
            grammar_mode="async_xgrammar",
            adaptive_g_mode="varopt",
            uniform_g=16,
            dr_grpo=True,
            dapo_clip_higher=False,
            optimizer=OPT_MUON_PE3,
            ckpt_mode="async_p2p",
            seed=seed,
        ),
        # F3: Destructive Collision — Lossy/Unverified SpecDec (TVD > 0)
        RLVRStackConfig(
            name="F3_Lossy_Unverified_SpecDec",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=True,
            straggler_preemption=True,
            tau_max=2,
            queue_bounded=True,
            eagle_enabled=True,
            eagle_exact=False,
            eagle_alpha=0.72,
            grammar_mode="async_xgrammar",
            adaptive_g_mode="varopt",
            uniform_g=16,
            dr_grpo=True,
            dapo_clip_higher=True,
            optimizer=OPT_MUON_PE3,
            ckpt_mode="async_p2p",
            seed=seed,
        ),
        # F4: Destructive Collision — Static 50/50 Split w/o Preemption under 3x CoT Growth
        RLVRStackConfig(
            name="F4_Static_50_50_NoPreempt_3xGrowth",
            cluster=cluster,
            model=model,
            disaggregated=True,
            elastic_ratio=False,
            static_rollout_frac=0.50,
            straggler_preemption=False,
            tau_max=2,
            queue_bounded=True,
            eagle_enabled=True,
            eagle_exact=True,
            grammar_mode="async_xgrammar",
            adaptive_g_mode="uniform",
            uniform_g=16,
            dr_grpo=False,
            dapo_clip_higher=True,
            optimizer=OPT_MUON_PE3,
            ckpt_mode="async_p2p",
            seed=seed,
        ),
    ]


def run_all_benchmarks(seed: int = 42) -> Dict[str, List[SimulationResult]]:
    """Run full benchmark suite across (64x H100, 64x B200) x (70B, 32B)."""
    regimes = [
        ("H100_70B", H100_64, MODEL_70B),
        ("B200_70B", B200_64, MODEL_70B),
        ("H100_32B", H100_64, MODEL_32B),
        ("B200_32B", B200_64, MODEL_32B),
    ]
    out: Dict[str, List[SimulationResult]] = {}
    for key, cluster, model in regimes:
        configs = build_benchmark_configs(cluster, model, seed=seed)
        out[key] = [run_rlvr_simulation(c) for c in configs]
    return out


def format_table(regime: str, results: List[SimulationResult]) -> str:
    base = results[0]
    lines = [
        f"\n=== Regime: {regime} ({base.cluster_name}, {base.model_name}) ===",
        f"{'Config':<38} | {'Util%':>6} | {'R/T%':>11} | {'Tau':>4} | {'ISVar':>6} | {'ETTR%':>6} | {'Pass@1':>6} | {'TTT(h)':>7} | {'Spdup':>6} | {'Status'}",
        "-" * 124,
    ]
    for r in results:
        ttt_str = f"{r.time_to_target_h:7.2f}" if r.reached_target else "    INF"
        if r.reached_target and base.reached_target:
            spdup = f"{base.time_to_target_h / r.time_to_target_h:5.2f}x"
        else:
            spdup = "  FAIL"
        status = "COLLAPSED" if r.collapsed else ("OK" if r.reached_target else "SLOW")
        rt_str = f"{100*r.mean_rollout_util:4.1f}/{100*r.mean_trainer_util:4.1f}"
        lines.append(
            f"{r.config_name:<38} | {100*r.mean_cluster_util:5.1f}% | {rt_str:>11} | "
            f"{r.mean_effective_tau:4.2f} | {r.mean_is_variance:6.2f} | {100*r.ettr:5.2f}% | "
            f"{100*r.final_pass1:5.1f}% | {ttt_str} | {spdup:>6} | {status}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    all_res = run_all_benchmarks(seed=42)
    for regime, res_list in all_res.items():
        print(format_table(regime, res_list))
