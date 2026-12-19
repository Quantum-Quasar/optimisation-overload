"""Deterministic benchmark suite for `async-rlvr-importance-clip`.

Runs:
  1. Main staleness sweep: tau in {1, 2, 4, 6, 8} across all 5 methods
  2. CoT length variance sweep: Pareto alpha in {1.35, 1.65, 2.20, 3.50} at tau=6
  3. Reward-model noise sweep: flip rate eta in {0.00, 0.05, 0.15, 0.25} at tau=6
  4. Speculative draft-model sync cadence sweep: k in {1, 2, 4, 8, 16, 32}
  5. Over-clipping ablation: eps_hi in {0.02, 0.05, 0.12, 0.20, 0.28}
"""

from __future__ import annotations

from typing import Any, Dict, List

from simulator import METHODS, SimResult, SimScenario, run_simulation
from theory import (
    clipped_is_popoviciu_bound,
    speculative_speedup_factor,
    unclipped_is_variance,
)


def run_staleness_sweep(taus: List[int] | None = None) -> Dict[int, Dict[str, SimResult]]:
    if taus is None:
        taus = [1, 2, 4, 6, 8]
    out: Dict[int, Dict[str, SimResult]] = {}
    for tau in taus:
        scen = SimScenario(name=f"tau_{tau}", tau=tau, cot_pareto_alpha=1.65, reward_noise_eta=0.0)
        out[tau] = {m: run_simulation(m, scen) for m in METHODS}
    return out


def run_cot_variance_sweep(alphas: List[float] | None = None) -> Dict[float, Dict[str, SimResult]]:
    if alphas is None:
        alphas = [1.35, 1.65, 2.20, 3.50]
    out: Dict[float, Dict[str, SimResult]] = {}
    for alpha in alphas:
        scen = SimScenario(name=f"alpha_{alpha:.2f}", tau=6, cot_pareto_alpha=alpha, reward_noise_eta=0.0)
        out[alpha] = {
            m: run_simulation(m, scen)
            for m in ("sync_grpo", "staleguard_streamrl", "clipis_async_rlvr")
        }
    return out


def run_reward_noise_sweep(etas: List[float] | None = None) -> Dict[float, Dict[str, SimResult]]:
    if etas is None:
        etas = [0.00, 0.05, 0.15, 0.25]
    out: Dict[float, Dict[str, SimResult]] = {}
    for eta in etas:
        scen = SimScenario(name=f"eta_{eta:.2f}", tau=6, cot_pareto_alpha=1.65, reward_noise_eta=eta)
        out[eta] = {
            m: run_simulation(m, scen)
            for m in ("sync_grpo", "unbounded_async", "staleguard_streamrl", "clipis_async_rlvr")
        }
    return out


def run_draft_sync_sweep(intervals: List[int] | None = None) -> List[Dict[str, Any]]:
    if intervals is None:
        intervals = [1, 2, 4, 8, 16, 32]
    rows: List[Dict[str, Any]] = []
    for k in intervals:
        net_speedup, alpha_acc, sync_frac = speculative_speedup_factor(
            sync_interval=k,
            kl_per_step=0.24,
        )
        scen = SimScenario(name=f"sync_k{k}", tau=6, draft_sync_interval=k)
        res = run_simulation("clipis_async_rlvr", scen)
        rows.append(
            {
                "sync_interval": k,
                "accept_rate": alpha_acc,
                "net_rollout_speedup": net_speedup,
                "sync_overhead_frac": sync_frac,
                "mean_step_time_s": res.mean_step_time_s,
                "ttt_s": res.ttt_s,
                "final_pass_at_1": res.final_pass_at_1,
            }
        )
    return rows


def run_overclip_ablation(eps_his: List[float] | None = None) -> List[Dict[str, Any]]:
    if eps_his is None:
        eps_his = [0.02, 0.05, 0.12, 0.20, 0.28]
    rows: List[Dict[str, Any]] = []
    for ehi in eps_his:
        scen = SimScenario(name=f"ehi_{ehi:.2f}", tau=6, eps_lo=min(0.20, ehi), eps_hi=ehi)
        res = run_simulation("clipis_async_rlvr", scen)
        rows.append(
            {
                "eps_hi": ehi,
                "final_pass_at_1": res.final_pass_at_1,
                "steps_to_target": res.steps_to_target,
                "ttt_s": res.ttt_s,
                "mean_clip_frac": res.mean_clip_frac,
                "mean_is_variance": res.mean_is_variance,
            }
        )
    return rows


def run_all_benchmarks() -> Dict[str, Any]:
    return {
        "staleness": run_staleness_sweep(),
        "cot_variance": run_cot_variance_sweep(),
        "reward_noise": run_reward_noise_sweep(),
        "draft_sync": run_draft_sync_sweep(),
        "overclip": run_overclip_ablation(),
        "theory_popoviciu_bound": clipped_is_popoviciu_bound(0.80, 1.28),
        "theory_unclipped_var_tau6": unclipped_is_variance(6.0, 0.24),
    }


def _fmt_ttt(val: float | None) -> str:
    return f"{val:7.1f}s" if val is not None else "    INF "


def main() -> None:
    data = run_all_benchmarks()
    print("=== 1. Staleness Sweep (tau in {1,2,4,6,8}, alpha=1.65, eta=0.0) ===")
    print(f"{'tau':>3} | {'method':<20} | {'tau_eff':>7} | {'Pass@1':>6} | {'IS Var':>8} | {'ESS':>5} | {'Step(s)':>7} | {'TTT':>8} | {'Col?'}")
    for tau, methods in data["staleness"].items():
        for m, r in methods.items():
            print(
                f"{tau:>3} | {m:<20} | {r.mean_tau_eff:7.2f} | {r.final_pass_at_1:6.3f} | "
                f"{r.mean_is_variance:8.3f} | {r.mean_ess_norm:5.3f} | {r.mean_step_time_s:7.2f} | "
                f"{_fmt_ttt(r.ttt_s)} | {'YES' if r.collapsed else 'no'}"
            )

    print("\n=== 2. CoT Length Variance Sweep (tau=6, Pareto alpha) ===")
    for alpha, methods in data["cot_variance"].items():
        s0 = methods["sync_grpo"]
        sg = methods["staleguard_streamrl"]
        ci = methods["clipis_async_rlvr"]
        sp_vs_s0 = (s0.ttt_s / ci.ttt_s) if (s0.ttt_s and ci.ttt_s) else float("nan")
        print(
            f"alpha={alpha:.2f} | Sync={s0.final_pass_at_1:.3f} ({_fmt_ttt(s0.ttt_s).strip()}) | "
            f"StaleGuard={sg.final_pass_at_1:.3f} ({_fmt_ttt(sg.ttt_s).strip()}) | "
            f"ClipIS={ci.final_pass_at_1:.3f} ({_fmt_ttt(ci.ttt_s).strip()}) | speedup_vs_sync={sp_vs_s0:.2f}x"
        )

    print("\n=== 3. Reward-Model Noise Sweep (tau=6, flip eta) ===")
    for eta, methods in data["reward_noise"].items():
        ub = methods["unbounded_async"]
        sg = methods["staleguard_streamrl"]
        ci = methods["clipis_async_rlvr"]
        print(
            f"eta={eta:.2f} | Unbounded={ub.final_pass_at_1:.3f} | "
            f"StaleGuard={sg.final_pass_at_1:.3f} ({_fmt_ttt(sg.ttt_s).strip()}) | "
            f"ClipIS={ci.final_pass_at_1:.3f} ({_fmt_ttt(ci.ttt_s).strip()})"
        )

    print("\n=== 4. Draft-Model Sync Cadence Sweep (tau=6, k steps) ===")
    for row in data["draft_sync"]:
        print(
            f"k={row['sync_interval']:>2} | accept={row['accept_rate']:.3f} | "
            f"spec_spd={row['net_rollout_speedup']:.2f}x | sync_ovhd={row['sync_overhead_frac']:.3f} | "
            f"step={row['mean_step_time_s']:.2f}s | Pass@1={row['final_pass_at_1']:.3f}"
        )

    print("\n=== 5. Over-Clipping Ablation (tau=6, eps_hi) ===")
    for row in data["overclip"]:
        print(
            f"eps_hi={row['eps_hi']:.2f} | Pass@1={row['final_pass_at_1']:.3f} | "
            f"steps={str(row['steps_to_target']):>4} | clip={row['mean_clip_frac']:.3f} | "
            f"IS_Var={row['mean_is_variance']:.4f}"
        )

    print(
        f"\nTheory checks: Popoviciu bound [0.80,1.28] = {data['theory_popoviciu_bound']:.4f}, "
        f"Unclipped IS Var(tau=6, d=0.24) = {data['theory_unclipped_var_tau6']:.2f}"
    )


if __name__ == "__main__":
    main()
