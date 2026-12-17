"""Comprehensive benchmark runner for Problem 11:
Zero-Bubble & Bidirectional Pipeline Parallelism (1F1B, Interleaved-1F1B, ZB-H1,
ZB-V, DualPipe, DualPipeV) + MoE All-to-All Overlap + Constrained Auto-Scheduling.

Executes all 4 research pathways and saves structured results to `results.json`:
  - Pathway A: Exact DAG verification & bubble/memory sweep across PP in {4,8,16}, M in {8,16,32,64}
               (both symmetric T_F=T_B=T_W=1 and asymmetric T_F=1.0, T_B=1.2, T_W=0.8).
  - Pathway B: MoE All-to-All overlap sweep (comm/comp ratio rho in [0, 1.25], intra-MB overlap,
               SM contention) + imbalanced stage times (heavy Embedding/LM-Head + MoE expert skew),
               pinpointing exact crossover regimes where DualPipe / DualPipeV win vs lose.
  - Pathway C: Automated constrained F/B/W scheduling (Exact HiGHS MILP + Critical-Path Search)
               under tight-to-loose HBM caps M_cap and imbalanced stages.
  - Pathway D: Exact Pareto frontier of (bubble_fraction, peak_activation_mem, weight_mem_multiplier)
               across all 6 handcrafted schedules + AutoSearch, identifying Pareto-optimal vs dominated.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from auto_scheduler import beam_auto_schedule, milp_auto_schedule
from schedules import (
    ALL_SCHEDULES,
    run_schedule,
    schedule_1f1b,
    schedule_zb_h1,
    schedule_zb_v,
)
from simulator import SimulationResult, make_uniform_workload


def _summarize(res: SimulationResult) -> Dict[str, Any]:
    fb_ops = sum(1 for e in res.events if e.kind in ("FB", "FBW"))
    tot_f_ops = res.config.num_microbatches * res.config.num_stages
    return {
        "schedule": res.schedule_name,
        "pp": res.config.pp,
        "M": res.config.num_microbatches,
        "V": res.config.num_chunks,
        "makespan": round(res.makespan, 4),
        "ideal_compute_time": round(res.ideal_compute_time, 4),
        "ideal_solo_time": round(res.ideal_solo_time, 4),
        "bubble_fraction": round(res.bubble_fraction, 6),
        "effective_bubble_vs_comp": round(res.effective_bubble_vs_comp, 6),
        "peak_activation_mem": round(res.peak_activation_mem, 4),
        "weight_mem_multiplier": res.weight_mem_multiplier,
        "p2p_transfers": res.p2p_transfers,
        "fb_overlap_ops": fb_ops,
        "fb_overlap_ratio": round(fb_ops / tot_f_ops, 4) if tot_f_ops > 0 else 0.0,
        "verified": res.verified,
    }


def run_pathway_a() -> Dict[str, Any]:
    """Pathway A: Exact DAG verification across PP in {4,8,16} and M in {8,16,32,64}."""
    print("\n=== PATHWAY A: Exact Dependency-Graph Pipeline Simulator ===")
    sym_rows: List[Dict[str, Any]] = []
    asym_rows: List[Dict[str, Any]] = []

    for pp in (4, 8, 16):
        for m in (8, 16, 32, 64):
            for name in ALL_SCHEDULES:
                # 1. Symmetric unit times (T_F = T_B = T_W = 1.0)
                r_sym = run_schedule(name, pp=pp, num_microbatches=m, t_f=1.0, t_b=1.0, t_w=1.0)
                assert r_sym.verified, f"Pathway A sym failed: {name} PP={pp} M={m}"
                sym_rows.append(_summarize(r_sym))

                # 2. Realistic asymmetric transformer times (T_F=1.0, T_B=1.2, T_W=0.8, p2p=0.05)
                r_asym = run_schedule(
                    name, pp=pp, num_microbatches=m, t_f=1.0, t_b=1.2, t_w=0.8, p2p_latency=0.05
                )
                assert r_asym.verified, f"Pathway A asym failed: {name} PP={pp} M={m}"
                asym_rows.append(_summarize(r_asym))

    print(f"Verified {len(sym_rows)} symmetric + {len(asym_rows)} asymmetric = {len(sym_rows)+len(asym_rows)} schedules with ZERO violations.")
    # Print compact PP=8, M=32 and PP=16, M=64 tables
    for pp_t, m_t in ((8, 32), (16, 64)):
        print(f"\nSymmetric (T_F=T_B=T_W=1.0) | PP={pp_t}, M={m_t}:")
        for row in sym_rows:
            if row["pp"] == pp_t and row["M"] == m_t:
                print(
                    f"  {row['schedule']:<22} makespan={row['makespan']:6.2f}  "
                    f"bubble={row['bubble_fraction']*100:5.2f}%  "
                    f"peak_act={row['peak_activation_mem']:5.2f}  "
                    f"wt={row['weight_mem_multiplier']:.1f}x  p2p={row['p2p_transfers']}"
                )
    return {"symmetric": sym_rows, "asymmetric": asym_rows}


def run_pathway_b() -> Dict[str, Any]:
    """Pathway B: MoE All-to-All Overlap & Imbalanced Stage Times."""
    print("\n=== PATHWAY B: MoE All-to-All Overlap & Imbalanced Stage Times ===")

    # B1: Sweep MoE All-to-All comm-to-compute ratio rho at PP=8, M=64 (and PP=8, M=32)
    # Realistic parameters: fb_contention=0.03 (3% SM/NVLink contention), intra_comm_overlap=0.10
    comm_sweep: List[Dict[str, Any]] = []
    for pp, m in ((8, 32), (8, 64), (16, 64)):
        for rho in (0.0, 0.15, 0.25, 0.50, 0.75, 1.00, 1.25):
            row_group: Dict[str, Any] = {"pp": pp, "M": m, "comm_ratio": rho, "schedules": {}}
            for name in ("1F1B", "ZB-H1", "ZB-V", "DualPipe", "DualPipeV"):
                res = run_schedule(
                    name,
                    pp=pp,
                    num_microbatches=m,
                    t_f=1.0,
                    t_b=1.0,
                    t_w=1.0,
                    t_f_comm=rho,
                    t_b_comm=rho,
                    intra_comm_overlap=0.10,
                    fb_contention=0.03,
                )
                assert res.verified
                row_group["schedules"][name] = _summarize(res)
            zbv_ms = row_group["schedules"]["ZB-V"]["makespan"]
            row_group["dualpipe_speedup_vs_zbv"] = round(
                zbv_ms / row_group["schedules"]["DualPipe"]["makespan"], 4
            )
            row_group["dualpipev_speedup_vs_zbv"] = round(
                zbv_ms / row_group["schedules"]["DualPipeV"]["makespan"], 4
            )
            comm_sweep.append(row_group)

    print("\nMoE All-to-All Comm Sweep (PP=8, M=64, intra_overlap=10%, fb_contention=3%):")
    print(f"  {'rho':>5} | {'ZB-V':>7} | {'DualPipe':>8} (vs ZB-V) | {'DualPipeV':>9} (vs ZB-V) | {'DPV FB%':>7}")
    for g in comm_sweep:
        if g["pp"] == 8 and g["M"] == 64:
            zbv = g["schedules"]["ZB-V"]["makespan"]
            dp = g["schedules"]["DualPipe"]["makespan"]
            dpv = g["schedules"]["DualPipeV"]["makespan"]
            fbp = g["schedules"]["DualPipeV"]["fb_overlap_ratio"] * 100
            print(
                f"  {g['comm_ratio']:>5.2f} | {zbv:>7.2f} | {dp:>8.2f} ({g['dualpipe_speedup_vs_zbv']:.3f}x) | "
                f"{dpv:>9.2f} ({g['dualpipev_speedup_vs_zbv']:.3f}x) | {fbp:>6.1f}%"
            )

    # B2: Imbalanced stages (heavy Embedding + LM-Head + MoE load skew)
    imbalance_scenarios = [
        ("Balanced Dense", 0.0, 0.0, 0.0, 0.0),
        ("Emb+Head +30% (Dense)", 0.0, 0.30, 0.30, 0.0),
        ("Emb+Head +60% (Dense)", 0.0, 0.60, 0.60, 0.0),
        ("MoE Skew +40% (rho=0.5)", 0.50, 0.0, 0.0, 0.40),
        ("Full Imbalance (Emb+Head+50%, Skew+40%, rho=0.75)", 0.75, 0.50, 0.50, 0.40),
    ]
    imbalance_rows: List[Dict[str, Any]] = []
    print("\nImbalanced Stage Scenarios (PP=8, M=32, intra_overlap=10%, fb_contention=3%):")
    for label, rho, emb, head, skew in imbalance_scenarios:
        entry: Dict[str, Any] = {
            "scenario": label,
            "comm_ratio": rho,
            "emb_overhead": emb,
            "head_overhead": head,
            "moe_skew": skew,
            "schedules": {},
        }
        for name in ("1F1B", "ZB-H1", "ZB-V", "DualPipe", "DualPipeV"):
            res = run_schedule(
                name,
                pp=8,
                num_microbatches=32,
                t_f=1.0,
                t_b=1.0,
                t_w=1.0,
                t_f_comm=rho,
                t_b_comm=rho,
                intra_comm_overlap=0.10,
                fb_contention=0.03,
                emb_overhead=emb,
                head_overhead=head,
                moe_skew=skew,
            )
            assert res.verified
            entry["schedules"][name] = _summarize(res)
        imbalance_rows.append(entry)
        s = entry["schedules"]
        print(
            f"  {label:<50} | ZB-H1={s['ZB-H1']['makespan']:6.1f} | "
            f"ZB-V={s['ZB-V']['makespan']:6.1f} | DP={s['DualPipe']['makespan']:6.1f} | "
            f"DPV={s['DualPipeV']['makespan']:6.1f}"
        )

    # B3: Low-M regime where DualPipe/DualPipeV cannot amortize warmup (PP=16, M=8 & M=16)
    low_m_rows: List[Dict[str, Any]] = []
    for m_small in (8, 16):
        entry = {"pp": 16, "M": m_small, "comm_ratio": 0.75, "schedules": {}}
        for name in ("1F1B", "ZB-H1", "ZB-V", "DualPipe", "DualPipeV"):
            res = run_schedule(
                name, pp=16, num_microbatches=m_small, t_f_comm=0.75, t_b_comm=0.75,
                intra_comm_overlap=0.10, fb_contention=0.03
            )
            assert res.verified
            entry["schedules"][name] = _summarize(res)
        low_m_rows.append(entry)

    return {
        "comm_sweep": comm_sweep,
        "imbalance_scenarios": imbalance_rows,
        "low_m_regime": low_m_rows,
    }


def run_pathway_c() -> Dict[str, Any]:
    """Pathway C: Automated Constrained F/B/W Scheduler (Exact MILP + Critical-Path Search)."""
    print("\n=== PATHWAY C: Automated Constrained Schedule Optimizer ===")

    # C1: Exact MILP vs AutoSearch vs ZB-H1 vs ZB-V on PP=4, M=8 and M=12
    milp_bench: List[Dict[str, Any]] = []
    for pp, m in ((4, 8), (4, 12)):
        cfg_lin = make_uniform_workload(pp=pp, num_microbatches=m, num_chunks=1, placement="linear")
        cfg_v = make_uniform_workload(pp=pp, num_microbatches=m, num_chunks=2, placement="v_shape")
        r_1f1b = schedule_1f1b(cfg_lin)
        for cap in (2, 3, 4, 6):
            r_zbh1 = schedule_zb_h1(cfg_lin, mem_cap_units=cap)
            r_alin = beam_auto_schedule(cfg_lin, mem_cap_units=cap)
            milp_r = milp_auto_schedule(cfg_lin, mem_cap_units=cap, time_limit_sec=3.0)
            r_zbv = schedule_zb_v(cfg_v, mem_cap_units=cap)
            r_av = beam_auto_schedule(cfg_v, mem_cap_units=cap)
            row = {
                "pp": pp,
                "M": m,
                "M_cap": cap,
                "baseline_1f1b": round(r_1f1b.makespan, 4),
                "zb_h1": round(r_zbh1.makespan, 4),
                "auto_linear": round(r_alin.makespan, 4),
                "auto_linear_vs_zbh1_pct": round(100.0 * (r_zbh1.makespan - r_alin.makespan) / r_zbh1.makespan, 2),
                "milp_makespan": round(milp_r.sim_result.makespan, 4) if milp_r.sim_result else None,
                "milp_is_optimal": milp_r.is_optimal,
                "milp_num_binaries": milp_r.num_binaries,
                "milp_solve_sec": round(milp_r.solve_time_sec, 3),
                "zb_v": round(r_zbv.makespan, 4),
                "auto_v": round(r_av.makespan, 4),
                "auto_v_vs_zbv_pct": round(100.0 * (r_zbv.makespan - r_av.makespan) / r_zbv.makespan, 2),
            }
            milp_bench.append(row)

    print("Exact MILP vs AutoSearch vs Handcrafted (PP=4, M=8..12):")
    for r in milp_bench:
        print(
            f"  PP={r['pp']} M={r['M']:2d} cap={r['M_cap']} | ZB-H1={r['zb_h1']:5.1f} "
            f"AutoLin={r['auto_linear']:5.1f} ({r['auto_linear_vs_zbh1_pct']:+5.2f}%) "
            f"MILP={str(r['milp_makespan']):>5} (opt={str(r['milp_is_optimal']):<5}, bin={r['milp_num_binaries']:3d}) | "
            f"ZB-V={r['zb_v']:5.1f} AutoV={r['auto_v']:5.1f} ({r['auto_v_vs_zbv_pct']:+5.2f}%)"
        )

    # C2: Tight HBM Cap & Imbalanced Stage Scaling (PP=8, M=16 and M=32)
    tight_hbm_bench: List[Dict[str, Any]] = []
    for label, emb, head, skew in (
        ("Uniform PP=8 M=32", 0.0, 0.0, 0.0),
        ("Imbalanced PP=8 M=32 (emb+50%, head+50%, skew+40%)", 0.5, 0.5, 0.4),
    ):
        cfg_lin = make_uniform_workload(
            pp=8, num_microbatches=32, num_chunks=1, placement="linear",
            emb_overhead=emb, head_overhead=head, moe_skew=skew
        )
        cfg_v = make_uniform_workload(
            pp=8, num_microbatches=32, num_chunks=2, placement="v_shape",
            emb_overhead=emb, head_overhead=head, moe_skew=skew
        )
        for cap in (4, 6, 8, 12):
            r_zbh1 = schedule_zb_h1(cfg_lin, mem_cap_units=cap)
            r_alin = beam_auto_schedule(cfg_lin, mem_cap_units=cap)
            r_zbv = schedule_zb_v(cfg_v, mem_cap_units=cap)
            r_av = beam_auto_schedule(cfg_v, mem_cap_units=cap)
            tight_hbm_bench.append(
                {
                    "scenario": label,
                    "M_cap": cap,
                    "zb_h1": round(r_zbh1.makespan, 4),
                    "auto_linear": round(r_alin.makespan, 4),
                    "auto_linear_gain_pct": round(100.0 * (r_zbh1.makespan - r_alin.makespan) / r_zbh1.makespan, 2),
                    "zb_v": round(r_zbv.makespan, 4),
                    "auto_v": round(r_av.makespan, 4),
                    "auto_v_gain_pct": round(100.0 * (r_zbv.makespan - r_av.makespan) / r_zbv.makespan, 2),
                }
            )

    print("\nTight HBM Cap Scaling (PP=8, M=32):")
    for r in tight_hbm_bench:
        print(
            f"  {r['scenario']:<52} cap={r['M_cap']:2d} | "
            f"ZB-H1={r['zb_h1']:6.2f} AutoLin={r['auto_linear']:6.2f} ({r['auto_linear_gain_pct']:+5.2f}%) | "
            f"ZB-V={r['zb_v']:6.2f} AutoV={r['auto_v']:6.2f} ({r['auto_v_gain_pct']:+5.2f}%)"
        )

    return {"milp_benchmark": milp_bench, "tight_hbm_benchmark": tight_hbm_bench}


def _compute_pareto_flags(points: List[Dict[str, Any]], obj_keys: List[str]) -> List[Dict[str, Any]]:
    """Mark each point as Pareto-optimal (minimizing all obj_keys) or dominated."""
    out = []
    for i, p in enumerate(points):
        dominated_by = []
        for j, q in enumerate(points):
            if i == j:
                continue
            no_worse = all(q[k] <= p[k] + 1e-9 for k in obj_keys)
            strictly_better = any(q[k] < p[k] - 1e-9 for k in obj_keys)
            if no_worse and strictly_better:
                dominated_by.append(q["schedule"])
        p_copy = dict(p)
        p_copy["pareto_optimal"] = len(dominated_by) == 0
        p_copy["dominated_by"] = dominated_by
        out.append(p_copy)
    return out


def run_pathway_d() -> Dict[str, Any]:
    """Pathway D: Exact Pareto Frontier of (bubble_fraction, peak_activation_mem, weight_mem_multiplier)."""
    print("\n=== PATHWAY D: Activation-Memory vs Bubble-Ratio vs Weight-Memory Pareto Frontier ===")

    frontiers: Dict[str, List[Dict[str, Any]]] = {}
    for regime_name, rho in (("Dense (rho=0.0, PP=8, M=32)", 0.0), ("MoE (rho=0.75, PP=8, M=64)", 0.75)):
        pp = 8
        m = 32 if rho == 0.0 else 64
        pts: List[Dict[str, Any]] = []
        for name in ALL_SCHEDULES:
            res = run_schedule(
                name, pp=pp, num_microbatches=m, t_f=1.0, t_b=1.0, t_w=1.0,
                t_f_comm=rho, t_b_comm=rho, intra_comm_overlap=0.10, fb_contention=0.03
            )
            assert res.verified
            pts.append(_summarize(res))

        # Also add tight-HBM AutoSearch V-shape point at M_cap = 0.5*P and 0.75*P
        for cap_mult in (0.5, 0.75):
            cap = int(pp * cap_mult)
            cfg_v = make_uniform_workload(
                pp=pp, num_microbatches=m, num_chunks=2, placement="v_shape",
                t_f_comm=rho, t_b_comm=rho, intra_comm_overlap=0.10
            )
            r_av = beam_auto_schedule(cfg_v, mem_cap_units=cap, name=f"AutoV(cap={cap_mult:.2f}P)")
            pts.append(_summarize(r_av))

        # Minimize (effective_bubble_vs_comp, peak_activation_mem, weight_mem_multiplier)
        flagged = _compute_pareto_flags(
            pts, ["effective_bubble_vs_comp", "peak_activation_mem", "weight_mem_multiplier"]
        )
        frontiers[regime_name] = flagged

        print(f"\nPareto Frontier — {regime_name}:")
        print(f"  {'Schedule':<22} | {'Makespan':>8} | {'EffBub%':>7} | {'PeakAct':>7} | {'WtMult':>6} | {'Pareto?':<8} | Dominated By")
        for p in flagged:
            dom_str = ", ".join(p["dominated_by"][:2]) if p["dominated_by"] else "-"
            print(
                f"  {p['schedule']:<22} | {p['makespan']:>8.2f} | {p['effective_bubble_vs_comp']*100:>6.2f}% | "
                f"{p['peak_activation_mem']:>7.2f} | {p['weight_mem_multiplier']:>5.1f}x | "
                f"{str(p['pareto_optimal']):<8} | {dom_str}"
            )

    return frontiers


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "pathway_a": run_pathway_a(),
        "pathway_b": run_pathway_b(),
        "pathway_c": run_pathway_c(),
        "pathway_d": run_pathway_d(),
    }
    elapsed = time.perf_counter() - t0
    results["total_runtime_sec"] = round(elapsed, 2)

    out_path = Path(__file__).parent / "results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll 4 pathways completed in {elapsed:.2f}s. Saved results to {out_path}")


if __name__ == "__main__":
    main()
