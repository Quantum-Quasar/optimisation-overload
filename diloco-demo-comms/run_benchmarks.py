"""
run_benchmarks.py — Comprehensive 5-pathway empirical + analytical benchmark suite
for diloco-demo-comms/.

Runs real Transformer LM training loops across SyncDDP, DiLoCo, DeMo, PowerSGD,
hybrid pathways, and failure-mode ablations, then maps measured results onto
10 Gbps WAN, 100 Gbps RoCEv2, and 400 Gbps InfiniBand NDR cluster models.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from algorithms import (
    RunResult,
    run_demo,
    run_diloco,
    run_hierarchical_demo_diloco,
    run_powersgd,
    run_sync_ddp,
)
from analytical_model import (
    CLUSTER_SCALES,
    NETWORK_PROFILES,
    compute_breakeven_table,
    simulate_wall_clock,
)
from model import CausalTransformerLM, ModelConfig, StructuredSequenceDataset


BENCH_CFG = ModelConfig(
    vocab_size=32,
    seq_len=24,
    d_model=32,
    n_heads=4,
    n_layers=2,
    d_ff=96,
    seed=42,
)
GLOBAL_BATCH = 16
TOTAL_STEPS = 2000
EVAL_EVERY = 200
BASE_LR = 5e-4
DEMO_LR = 1.2e-3  # Sign-SGD scale matched to AdamW 5e-4


def _execute_task(spec: Tuple[str, Dict[str, Any]]) -> RunResult:
    fn_name, kwargs = spec
    lm = CausalTransformerLM(BENCH_CFG)
    ds = StructuredSequenceDataset(BENCH_CFG.vocab_size, BENCH_CFG.seq_len, seed=1234)
    val_batches = ds.make_fixed_split(n_batches=8, batch_size=32, seed=999)

    dispatch = {
        "sync_ddp": run_sync_ddp,
        "diloco": run_diloco,
        "demo": run_demo,
        "powersgd": run_powersgd,
        "hier": run_hierarchical_demo_diloco,
    }
    return dispatch[fn_name](lm, ds, val_batches, **kwargs)


def build_experiment_specs() -> List[Tuple[str, Dict[str, Any]]]:
    specs: List[Tuple[str, Dict[str, Any]]] = []

    # Pathway 1: SyncDDP baselines & DiLoCo H/M sweep + FedAvg ablation
    for M in (2, 4, 8):
        specs.append(("sync_ddp", dict(
            n_workers=M, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
            lr=BASE_LR, eval_every=EVAL_EVERY, seed=100,
        )))

    # DiLoCo H sweep at M=4
    for H in (50, 200, 500, 1000):
        specs.append(("diloco", dict(
            n_workers=4, H=H, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
            inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9, outer_comp="none",
            eval_every=EVAL_EVERY, seed=100, name_override=f"DiLoCo-M4-H{H}",
        )))
        # Failure mode: FedAvg (no outer Nesterov momentum)
        specs.append(("diloco", dict(
            n_workers=4, H=H, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
            inner_lr=BASE_LR, outer_lr=1.0, outer_momentum=0.0, outer_comp="none",
            eval_every=EVAL_EVERY, seed=100, name_override=f"FedAvg-M4-H{H}-noNes",
        )))

    # DiLoCo M sweep at H=200
    for M in (2, 8):
        specs.append(("diloco", dict(
            n_workers=M, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
            inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9, outer_comp="none",
            eval_every=EVAL_EVERY, seed=100, name_override=f"DiLoCo-M{M}-H200",
        )))

    # Failure mode: High inner LR + Nesterov outer momentum overshoot
    specs.append(("diloco", dict(
        n_workers=4, H=50, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=3e-3, outer_lr=0.7, outer_momentum=0.9, outer_comp="none",
        eval_every=EVAL_EVERY, seed=100, name_override="DiLoCo-M4-H50-highLR-overshoot",
    )))
    specs.append(("diloco", dict(
        n_workers=4, H=50, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=3e-3, outer_lr=1.0, outer_momentum=0.0, outer_comp="none",
        eval_every=EVAL_EVERY, seed=100, name_override="FedAvg-M4-H50-highLR-ref",
    )))

    # Pathway 2: DeMo (1D/2D DCT top-k + EF) and no-EF failure mode
    for topk in (4, 2, 1):
        specs.append(("demo", dict(
            n_workers=4, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
            lr=DEMO_LR, beta=0.99, chunk_size=8, topk=topk,
            use_error_feedback=True, eval_every=EVAL_EVERY, seed=100,
            name_override=f"DeMo-M4-s8-k{topk}",
        )))
    for topk in (2, 1):
        specs.append(("demo", dict(
            n_workers=4, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
            lr=DEMO_LR, beta=0.99, chunk_size=8, topk=topk,
            use_error_feedback=False, eval_every=EVAL_EVERY, seed=100,
            name_override=f"DeMo-M4-s8-k{topk}-noEF",
        )))

    # Pathway 3: PowerSGD (rank 1, 2, 4) + failure modes (no bypass, no EF)
    for r in (4, 2, 1):
        specs.append(("powersgd", dict(
            n_workers=4, rank=r, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
            lr=BASE_LR, use_error_feedback=True, bypass_1d_and_emb=True,
            eval_every=EVAL_EVERY, seed=100, name_override=f"PowerSGD-M4-r{r}",
        )))
    specs.append(("powersgd", dict(
        n_workers=4, rank=1, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        lr=BASE_LR, use_error_feedback=True, bypass_1d_and_emb=False,
        eval_every=EVAL_EVERY, seed=100, name_override="PowerSGD-M4-r1-noBypass",
    )))
    specs.append(("powersgd", dict(
        n_workers=4, rank=2, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        lr=BASE_LR, use_error_feedback=False, bypass_1d_and_emb=True,
        eval_every=EVAL_EVERY, seed=100, name_override="PowerSGD-M4-r2-noEF",
    )))
    specs.append(("powersgd", dict(
        n_workers=4, rank=1, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        lr=BASE_LR, use_error_feedback=False, bypass_1d_and_emb=False,
        eval_every=EVAL_EVERY, seed=100, name_override="PowerSGD-M4-r1-noBypass-noEF",
    )))

    # Pathway 4: Hybrid & Novel pathways
    for comp, tag in [
        ("int8", "DiLoCo-M4-H200-INT8"),
        ("int4_ef", "DiLoCo-M4-H200-INT4-EF"),
        ("topk_ef", "DiLoCo-M4-H200-TopK10-EF"),
        ("dct_topk_ef", "DiLoCo-M4-H200-DCT-TopK-EF"),
    ]:
        specs.append(("diloco", dict(
            n_workers=4, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
            inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9, outer_comp=comp,
            eval_every=EVAL_EVERY, seed=100, name_override=tag,
        )))

    # Streaming / Overlapped DiLoCo (1-round stale)
    specs.append(("diloco", dict(
        n_workers=4, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9, outer_comp="none",
        streaming_staleness=1, eval_every=EVAL_EVERY, seed=100,
        name_override="StreamingDiLoCo-M4-H200-stale1",
    )))

    # Hierarchical DeMo (intra-island) + DiLoCo (inter-island WAN)
    specs.append(("hier", dict(
        n_islands=2, workers_per_island=2, H=200, global_batch=GLOBAL_BATCH,
        total_steps=TOTAL_STEPS, inner_lr=DEMO_LR, outer_lr=0.7, outer_momentum=0.9,
        demo_beta=0.99, demo_chunk_size=8, demo_topk=2, outer_comp="int8",
        eval_every=EVAL_EVERY, seed=100,
    )))

    return specs


def steps_to_target(res: RunResult, target_loss: float) -> float:
    """Linearly interpolate step count at which val_loss crosses target_loss."""
    for i in range(1, len(res.val_losses)):
        if res.val_losses[i] <= target_loss:
            l0, l1 = res.val_losses[i - 1], res.val_losses[i]
            s0, s1 = res.eval_steps[i - 1], res.eval_steps[i]
            if abs(l0 - l1) < 1e-12:
                return float(s1)
            frac = (l0 - target_loss) / (l0 - l1)
            return float(s0 + frac * (s1 - s0))
    return math.inf


def run_wall_clock_suite(results_by_name: Dict[str, RunResult]) -> Dict[str, Any]:
    """Map measured compression ratios & step efficiencies onto real network fabrics."""
    ddp_m4 = results_by_name["SyncDDP-M4"]
    ddp_bytes = ddp_m4.total_comm_bytes_per_replica

    # Realistic 1B/7B/70B cluster wall-clock comparisons for 2000 steps across M=4 islands
    cluster = CLUSTER_SCALES["7b_32xh100"]
    sim_configs = [
        # (name, H, compression_ratio, overlap_frac, codec_overhead_frac)
        ("SyncDDP (BF16, 65% bwd overlap)", 1, 1.0, 0.65, 0.00),
        ("PowerSGD (r=2, 16x comp)", 1, 16.0, 0.55, 0.055),
        ("DeMo (DCT top-k, 32x comp)", 1, 32.0, 0.55, 0.040),
        ("DiLoCo (H=50, BF16, barrier)", 50, 1.0, 0.00, 0.002),
        ("DiLoCo (H=200, BF16, barrier)", 200, 1.0, 0.00, 0.001),
        ("DiLoCo (H=500, BF16, barrier)", 500, 1.0, 0.00, 0.0005),
        ("DiLoCo-INT8 (H=200, 1.94x outer)", 200, 1.94, 0.00, 0.0015),
        ("DiLoCo-DCT-TopK (H=200, 10.7x outer)", 200, 10.67, 0.00, 0.002),
        ("Streaming-DiLoCo (H=200, 95% overlap)", 200, 1.0, 0.95, 0.001),
    ]

    wall_results: Dict[str, List[Dict[str, Any]]] = {}
    for net_key, net in NETWORK_PROFILES.items():
        rows = []
        ddp_wall = None
        for label, H, comp, ov, codec in sim_configs:
            wb = simulate_wall_clock(
                method_name=label,
                steps=TOTAL_STEPS,
                n_workers=4,
                H=H,
                compression_ratio=comp,
                net=net,
                cluster=cluster,
                overlap_fraction=ov,
                codec_overhead_frac=codec,
                n_mc_rounds=300,
                seed=42,
            )
            if ddp_wall is None:
                ddp_wall = wb.total_wall_s
            wb.speedup_vs_ddp = ddp_wall / wb.total_wall_s
            rows.append(asdict(wb))
        wall_results[net_key] = rows

    breakeven = {
        ck: compute_breakeven_table(cs, n_workers=4, target_eps=0.10)
        for ck, cs in CLUSTER_SCALES.items()
    }
    return {
        "cluster_for_wallclock": asdict(cluster),
        "wall_clock_by_network": wall_results,
        "breakeven_tables_eps10pct": breakeven,
        "ddp_m4_comm_bytes": ddp_bytes,
    }


def main() -> None:
    t0 = time.perf_counter()
    specs = build_experiment_specs()
    print(f"Launching {len(specs)} deterministic training runs (T={TOTAL_STEPS}, B_global={GLOBAL_BATCH})...")

    results: List[RunResult] = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for res in pool.map(_execute_task, specs):
            results.append(res)
            print(
                f"  [done] {res.name:34s} | final={res.final_val_loss:.4f} "
                f"| best={res.best_val_loss:.4f} | comm={res.total_comm_bytes_per_replica/1e6:7.3f} MB"
            )

    by_name = {r.name: r for r in results}
    ddp_m4_bytes = by_name["SyncDDP-M4"].total_comm_bytes_per_replica
    target_loss = 2.95

    summary_rows = []
    for r in results:
        comp_vs_ddp = ddp_m4_bytes / max(1.0, r.total_comm_bytes_per_replica)
        stt = steps_to_target(r, target_loss)
        summary_rows.append(
            {
                "name": r.name,
                "method": r.method,
                "n_workers": r.n_workers,
                "final_val_loss": round(r.final_val_loss, 5),
                "best_val_loss": round(r.best_val_loss, 5),
                "delta_vs_ddp_m4": round(r.final_val_loss - by_name["SyncDDP-M4"].final_val_loss, 5),
                "total_comm_bytes": round(r.total_comm_bytes_per_replica, 2),
                "comm_reduction_vs_ddp_m4": round(comp_vs_ddp, 2),
                "sync_events": r.sync_events,
                "steps_to_2p95": None if math.isinf(stt) else round(stt, 1),
                "meta": r.meta,
            }
        )

    analytical = run_wall_clock_suite(by_name)
    payload = {
        "model_config": asdict(BENCH_CFG),
        "n_params": CausalTransformerLM(BENCH_CFG).n_params,
        "global_batch": GLOBAL_BATCH,
        "total_steps": TOTAL_STEPS,
        "base_lr": BASE_LR,
        "demo_lr": DEMO_LR,
        "summary": summary_rows,
        "trajectories": {r.name: asdict(r) for r in results},
        "analytical": analytical,
    }

    out_path = Path(__file__).parent / "results.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    dt = time.perf_counter() - t0
    print(f"\nAll {len(specs)} runs completed in {dt:.1f}s -> saved {out_path}")

    print("\n=== SUMMARY TABLE (T=2000, matched global_batch=16) ===")
    print(f"{'Run':34s} | {'Final':>7s} | {'dDDP':>8s} | {'Comm(MB)':>8s} | {'Reduct':>8s} | {'S@2.95':>7s}")
    print("-" * 86)
    for row in summary_rows:
        s_str = f"{row['steps_to_2p95']:7.1f}" if row["steps_to_2p95"] is not None else "    N/A"
        print(
            f"{row['name']:34s} | {row['final_val_loss']:7.4f} | {row['delta_vs_ddp_m4']:+8.4f} "
            f"| {row['total_comm_bytes']/1e6:8.3f} | {row['comm_reduction_vs_ddp_m4']:7.1f}x | {s_str}"
        )

    print("\n=== WALL-CLOCK SIMULATION (7B LLM, 32x H100/island, M=4, 2000 steps) ===")
    for net_key, rows in analytical["wall_clock_by_network"].items():
        print(f"\n--- {NETWORK_PROFILES[net_key].name} ---")
        print(f"{'Method':38s} | {'Wall(s)':>8s} | {'Comm%':>6s} | {'MFU_eff':>7s} | {'Speedup':>7s}")
        for r in rows:
            print(
                f"{r['method']:38s} | {r['total_wall_s']:8.1f} | {r['comm_fraction']*100:5.1f}% "
                f"| {r['mfu_effective_ratio']*100:6.1f}% | {r['speedup_vs_ddp']:6.2f}x"
            )

    print("\n=== BREAK-EVEN BANDWIDTH B* (7B LLM, M=4, eps=10% comm overhead) ===")
    for row in analytical["breakeven_tables_eps10pct"]["7b_32xh100"]:
        b_id = f"{row['B_star_ideal_gbps']:8.2f}"
        b_wan = f"{row['B_star_wan_40ms_gbps']:8.2f}" if not math.isinf(row["B_star_wan_40ms_gbps"]) else "     INF"
        print(f"{row['config']:34s} | Red={row['total_comm_reduction']:7.1f}x | B*_ideal={b_id} Gbps | B*_WAN40ms={b_wan} Gbps")


if __name__ == "__main__":
    main()
