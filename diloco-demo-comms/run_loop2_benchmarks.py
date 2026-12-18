"""
run_loop2_benchmarks.py — Loop-2 Empirical, Systems, and Adversarial Falsification Suite
for diloco-demo-comms/.

Runs on the EXACT same CausalTransformerLM (2L, d=32, H=4, d_ff=96, V=32, T=24, 23,456 params),
StructuredSequenceDataset, global_batch=16, total_steps=2000, base_lr=5e-4 as Loop 1
so all deltas are 100% apples-to-apples comparable with results.json.

Covers:
  1. Novel Method 1 (DC-StreamDiLoCo):
     - Layer-staggered G=4, tau=50 steps (100% WAN overlap) vs Loop-1 naive stale-1 (+0.4207 nat fail)
     - Whole-model G=1, tau=200 steps (1 full round stale) WITH DC + residual merge vs Loop-1 naive stale-1
     - Composed DC-StreamDiLoCo + Hadamard-Adaptive outer compression
  2. Novel Method 2 (Hadamard-DeMo-DiLoCo):
     - Adaptive WHT INT4/INT2 + EF vs Loop-1 DiLoCo-INT4-EF (711x) and BF16 DiLoCo (200x)
     - Fixed WHT-INT2 + EF vs raw INT2 (no WHT) + EF vs 1-bit sign (no WHT)
     - Heterogeneous straggler islands [0.5, 1.0, 1.0, 1.0]: Optimal inverse-variance vs uniform weights
  3. Adversarial Falsification Sweeps (exact breaks_at boundaries):
     - Extreme staleness sweep: delay_rounds in {1, 2, 3, 4} for DC-StreamDiLoCo
     - Non-IID data skew sweep: skew in {0.0, 0.4, 0.8, 0.95} for DC-StreamDiLoCo vs Sync-DiLoCo
     - Heavy-tailed +-10 sigma outlier tensor quantization MSE: Uniform vs WHT at INT4 / INT2
     - Companion-matrix spectral radius stability boundary vs tau
  4. Heterogeneous WAN Island Wall-Clock Simulation:
     - 1G / 10G / 10G / 100G mixed WAN with 0.65x straggler island on 7B LLM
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

from algorithms import RunResult
from analytical_model import CLUSTER_SCALES
from loop2_algorithms import (
    compute_optimal_island_weights,
    dc_nesterov_spectral_radius,
    quantization_mse_comparison,
    run_dc_stream_diloco,
    run_hadamard_demo_diloco,
)
from loop2_heterogeneous_sim import (
    HETEROGENEOUS_TOPOLOGIES,
    simulate_heterogeneous_wan,
    staggered_overlap_hiding_ratio,
)
from model import CausalTransformerLM, ModelConfig, StructuredSequenceDataset
from run_benchmarks import BASE_LR, BENCH_CFG, EVAL_EVERY, GLOBAL_BATCH, TOTAL_STEPS, steps_to_target


def _execute_loop2_task(spec: Tuple[str, Dict[str, Any]]) -> RunResult:
    fn_name, kwargs = spec
    lm = CausalTransformerLM(BENCH_CFG)
    ds = StructuredSequenceDataset(BENCH_CFG.vocab_size, BENCH_CFG.seq_len, seed=1234)
    val_batches = ds.make_fixed_split(n_batches=8, batch_size=32, seed=999)
    dispatch = {
        "dc_stream": run_dc_stream_diloco,
        "hadamard": run_hadamard_demo_diloco,
    }
    return dispatch[fn_name](lm, ds, val_batches, **kwargs)


def build_loop2_specs() -> List[Tuple[str, Dict[str, Any]]]:
    specs: List[Tuple[str, Dict[str, Any]]] = []

    # --- Novel Method 1: DC-StreamDiLoCo ---
    # 1a. Primary: Layer-staggered G=4, tau=50 steps (100% WAN overlap), BF16
    specs.append(("dc_stream", dict(
        n_workers=4, H=200, n_groups=4, pipeline_delay_steps=50, delay_rounds=0,
        global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS, inner_lr=BASE_LR,
        outer_lr=0.7, outer_momentum=0.9, dc_lambda=0.15, merge_gamma=0.85,
        outer_comp="none", eval_every=EVAL_EVERY, seed=100,
        name_override="DC-StreamDiLoCo-G4-tau50-BF16",
    )))
    # 1b. Composed: Layer-staggered G=4, tau=50 + Hadamard-Adaptive INT4/INT2+EF
    specs.append(("dc_stream", dict(
        n_workers=4, H=200, n_groups=4, pipeline_delay_steps=50, delay_rounds=0,
        global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS, inner_lr=BASE_LR,
        outer_lr=0.7, outer_momentum=0.9, dc_lambda=0.15, merge_gamma=0.85,
        outer_comp="hadamard_adaptive", eval_every=EVAL_EVERY, seed=100,
        name_override="DC-StreamDiLoCo-G4-tau50-HadamardAda",
    )))
    # 1c. Whole-model G=1, tau=1 full round (200 steps) WITH DC + residual merge (direct fix of Loop-1 stale-1)
    specs.append(("dc_stream", dict(
        n_workers=4, H=200, n_groups=1, pipeline_delay_steps=0, delay_rounds=1,
        global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS, inner_lr=BASE_LR,
        outer_lr=0.7, outer_momentum=0.9, dc_lambda=0.15, merge_gamma=0.85,
        outer_comp="none", eval_every=EVAL_EVERY, seed=100,
        name_override="DC-StreamDiLoCo-G1-stale1-fixed",
    )))

    # --- Adversarial Falsification 1: Extreme Staleness Sweep (tau = 2, 3, 4 rounds) ---
    for r_delay in (2, 3, 4):
        specs.append(("dc_stream", dict(
            n_workers=4, H=200, n_groups=1, pipeline_delay_steps=0, delay_rounds=r_delay,
            global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS, inner_lr=BASE_LR,
            outer_lr=0.7, outer_momentum=0.9, dc_lambda=0.15, merge_gamma=0.85,
            outer_comp="none", eval_every=EVAL_EVERY, seed=100,
            name_override=f"DC-StreamDiLoCo-G1-stale{r_delay}-stress",
        )))

    # --- Adversarial Falsification 2: Non-IID Data Skew Sweep ---
    for skew in (0.4, 0.8, 0.95):
        specs.append(("dc_stream", dict(
            n_workers=4, H=200, n_groups=4, pipeline_delay_steps=50, delay_rounds=0,
            global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS, inner_lr=BASE_LR,
            outer_lr=0.7, outer_momentum=0.9, dc_lambda=0.15, merge_gamma=0.85,
            outer_comp="none", non_iid_skew=skew, eval_every=EVAL_EVERY, seed=100,
            name_override=f"DC-StreamDiLoCo-G4-nonIID-{int(skew*100)}",
        )))

    # --- Novel Method 2: Hadamard-DeMo-DiLoCo ---
    # 2a. Primary: Adaptive WHT INT4 (top 25% energy + 1D) / INT2 (tail 75%) + EF
    specs.append(("hadamard", dict(
        n_workers=4, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9,
        high_bits=4, low_bits=2, high_energy_frac=0.25, block_size=64,
        use_hadamard=True, use_error_feedback=True, eval_every=EVAL_EVERY, seed=100,
        name_override="Hadamard-DiLoCo-Ada4_2-EF",
    )))
    # 2b. Pure WHT-INT2 + EF
    specs.append(("hadamard", dict(
        n_workers=4, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9,
        fixed_bits_override=2, block_size=64,
        use_hadamard=True, use_error_feedback=True, eval_every=EVAL_EVERY, seed=100,
        name_override="Hadamard-DiLoCo-INT2-EF",
    )))
    # 2c. Falsification: Raw INT2 WITHOUT Hadamard rotation (with EF)
    specs.append(("hadamard", dict(
        n_workers=4, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9,
        fixed_bits_override=2, block_size=64,
        use_hadamard=False, use_error_feedback=True, eval_every=EVAL_EVERY, seed=100,
        name_override="Raw-DiLoCo-INT2-noWHT-EF",
    )))
    # 2d. Falsification: Raw 1-bit sign WITHOUT Hadamard rotation (sub-2-bit)
    specs.append(("hadamard", dict(
        n_workers=4, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9,
        fixed_bits_override=1, block_size=64,
        use_hadamard=False, use_error_feedback=False, eval_every=EVAL_EVERY, seed=100,
        name_override="Raw-DiLoCo-1bit-noWHT-noEF",
    )))
    # 2e. Heterogeneous straggler islands [0.5, 1.0, 1.0, 1.0]: Optimal inverse-variance vs uniform
    specs.append(("hadamard", dict(
        n_workers=4, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9,
        high_bits=4, low_bits=2, high_energy_frac=0.25, block_size=64,
        use_hadamard=True, use_error_feedback=True,
        island_speed_factors=[0.5, 1.0, 1.0, 1.0], use_optimal_weights=True,
        eval_every=EVAL_EVERY, seed=100,
        name_override="Hadamard-DiLoCo-HetStraggler-OptW",
    )))
    specs.append(("hadamard", dict(
        n_workers=4, H=200, global_batch=GLOBAL_BATCH, total_steps=TOTAL_STEPS,
        inner_lr=BASE_LR, outer_lr=0.7, outer_momentum=0.9,
        high_bits=4, low_bits=2, high_energy_frac=0.25, block_size=64,
        use_hadamard=True, use_error_feedback=True,
        island_speed_factors=[0.5, 1.0, 1.0, 1.0], use_optimal_weights=False,
        eval_every=EVAL_EVERY, seed=100,
        name_override="Hadamard-DiLoCo-HetStraggler-UniW",
    )))

    return specs


def run_analytical_and_systems_suite() -> Dict[str, Any]:
    # 1. Stability spectral radius sweep for DC-StreamDiLoCo vs Naive delayed Nesterov
    # At typical effective outer step eta*kappa = 0.25, mu = 0.9:
    stability_rows = []
    for tau in (0, 1, 2, 3, 4, 5):
        rho_naive = dc_nesterov_spectral_radius(tau=tau, eta_kappa=0.25, mu=0.9, lambda_dc=0.0)
        rho_dc_exact = dc_nesterov_spectral_radius(tau=tau, eta_kappa=0.25, mu=0.9, lambda_dc=1.0, kappa_hat_ratio=1.0)
        rho_dc_mismatched = dc_nesterov_spectral_radius(tau=tau, eta_kappa=0.25, mu=0.9, lambda_dc=0.85, kappa_hat_ratio=0.9)
        rho_dc_damped = dc_nesterov_spectral_radius(
            tau=tau, eta_kappa=0.25, mu=0.9 / (1.0 + 0.35 * max(0.0, tau - 0.25)),
            lambda_dc=0.85, kappa_hat_ratio=0.9,
        )
        stability_rows.append({
            "tau_rounds": tau,
            "rho_naive_nesterov": round(rho_naive, 5),
            "rho_dc_exact": round(rho_dc_exact, 5),
            "rho_dc_23pct_mismatch": round(rho_dc_mismatched, 5),
            "rho_dc_damped_23pct_mismatch": round(rho_dc_damped, 5),
        })

    # 2. Outlier-heavy tensor quantization MSE: Uniform vs Hadamard WHT
    rng = np.random.default_rng(77)
    base = rng.normal(0.0, 1.0, (64, 64))
    # Inject 2% +-12 sigma heavy-tail outliers (mimicking Transformer RMSNorm/attention spikes)
    outlier_mask = rng.random((64, 64)) < 0.02
    heavy = base.copy()
    heavy[outlier_mask] = rng.choice([-12.0, 12.0], size=int(np.sum(outlier_mask)))
    mse_int4_outlier = quantization_mse_comparison(heavy, bits=4, block_size=64, seed=42)
    mse_int2_outlier = quantization_mse_comparison(heavy, bits=2, block_size=64, seed=42)
    mse_int2_gauss = quantization_mse_comparison(base, bits=2, block_size=64, seed=42)

    # 3. Gauss-Markov optimal inverse-variance weights on heterogeneous islands
    w_opt, var_opt, var_uni = compute_optimal_island_weights(
        local_steps=[100, 200, 200, 200],
        quant_variances=[0.08, 0.01, 0.01, 0.005],
        staleness_rounds=[1.0, 0.0, 0.0, 0.0],
        sigma_g_sq=20.0,
        beta_stale=0.5,
    )

    # 4. Heterogeneous WAN Island Wall-Clock Simulation (7B LLM, 1G/10G/10G/100G + 0.65x straggler)
    cluster = CLUSTER_SCALES["7b_32xh100"]
    het_results: Dict[str, List[Dict[str, Any]]] = {}
    for topo_key, islands in HETEROGENEOUS_TOPOLOGIES.items():
        # Per-island adaptive compression for star_ps: 1G gets WHT-INT2 (7.4x), 10G gets Ada4/2 (5.8x), 100G gets INT8 (1.94x)
        ada_comps = [7.4 if isl.bandwidth_gbps <= 2.0 else (5.8 if isl.bandwidth_gbps <= 10.0 else 1.94) for isl in islands]
        sim_specs = [
            ("SyncDDP (BF16, ring, barrier)", 1, 1, 0, None, "ring", False, "ddp_bwd", 0.00),
            ("DiLoCo-BF16 (H=200, ring, barrier)", 200, 1, 0, None, "ring", False, "barrier", 0.001),
            ("DiLoCo-INT4-EF (H=200, ring, barrier)", 200, 1, 0, [3.55]*4, "ring", False, "barrier", 0.002),
            ("DC-StreamDiLoCo (G=4, tau=50, ring, BF16)", 200, 4, 50, None, "ring", False, "staggered_stream", 0.002),
            ("DC-StreamDiLoCo + HadamardAda (G=4, tau=50, ring)", 200, 4, 50, [5.8]*4, "ring", False, "staggered_stream", 0.004),
            ("DC-Stream + HadamardAda + StarPS + OptW (full Loop-2)", 200, 4, 50, ada_comps, "star_ps", True, "staggered_stream", 0.005),
        ]
        rows = []
        ddp_wall = None
        for label, H, G, tau_s, comps, c_topo, async_w, ov_mode, codec in sim_specs:
            res = simulate_heterogeneous_wan(
                method_name=label, steps=TOTAL_STEPS, H=H, n_groups=G, tau_steps=tau_s,
                islands=islands, cluster=cluster, per_island_compression=comps,
                comm_topology=c_topo, allow_async_straggler_weighting=async_w,
                overlap_mode=ov_mode, codec_overhead_frac=codec,
                n_mc_rounds=300, seed=42, topology_name=topo_key,
            )
            if ddp_wall is None:
                ddp_wall = res.total_wall_s
            res.speedup_vs_ddp = ddp_wall / res.total_wall_s
            rows.append(asdict(res))
        het_results[topo_key] = rows

    # Exact Theorem 2 overlap check for full Loop-2 on 1G/10G/10G/100G
    islands_1g = HETEROGENEOUS_TOPOLOGIES["het_wan_1g_10g_100g"]
    ada_comps_1g = [7.4, 5.8, 5.8, 1.94]
    t_comm_g, ov_win, hid_frac = staggered_overlap_hiding_ratio(
        cluster=cluster, islands=islands_1g, H=200, n_groups=4, tau_steps=50,
        per_island_compression=ada_comps_1g, topology="star_ps",
    )

    return {
        "stability_spectral_radius": stability_rows,
        "quantization_mse_outlier_int4": mse_int4_outlier,
        "quantization_mse_outlier_int2": mse_int2_outlier,
        "quantization_mse_gaussian_int2": mse_int2_gauss,
        "optimal_heterogeneous_weights": {
            "weights": [round(float(x), 4) for x in w_opt],
            "var_optimal": round(var_opt, 6),
            "var_uniform": round(var_uni, 6),
            "variance_reduction_ratio": round(var_uni / var_opt, 4),
        },
        "theorem2_1g_10g_100g_overlap": {
            "group_comm_s": round(t_comm_g, 3),
            "overlap_window_s": round(ov_win, 3),
            "hidden_fraction": round(hid_frac, 4),
        },
        "heterogeneous_wan_wallclock": het_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Load Loop-1 references for exact delta comparison
    loop1_path = Path(__file__).parent / "results.json"
    with open(loop1_path) as f:
        loop1 = json.load(f)
    l1_by_name = {r["name"]: r for r in loop1["summary"]}
    ddp_m4_loss = l1_by_name["SyncDDP-M4"]["final_val_loss"]
    ddp_m4_bytes = l1_by_name["SyncDDP-M4"]["total_comm_bytes"]
    diloco_h200_loss = l1_by_name["DiLoCo-M4-H200"]["final_val_loss"]
    stale1_l1_loss = l1_by_name["StreamingDiLoCo-M4-H200-stale1"]["final_val_loss"]

    specs = build_loop2_specs()
    print(f"Launching {len(specs)} Loop-2 training runs (T={TOTAL_STEPS}, B_global={GLOBAL_BATCH})...")
    results: List[RunResult] = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for res in pool.map(_execute_loop2_task, specs):
            results.append(res)
            print(
                f"  [done] {res.name:40s} | final={res.final_val_loss:.4f} "
                f"| dDiLoCo={res.final_val_loss - diloco_h200_loss:+.4f} "
                f"| comm={res.total_comm_bytes_per_replica/1e6:7.4f} MB"
            )

    summary_rows = []
    for r in results:
        comp_vs_ddp = ddp_m4_bytes / max(1.0, r.total_comm_bytes_per_replica)
        stt = steps_to_target(r, 2.95)
        summary_rows.append({
            "name": r.name,
            "method": r.method,
            "n_workers": r.n_workers,
            "final_val_loss": round(r.final_val_loss, 5),
            "best_val_loss": round(r.best_val_loss, 5),
            "delta_vs_ddp_m4": round(r.final_val_loss - ddp_m4_loss, 5),
            "delta_vs_diloco_h200": round(r.final_val_loss - diloco_h200_loss, 5),
            "delta_vs_loop1_stale1": round(r.final_val_loss - stale1_l1_loss, 5),
            "total_comm_bytes": round(r.total_comm_bytes_per_replica, 2),
            "comm_reduction_vs_ddp_m4": round(comp_vs_ddp, 2),
            "sync_events": r.sync_events,
            "steps_to_2p95": None if math.isinf(stt) else round(stt, 1),
            "meta": r.meta,
        })

    analytical = run_analytical_and_systems_suite()
    payload = {
        "loop1_references": {
            "SyncDDP-M4": ddp_m4_loss,
            "DiLoCo-M4-H200": diloco_h200_loss,
            "DiLoCo-M4-H200-INT4-EF": l1_by_name["DiLoCo-M4-H200-INT4-EF"]["final_val_loss"],
            "StreamingDiLoCo-M4-H200-stale1": stale1_l1_loss,
            "SyncDDP-M4_comm_bytes": ddp_m4_bytes,
        },
        "summary": summary_rows,
        "analytical_and_systems": analytical,
    }

    out_path = Path(__file__).parent / "results_loop2.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    dt = time.perf_counter() - t0
    print(f"\nCompleted {len(specs)} Loop-2 runs in {dt:.1f}s -> saved {out_path}")

    print("\n=== LOOP-2 EMPIRICAL SUMMARY (vs Loop-1 DiLoCo-M4-H200 = 2.8826, Stale1 = 3.3033) ===")
    print(f"{'Run':40s} | {'Final':>7s} | {'dDiLoCo':>8s} | {'Comm(MB)':>8s} | {'Reduct':>8s} | {'S@2.95':>7s}")
    print("-" * 92)
    for row in summary_rows:
        s_str = f"{row['steps_to_2p95']:7.1f}" if row["steps_to_2p95"] is not None else "    N/A"
        print(
            f"{row['name']:40s} | {row['final_val_loss']:7.4f} | {row['delta_vs_diloco_h200']:+8.4f} "
            f"| {row['total_comm_bytes']/1e6:8.4f} | {row['comm_reduction_vs_ddp_m4']:7.1f}x | {s_str}"
        )

    print("\n=== HETEROGENEOUS WAN WALL-CLOCK (7B LLM, 1G/10G/10G/100G + 0.65x Straggler) ===")
    for row in analytical["heterogeneous_wan_wallclock"]["het_wan_1g_10g_100g"]:
        print(
            f"{row['method']:54s} | Wall={row['total_wall_s']:8.1f}s | Hid={row['comm_hidden_pct']:5.1f}% "
            f"| MFU={row['mfu_effective_ratio']*100:5.1f}% | Spd={row['speedup_vs_ddp']:6.2f}x"
        )

    print("\n=== QUANTIZATION MSE (+-12 sigma OUTLIER TENSOR) ===")
    print("  INT4:", analytical["quantization_mse_outlier_int4"])
    print("  INT2:", analytical["quantization_mse_outlier_int2"])
    print("\n=== STABILITY SPECTRAL RADIUS ===")
    for row in analytical["stability_spectral_radius"]:
        print(" ", row)


if __name__ == "__main__":
    main()
