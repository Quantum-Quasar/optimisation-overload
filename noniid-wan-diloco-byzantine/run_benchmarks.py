"""
run_benchmarks.py — Full Empirical Benchmark & Falsification Suite for Frontier #5.

Evaluates:
  1. High-staleness tau in {1, 2, 3, 4} under non-IID skew (0.40, 0.75) + disconnects (15%-25%)
     + Byzantine workers (f=2/8 and f=4/16, sign_flip_100x & ALIE).
  2. Explicit falsification of all 4 graveyard dead ends (F1-F4):
     - F1: Naive arithmetic mean under single 100x sign-flip Byzantine worker
     - F2: Uncompensated tau >= 3 DC-StreamDiLoCo under non-IID skew >= 0.40
     - F3: Dropping slow/disconnected regions completely (permanent distribution bias)
     - F4: Unrotated INT4 outer pseudo-grad + coordinate-wise median on heavy-tail outliers
  3. 1G / 10G / 40G geo-WAN MFU & bandwidth reduction roofline across 8-16 regions.

Saves deterministic results to `noniid-wan-diloco-byzantine/results.json`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from algorithms import RunConfig, run_experiment
from model import ModelConfig, MultiDomainDataset, ResidualLM
from primitives import (
    coord_median,
    coord_trimmed_mean,
    make_wht_signs,
    raw_int4_quantize,
    wht_int4_quantize_ef,
    wht_unrotate,
)
from wan_simulator import GEO_WAN_TOPOLOGIES, simulate_geo_wan_mfu


def run_outlier_quant_agg_microbenchmark(seed: int = 2026) -> Dict[str, float]:
    """
    Direct F4 microbenchmark: 8 honest regions + 2 Byzantine (100x sign-flip)
    with +-12 sigma heavy-tailed outlier coordinates in outer pseudo-gradients.
    Compares:
      - Unrotated INT4 + coord_median (F4 dead end)
      - WHT-INT4 + coord_trimmed_mean (ByzGuard primitive)
    against exact honest mean.
    """
    rng = np.random.default_rng(seed)
    d = 4096
    n_honest = 6
    n_byz = 2
    signs = make_wht_signs(d, block_size=64, seed=12345)

    # True signal with heavy-tailed +-12 sigma outlier spikes on 2% of coordinates
    base = rng.normal(0.0, 0.25, size=d)
    outlier_idx = rng.choice(d, size=int(0.02 * d), replace=False)
    base[outlier_idx] += rng.choice([-1.0, 1.0], size=outlier_idx.size) * 3.0  # +-12 sigma spikes

    honest = [base + rng.normal(0.0, 0.08, size=d) for _ in range(n_honest)]
    true_honest_mean = np.mean(np.stack(honest, axis=0), axis=0)

    byz = [-100.0 * true_honest_mean for _ in range(n_byz)]
    all_vecs = honest + byz

    # Path A (F4): Unrotated INT4 + coord_median
    raw_q_vecs = [raw_int4_quantize(v, block_size=64)[0] for v in all_vecs]
    est_raw_med = coord_median(raw_q_vecs)
    mse_raw_med = float(np.mean((est_raw_med - true_honest_mean) ** 2))

    # Path B (ByzGuard): WHT-INT4 (1-shot, zero prior EF) + TrimMean-f in WHT space
    wht_q_vecs = [
        wht_int4_quantize_ef(v, np.zeros(d), signs, block_size=64, return_rotated=True)[0]
        for v in all_vecs
    ]
    agg_rot = coord_trimmed_mean(wht_q_vecs, f_trim=n_byz)
    est_wht_trim = wht_unrotate(agg_rot, signs, d, block_size=64)
    mse_wht_trim = float(np.mean((est_wht_trim - true_honest_mean) ** 2))

    # Path C: Naive mean under 1x 100x sign-flip (for reference)
    est_naive = np.mean(np.stack(honest + [byz[0]], axis=0), axis=0)
    mse_naive = float(np.mean((est_naive - true_honest_mean) ** 2))

    return {
        "mse_unrotated_int4_median": mse_raw_med,
        "mse_wht_int4_trimmean": mse_wht_trim,
        "wht_vs_unrotated_mse_improvement_x": mse_raw_med / max(mse_wht_trim, 1e-15),
        "mse_naive_mean_single_byz": mse_naive,
    }


def main() -> Dict[str, Any]:
    t0 = time.perf_counter()
    mcfg = ModelConfig()
    model = ResidualLM(mcfg, seed=7)
    dataset = MultiDomainDataset(mcfg, seed=42)

    results: Dict[str, Any] = {
        "model_params": model.n_params,
        "sync_ddp_baseline": {},
        "tau_sweep_adversarial": [],
        "scale_16_regions": [],
        "alie_attack": [],
        "falsifications": {},
        "wan_mfu_roofline": [],
    }

    # 0. Gold-standard SyncDDP baseline (clean, no Byzantine, no disconnects, skew=0.75)
    sync_res = run_experiment(
        RunConfig(algorithm="sync_ddp", n_regions=8, n_rounds=24, inner_steps=10, skew=0.75, n_byzantine=0, disconnect_rate=0.0, tau=0, seed=101),
        model=model,
        dataset=dataset,
    )
    results["sync_ddp_baseline"] = {
        "final_global_loss": sync_res.final_global_loss,
        "worst_domain_loss": sync_res.worst_domain_loss,
        "domain_spread": sync_res.domain_spread,
    }
    print(f"[SyncDDP-8R skew=0.75] global={sync_res.final_global_loss:.4f} nats, worst_domain={sync_res.worst_domain_loss:.4f} nats")

    # 1. Core Frontier #5 Sweep: tau in {1, 2, 3, 4}, skew=0.75, disconnect=0.15, f=2/8 sign_flip_100x
    print("\n--- Sweep 1: 8 Regions, skew=0.75, disconnect=15%, f=2/8 (sign_flip_100x), tau in {1..4} ---")
    for tau in (1, 2, 3, 4):
        for algo in ("byzguard_scaffold_diloco", "geomed_hadamard_diloco", "dc_stream_diloco", "naive_mean_async"):
            res = run_experiment(
                RunConfig(
                    algorithm=algo,
                    n_regions=8,
                    n_rounds=24,
                    inner_steps=10,
                    tau=tau,
                    skew=0.75,
                    disconnect_rate=0.15,
                    n_byzantine=2,
                    byz_attack="sign_flip_100x",
                    seed=101,
                ),
                model=model,
                dataset=dataset,
            )
            entry = {
                "tau": tau,
                "algorithm": algo,
                "final_global_loss": res.final_global_loss,
                "best_global_loss": res.best_global_loss,
                "worst_domain_loss": res.worst_domain_loss,
                "mean_gradient_drift": res.mean_gradient_drift,
                "diverged": res.diverged,
                "comm_reduction_vs_syncddp": res.comm_reduction_vs_syncddp,
            }
            results["tau_sweep_adversarial"].append(entry)
            print(
                f"  tau={tau} | {algo:26s} | loss={res.final_global_loss:7.4f} | worst={res.worst_domain_loss:7.4f} | drift={res.mean_gradient_drift:6.3f} | div={res.diverged}"
            )

    # 2. 16-Region Scale Test: n=16, f=4 (< 16/3), skew=0.75, disconnect=20%, tau=3
    print("\n--- Sweep 2: 16 Regions, tau=3, skew=0.75, disconnect=20%, f=4/16 (sign_flip_100x) ---")
    for algo in ("byzguard_scaffold_diloco", "geomed_hadamard_diloco", "dc_stream_diloco"):
        res = run_experiment(
            RunConfig(
                algorithm=algo,
                n_regions=16,
                n_rounds=24,
                inner_steps=10,
                tau=3,
                skew=0.75,
                disconnect_rate=0.20,
                n_byzantine=4,
                byz_attack="sign_flip_100x",
                seed=202,
            ),
            model=model,
            dataset=dataset,
        )
        results["scale_16_regions"].append(
            {
                "algorithm": algo,
                "final_global_loss": res.final_global_loss,
                "worst_domain_loss": res.worst_domain_loss,
                "diverged": res.diverged,
            }
        )
        print(f"  16R tau=3 | {algo:26s} | loss={res.final_global_loss:7.4f} | worst={res.worst_domain_loss:7.4f} | div={res.diverged}")

    # 3. ALIE Coordinated Attack Test: n=8, f=2, tau=2, skew=0.60, disconnect=15%
    print("\n--- Sweep 3: ALIE Coordinated Attack (n=8, f=2, tau=2, skew=0.60, disc=15%) ---")
    for algo in ("byzguard_scaffold_diloco", "geomed_hadamard_diloco", "dc_stream_diloco"):
        res = run_experiment(
            RunConfig(
                algorithm=algo,
                n_regions=8,
                n_rounds=24,
                inner_steps=10,
                tau=2,
                skew=0.60,
                disconnect_rate=0.15,
                n_byzantine=2,
                byz_attack="alie",
                seed=303,
            ),
            model=model,
            dataset=dataset,
        )
        results["alie_attack"].append(
            {
                "algorithm": algo,
                "final_global_loss": res.final_global_loss,
                "worst_domain_loss": res.worst_domain_loss,
                "diverged": res.diverged,
            }
        )
        print(f"  ALIE tau=2 | {algo:26s} | loss={res.final_global_loss:7.4f} | worst={res.worst_domain_loss:7.4f} | div={res.diverged}")

    # 4. Explicit Falsifications (F1 - F4)
    print("\n--- Explicit Falsifications (F1 - F4) ---")
    # F1: Single 100x sign-flip Byzantine worker on naive arithmetic mean (tau=0, IID, 0% disconnect!)
    f1_naive = run_experiment(
        RunConfig(algorithm="naive_mean_async", n_regions=8, n_rounds=16, inner_steps=10, tau=0, skew=0.0, disconnect_rate=0.0, n_byzantine=1, byz_attack="sign_flip_100x", seed=101),
        model=model,
        dataset=dataset,
    )
    f1_byzguard = run_experiment(
        RunConfig(algorithm="byzguard_scaffold_diloco", n_regions=8, n_rounds=16, inner_steps=10, tau=0, skew=0.0, disconnect_rate=0.0, n_byzantine=1, byz_attack="sign_flip_100x", seed=101),
        model=model,
        dataset=dataset,
    )
    results["falsifications"]["F1_naive_mean_single_byz"] = {
        "naive_mean_loss": f1_naive.final_global_loss,
        "naive_mean_diverged": f1_naive.diverged,
        "byzguard_loss": f1_byzguard.final_global_loss,
        "byzguard_diverged": f1_byzguard.diverged,
    }
    print(f"  F1 (1/8 100x sign-flip): naive_mean={f1_naive.final_global_loss:.4f} (div={f1_naive.diverged}) vs ByzGuard={f1_byzguard.final_global_loss:.4f}")

    # F2: Uncompensated tau=3 and tau=4 DC-StreamDiLoCo under non-IID skew=0.75 (0 Byzantine, 0 disconnects!)
    f2_dc_tau3 = run_experiment(
        RunConfig(algorithm="dc_stream_diloco", n_regions=8, n_rounds=24, inner_steps=10, tau=3, skew=0.75, disconnect_rate=0.0, n_byzantine=0, seed=101),
        model=model,
        dataset=dataset,
    )
    f2_dc_tau4 = run_experiment(
        RunConfig(algorithm="dc_stream_diloco", n_regions=8, n_rounds=24, inner_steps=10, tau=4, skew=0.75, disconnect_rate=0.0, n_byzantine=0, seed=101),
        model=model,
        dataset=dataset,
    )
    f2_bg_tau3 = run_experiment(
        RunConfig(algorithm="byzguard_scaffold_diloco", n_regions=8, n_rounds=24, inner_steps=10, tau=3, skew=0.75, disconnect_rate=0.0, n_byzantine=0, seed=101),
        model=model,
        dataset=dataset,
    )
    f2_bg_tau4 = run_experiment(
        RunConfig(algorithm="byzguard_scaffold_diloco", n_regions=8, n_rounds=24, inner_steps=10, tau=4, skew=0.75, disconnect_rate=0.0, n_byzantine=0, seed=101),
        model=model,
        dataset=dataset,
    )
    results["falsifications"]["F2_uncompensated_high_tau_noniid"] = {
        "dc_stream_tau3_loss": f2_dc_tau3.final_global_loss,
        "dc_stream_tau4_loss": f2_dc_tau4.final_global_loss,
        "byzguard_tau3_loss": f2_bg_tau3.final_global_loss,
        "byzguard_tau4_loss": f2_bg_tau4.final_global_loss,
    }
    print(
        f"  F2 (0 Byz, skew=0.75): DC-Stream tau3={f2_dc_tau3.final_global_loss:.4f}, tau4={f2_dc_tau4.final_global_loss:.4f} "
        f"vs ByzGuard tau3={f2_bg_tau3.final_global_loss:.4f}, tau4={f2_bg_tau4.final_global_loss:.4f}"
    )

    # F3: Dropping slow/disconnected regions completely under asymmetric disconnects + skew=0.85
    f3_drop = run_experiment(
        RunConfig(
            algorithm="drop_disconnect_diloco",
            n_regions=8,
            n_rounds=28,
            inner_steps=10,
            tau=2,
            skew=0.85,
            disconnect_rate=0.25,
            asymmetric_disconnect=True,
            n_byzantine=0,
            seed=404,
        ),
        model=model,
        dataset=dataset,
    )
    f3_byzguard = run_experiment(
        RunConfig(
            algorithm="byzguard_scaffold_diloco",
            n_regions=8,
            n_rounds=28,
            inner_steps=10,
            tau=2,
            skew=0.85,
            disconnect_rate=0.25,
            asymmetric_disconnect=True,
            n_byzantine=0,
            seed=404,
        ),
        model=model,
        dataset=dataset,
    )
    results["falsifications"]["F3_drop_disconnected_bias"] = {
        "drop_global_loss": f3_drop.final_global_loss,
        "drop_worst_domain_loss": f3_drop.worst_domain_loss,
        "drop_domain_spread": f3_drop.domain_spread,
        "byzguard_global_loss": f3_byzguard.final_global_loss,
        "byzguard_worst_domain_loss": f3_byzguard.worst_domain_loss,
        "byzguard_domain_spread": f3_byzguard.domain_spread,
    }
    print(
        f"  F3 (25% asym disc, skew=0.85): Drop worst_domain={f3_drop.worst_domain_loss:.4f} (spread={f3_drop.domain_spread:.4f}) "
        f"vs ByzGuard worst_domain={f3_byzguard.worst_domain_loss:.4f} (spread={f3_byzguard.domain_spread:.4f})"
    )

    # F4: Unrotated INT4 + coord-median (both end-to-end training & +-12 sigma outlier microbench)
    f4_e2e_raw = run_experiment(
        RunConfig(algorithm="unrotated_int4_median", n_regions=8, n_rounds=24, inner_steps=10, tau=2, skew=0.75, disconnect_rate=0.15, n_byzantine=2, byz_attack="sign_flip_100x", seed=101),
        model=model,
        dataset=dataset,
    )
    f4_micro = run_outlier_quant_agg_microbenchmark(seed=2026)
    results["falsifications"]["F4_unrotated_int4_median"] = {
        "unrotated_int4_median_e2e_loss": f4_e2e_raw.final_global_loss,
        "byzguard_e2e_loss": results["tau_sweep_adversarial"][4]["final_global_loss"],  # tau=2 byzguard
        **f4_micro,
    }
    print(
        f"  F4 (Unrotated INT4+Median): e2e={f4_e2e_raw.final_global_loss:.4f}, "
        f"outlier_MSE={f4_micro['mse_unrotated_int4_median']:.6f} vs WHT-INT4+TrimMean={f4_micro['mse_wht_int4_trimmean']:.6f} "
        f"({f4_micro['wht_vs_unrotated_mse_improvement_x']:.2f}x tighter)"
    )

    # 5. Geo-WAN 1G / 10G / 40G MFU & Bandwidth Reduction Roofline (8 & 16 regions)
    print("\n--- Geo-WAN 1G / 10G / 40G MFU Roofline (7B LLM, H=200, G=4, tau=2) ---")
    for spec in GEO_WAN_TOPOLOGIES:
        for method in ("SyncDDP", "DC-StreamDiLoCo-BF16", "ByzGuard-SCAFFOLD-DiLoCo", "GeoMed-Hadamard-DiLoCo"):
            tau_m = 0 if method == "SyncDDP" else (1 if method == "DC-StreamDiLoCo-BF16" else 2)
            wres = simulate_geo_wan_mfu(spec, method=method, H=200, G=4, tau=tau_m)
            results["wan_mfu_roofline"].append(asdict(wres))
            if method in ("SyncDDP", "ByzGuard-SCAFFOLD-DiLoCo", "GeoMed-Hadamard-DiLoCo"):
                print(
                    f"  {spec.name:34s} | {method:24s} | BW-red={wres.wan_bw_reduction_vs_syncddp:6.1f}x | "
                    f"Hide={wres.wan_hiding_pct:5.1f}% | MFU={wres.effective_mfu_pct:5.2f}% | Spdup={wres.speedup_vs_syncddp:6.1f}x"
                )

    elapsed = time.perf_counter() - t0
    results["elapsed_s"] = elapsed
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_path} in {elapsed:.2f}s")
    return results


if __name__ == "__main__":
    main()
