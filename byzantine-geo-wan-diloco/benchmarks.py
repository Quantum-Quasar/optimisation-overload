"""
Deterministic benchmark suite for `byzantine-geo-wan-diloco`.

Runs the full comparison matrix across:
  1. Staleness sweep: tau in {1, 2, 4, 8}
  2. Non-IID skew sweep: skew in {0.0, 0.4, 0.6, 0.7}
  3. Byzantine fraction sweep: f/n in {0.10, 0.25, 0.40, 0.51}
  4. Combined stress test: tau=4, skew=0.6, byz=0.25, disconnect=0.20 across
     sign_flip, scaled_attack, and label_flip
  5. Component ablations (no damping, no SCAFFOLD, no reputation gating)
  6. Geo-WAN wall-clock & multi-round bandwidth hiding comparison
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict

# Allow running both as `python3 byzantine-geo-wan-diloco/benchmarks.py` and as a module
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from algorithms import SimConfig, run_simulation, simulate_wan_wallclock  # noqa: E402


def run_all_benchmarks(seed: int = 42) -> Dict[str, Any]:
    """Execute the full deterministic benchmark suite and return structured results."""
    t0 = time.perf_counter()

    # 1. Staleness sweep (IID, 0% Byzantine)
    staleness_results: Dict[int, Dict[str, Any]] = {}
    for tau in [1, 2, 4, 8]:
        staleness_results[tau] = {}
        for m in ["dc_stream_diloco", "unweighted_async", "coord_median", "byzguard_delay_diloco"]:
            res = run_simulation(SimConfig(method=m, tau=tau, skew=0.0, byz_frac=0.0, seed=seed))
            staleness_results[tau][m] = res

    # 2. Non-IID skew sweep (tau=1, 0% Byzantine)
    skew_results: Dict[float, Dict[str, Any]] = {}
    for skew in [0.0, 0.4, 0.6, 0.7]:
        skew_results[skew] = {}
        for m in ["dc_stream_diloco", "coord_median", "unweighted_async", "byzguard_delay_diloco"]:
            res = run_simulation(SimConfig(method=m, tau=1, skew=skew, byz_frac=0.0, seed=seed))
            skew_results[skew][m] = res

    # 3. Byzantine fraction sweep (tau=2, skew=0.4, sign_flip)
    byz_results: Dict[float, Dict[str, Any]] = {}
    for bf in [0.10, 0.25, 0.40, 0.51]:
        byz_results[bf] = {}
        for m in [
            "sync_ddp",
            "dc_stream_diloco",
            "coord_median",
            "unweighted_async",
            "byzguard_delay_diloco",
        ]:
            res = run_simulation(
                SimConfig(
                    method=m,
                    tau=2,
                    skew=0.4,
                    byz_frac=bf,
                    attack="sign_flip",
                    seed=seed,
                )
            )
            byz_results[bf][m] = res

    # 4. Combined stress test (tau=4, skew=0.6, byz=0.25, disconnect=0.20)
    stress_results: Dict[str, Dict[str, Any]] = {}
    for atk in ["sign_flip", "scaled_attack", "label_flip"]:
        stress_results[atk] = {}
        for m in ["dc_stream_diloco", "coord_median", "unweighted_async", "byzguard_delay_diloco"]:
            res = run_simulation(
                SimConfig(
                    method=m,
                    tau=4,
                    skew=0.6,
                    byz_frac=0.25,
                    attack=atk,
                    disconnect_prob=0.20,
                    seed=seed,
                )
            )
            stress_results[atk][m] = res

    # 5. Component ablations at combined stress (sign_flip)
    ablation_results = {
        "full": stress_results["sign_flip"]["byzguard_delay_diloco"],
        "no_damping": run_simulation(
            SimConfig(
                method="byzguard_delay_diloco",
                tau=4,
                skew=0.6,
                byz_frac=0.25,
                attack="sign_flip",
                disconnect_prob=0.20,
                use_damping=False,
                seed=seed,
            )
        ),
        "no_scaffold": run_simulation(
            SimConfig(
                method="byzguard_delay_diloco",
                tau=4,
                skew=0.6,
                byz_frac=0.25,
                attack="sign_flip",
                disconnect_prob=0.20,
                use_scaffold=False,
                seed=seed,
            )
        ),
        "no_reputation": run_simulation(
            SimConfig(
                method="byzguard_delay_diloco",
                tau=4,
                skew=0.6,
                byz_frac=0.25,
                attack="sign_flip",
                disconnect_prob=0.20,
                use_reputation=False,
                seed=seed,
            )
        ),
    }

    # 6. Geo-WAN wall-clock comparisons (1 Gbps INT8 and 1 Gbps INT4)
    wan_1g_int8 = simulate_wan_wallclock(
        model_params_b=7.0,
        bytes_per_param=1.0,
        wan_bw_gbps=1.0,
        wan_rtt_ms=180.0,
        step_comp_s=0.25,
        H=100,
        total_rounds=40,
        disconnect_prob=0.20,
    )
    wan_1g_int4 = simulate_wan_wallclock(
        model_params_b=7.0,
        bytes_per_param=0.5,
        wan_bw_gbps=1.0,
        wan_rtt_ms=180.0,
        step_comp_s=0.25,
        H=100,
        total_rounds=40,
        disconnect_prob=0.20,
    )

    elapsed_s = time.perf_counter() - t0
    return {
        "staleness": staleness_results,
        "skew": skew_results,
        "byzantine": byz_results,
        "stress": stress_results,
        "ablations": ablation_results,
        "wan_1g_int8": wan_1g_int8,
        "wan_1g_int4": wan_1g_int4,
        "elapsed_s": elapsed_s,
    }


def main() -> None:
    res = run_all_benchmarks(seed=42)
    print(f"Completed full benchmark matrix in {res['elapsed_s']:.2f}s")

    print("\n[1] Staleness Sweep (IID, f=0)")
    for tau, row in res["staleness"].items():
        parts = [f"{m}={r.final_loss:.4f}" for m, r in row.items()]
        print(f"  tau={tau}: " + " | ".join(parts))

    print("\n[2] Non-IID Skew Sweep (tau=1, f=0)")
    for skew, row in res["skew"].items():
        parts = [f"{m}={r.final_loss:.4f}(min={r.minority_final_err:.3f})" for m, r in row.items()]
        print(f"  skew={skew:.1f}: " + " | ".join(parts))

    print("\n[3] Byzantine Sweep (tau=2, skew=0.4, sign_flip)")
    for bf, row in res["byzantine"].items():
        parts = [f"{m}={r.final_loss:.4f}" for m, r in row.items()]
        print(f"  f/n={bf:.2f}: " + " | ".join(parts))

    print("\n[4] Combined Stress (tau=4, skew=0.6, f/n=0.25, disconnect=0.20)")
    for atk, row in res["stress"].items():
        parts = [
            f"{m}={r.final_loss:.4f}(min={r.minority_final_err:.2f})"
            for m, r in row.items()
        ]
        print(f"  {atk:13s}: " + " | ".join(parts))

    print("\n[5] Geo-WAN Wall-Clock (7B LLM, 1 Gbps, 180ms RTT, 20% disconnects)")
    for label, wan in [("INT8 (1B/p)", res["wan_1g_int8"]), ("INT4 (0.5B/p)", res["wan_1g_int4"])]:
        print(f"  {label}:")
        for m, w in wan.items():
            print(
                f"    {m:22s}: wall={w.total_wall_s:8.1f}s | hiding={w.wan_hiding_pct:5.1f}% | "
                f"MFU={w.effective_mfu_pct:5.1f}% | speedup={w.speedup_vs_sync_ddp:6.2f}x"
            )


if __name__ == "__main__":
    main()
