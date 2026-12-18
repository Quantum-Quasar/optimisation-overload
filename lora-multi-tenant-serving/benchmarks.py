"""Deterministic benchmark suite across A in {10,100,1000,5000}, Zipf s in {0.0,0.8,1.2,1.6}, H100/B200."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Any, Dict, List

from models import (
    B200_SXM,
    H100_SXM5,
    LLAMA3_70B,
    LLAMA3_8B,
    generate_heterogeneous_ranks,
    lora_arithmetic_intensity,
    merged_hbm_oom_threshold,
    padding_waste_ratio,
    zipf_probabilities,
)
from exact_sgmv import run_exact_sgmv_parity_suite
from serving_sim import (
    ServingConfig,
    generate_request_trace,
    run_belady_cyclic_thrashing_probe,
    simulate_policy,
)


def run_all_benchmarks(save_path: str | None = None) -> Dict[str, Any]:
    """Run all required sweeps, parity checks, and adversarial falsifications deterministically."""
    results: Dict[str, Any] = {}

    # 1. Exact-SGMV-Ref numerical parity suite (FP64 < 1e-13 + FP16 +-12 sigma)
    results["exact_sgmv_parity"] = run_exact_sgmv_parity_suite(
        d_in=256, d_out=256, num_adapters=16, batch_size=128, seed=42
    )

    # 2. Analytical HBM OOM thresholds (Falsification #1: Weight-merged static LoRA)
    oom_table = {}
    for gpu_key, gpu in [("H100", H100_SXM5), ("B200", B200_SXM)]:
        for model_key, model in [("Llama-3-8B", LLAMA3_8B), ("Llama-3-70B", LLAMA3_70B)]:
            for dtype_name, dtype_b in [("BF16", 2), ("FP8", 1)]:
                max_fit, copy_gb = merged_hbm_oom_threshold(gpu, model, dtype_b)
                r16_mb = model.lora_mb(16, dtype_b)
                oom_table[f"{gpu_key}_{model_key}_{dtype_name}"] = {
                    "base_copy_gb": round(copy_gb, 3),
                    "max_merged_adapters_fit": max_fit,
                    "oom_at_A": max_fit + 1,
                    "lora_r16_mb": round(r16_mb, 2),
                    "shared_base_1000_r16_gb": round(copy_gb + 1000 * r16_mb / 1e3, 2),
                }
    results["hbm_oom_analysis"] = oom_table

    # 3. Analytical Heterogeneous Padding Waste (Falsification #2)
    ranks_1000 = generate_heterogeneous_ranks(1000, seed=49)
    pad_analysis = {
        "pure_r8_padded_to_r64_waste_x": 64.0 / 8.0,
        "pure_r16_padded_to_r64_waste_x": 64.0 / 16.0,
        "mixed_uniform_dist_waste_x": round(padding_waste_ratio(ranks_1000), 4),
    }
    for s in (0.0, 0.8, 1.2, 1.6):
        w = zipf_probabilities(1000, s)
        pad_analysis[f"zipf_s_{s}_waste_x"] = round(padding_waste_ratio(ranks_1000, w), 4)
    results["padding_waste_analysis"] = pad_analysis

    # 4. Arithmetic Intensity lift: B_adapter = 1 -> 16 -> 64 (Llama-3-8B & 70B)
    ai_sweep = {}
    for model_key, model in [("Llama-3-8B", LLAMA3_8B), ("Llama-3-70B", LLAMA3_70B)]:
        ai_sweep[model_key] = {}
        for r in (8, 16, 32, 64):
            ai_sweep[model_key][f"r{r}"] = {
                f"B{b}": round(lora_arithmetic_intensity(model, r, b, dtype_bytes=2), 3)
                for b in (1, 4, 16, 32, 64)
            }
    results["arithmetic_intensity_sweep"] = ai_sweep

    # 5. Main multi-tenant serving sweep: A in {10, 100, 1000, 5000}, s in {0.0, 0.8, 1.2, 1.6}
    # High-load serving on H100 (Llama-3-8B BF16, 4 GB adapter pool, 2500 rps)
    # and B200 (Llama-3-70B BF16, 16 GB adapter pool, 600 rps).
    policies = [
        "merged_static",
        "per_request_unbatched",
        "punica_sgmv",
        "slora_unified",
        "rank_coalesce_lora",
    ]
    h100_sweep: List[Dict[str, Any]] = []
    for num_adapters in (10, 100, 1000, 5000):
        for skew in (0.0, 0.8, 1.2, 1.6):
            cfg = ServingConfig(
                gpu=H100_SXM5,
                model=LLAMA3_8B,
                num_adapters=num_adapters,
                zipf_skew=skew,
                num_requests=2000,
                arrival_rate_rps=2500.0,
                max_batch_tokens=64,
                adapter_pool_gb=4.0,
                dtype_bytes=2,
                slo_wait_slack_ms=10.0,
                seed=42,
            )
            trace = generate_request_trace(cfg)
            row: Dict[str, Any] = {"A": num_adapters, "zipf_s": skew, "policies": {}}
            for pol in policies:
                m = simulate_policy(cfg, pol, trace)
                row["policies"][pol] = asdict(m)
            h100_sweep.append(row)
    results["h100_llama8b_sweep"] = h100_sweep

    b200_sweep: List[Dict[str, Any]] = []
    for num_adapters in (10, 100, 1000, 5000):
        for skew in (0.0, 0.8, 1.2, 1.6):
            cfg = ServingConfig(
                gpu=B200_SXM,
                model=LLAMA3_70B,
                num_adapters=num_adapters,
                zipf_skew=skew,
                num_requests=1500,
                arrival_rate_rps=600.0,
                max_batch_tokens=64,
                adapter_pool_gb=16.0,
                dtype_bytes=2,
                slo_wait_slack_ms=15.0,
                seed=42,
            )
            trace = generate_request_trace(cfg)
            row = {"A": num_adapters, "zipf_s": skew, "policies": {}}
            for pol in policies:
                m = simulate_policy(cfg, pol, trace)
                row["policies"][pol] = asdict(m)
            b200_sweep.append(row)
    results["b200_llama70b_sweep"] = b200_sweep

    # 6. Adversarial Falsification #3: Unbounded affinity batching under flat s=0.0, A=1000
    cfg_unbounded = ServingConfig(
        gpu=H100_SXM5,
        model=LLAMA3_8B,
        num_adapters=1000,
        zipf_skew=0.0,
        num_requests=1500,
        arrival_rate_rps=400.0,
        max_batch_tokens=64,
        adapter_pool_gb=4.0,
        dtype_bytes=2,
        slo_wait_slack_ms=15.0,
        affinity_target_batch=16,
        ttft_slo_ms=500.0,
        seed=42,
    )
    trace_unb = generate_request_trace(cfg_unbounded)
    m_unb = simulate_policy(cfg_unbounded, "unbounded_affinity", trace_unb)
    m_rc = simulate_policy(cfg_unbounded, "rank_coalesce_lora", trace_unb)
    m_sl = simulate_policy(cfg_unbounded, "slora_unified", trace_unb)
    results["falsification_unbounded_affinity"] = {
        "unbounded_affinity": asdict(m_unb),
        "rank_coalesce_lora_bounded": asdict(m_rc),
        "slora_unified": asdict(m_sl),
        "p99_ttft_blowup_x": round(m_unb.p99_ttft_ms / max(1e-6, m_rc.p99_ttft_ms), 2),
    }

    # 7. Adversarial Falsification #4: Belady/cyclic LRU thrashing vs. CSF-Pin
    results["falsification_lru_thrashing_h100_8b"] = run_belady_cyclic_thrashing_probe(
        H100_SXM5, LLAMA3_8B, pool_adapters=16, rank=32, cycles=50
    )
    results["falsification_lru_thrashing_b200_70b"] = run_belady_cyclic_thrashing_probe(
        B200_SXM, LLAMA3_70B, pool_adapters=16, rank=32, cycles=50
    )

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "results", "benchmark_summary.json")
    res = run_all_benchmarks(save_path=out_path)
    p = res["exact_sgmv_parity"]
    print(f"Exact-SGMV FP64 max err vs merged:   {p['fp64_max_abs_err_sgmv_vs_merged']:.3e}")
    print(f"Exact-SGMV FP64 max err vs unmerged: {p['fp64_max_abs_err_sgmv_vs_unmerged']:.3e}")
    print(f"Exact-SGMV FP64 12-sigma max err:    {p['fp64_adversarial_12sigma_max_abs_err']:.3e}")
    for label, key in [("H100 Llama-3-8B (2500 rps, 4GB pool)", "h100_llama8b_sweep"),
                       ("B200 Llama-3-70B (600 rps, 16GB pool)", "b200_llama70b_sweep")]:
        print(f"\n=== {label} ===")
        for row in res[key]:
            if row["A"] in (1000, 5000) and row["zipf_s"] in (0.0, 1.2, 1.6):
                pn = row["policies"]["punica_sgmv"]
                sl = row["policies"]["slora_unified"]
                rc = row["policies"]["rank_coalesce_lora"]
                sp_sl = rc["throughput_tok_s"] / max(1e-6, sl["throughput_tok_s"])
                sp_pn = rc["throughput_tok_s"] / max(1e-6, pn["throughput_tok_s"])
                print(
                    f"  A={row['A']:4d} s={row['zipf_s']:.1f} | "
                    f"Punica {pn['throughput_tok_s']:6.1f} (hit {pn['cache_hit_rate']*100:4.1f}%) | "
                    f"S-LoRA {sl['throughput_tok_s']:6.1f} (hit {sl['cache_hit_rate']*100:4.1f}%) | "
                    f"RankCoalesce {rc['throughput_tok_s']:6.1f} (hit {rc['cache_hit_rate']*100:4.1f}%, B_ad={rc['mean_adapter_batch']:4.2f}, "
                    f"vs S-LoRA {sp_sl:.2f}x, vs Punica {sp_pn:.2f}x)"
                )
