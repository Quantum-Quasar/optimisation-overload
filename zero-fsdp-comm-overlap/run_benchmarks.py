"""Deterministic multi-node benchmark sweep across N in {8, 32, 128, 512, 2048} GPUs.

Benchmarks DDP, ZeRO-1, ZeRO-2, FSDP2/ZeRO-3, HSDP, HSDP-ZeRO1, ZeRO++,
OptBucket-FSDP, and TopoHSDP-Q on H100 (400G IB) and B200 (800G IB) for
7B, 70B, and 405B LLMs, plus all 4 adversarial falsifications.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algorithms import solve_opt_bucket_fsdp, solve_topo_hsdp_q
from falsification import run_all_falsifications
from simulator import (
    B200_800G,
    H100_400G,
    LLAMA_7B,
    LLAMA_70B,
    LLAMA_405B,
    MIB,
    make_standard_strategy,
    simulate_step,
)


def run_strategy_matrix() -> List[Dict[str, Any]]:
    """Run canonical strategy comparison across cluster scales, hardware, and model sizes."""
    configs = [
        # (model, topo, num_gpus, micro_batch_size, seq_len)
        (LLAMA_7B, H100_400G, 8, 2, 4096),
        (LLAMA_7B, H100_400G, 32, 2, 4096),
        (LLAMA_7B, H100_400G, 128, 1, 4096),
        (LLAMA_7B, H100_400G, 512, 1, 4096),
        (LLAMA_7B, H100_400G, 2048, 1, 4096),
        (LLAMA_70B, H100_400G, 32, 1, 4096),
        (LLAMA_70B, H100_400G, 128, 1, 4096),
        (LLAMA_70B, H100_400G, 512, 1, 4096),
        (LLAMA_70B, H100_400G, 2048, 1, 4096),
        (LLAMA_405B, H100_400G, 128, 1, 4096),
        (LLAMA_405B, H100_400G, 512, 1, 4096),
        (LLAMA_405B, H100_400G, 2048, 1, 4096),
        (LLAMA_70B, B200_800G, 8, 2, 4096),
        (LLAMA_70B, B200_800G, 128, 1, 4096),
        (LLAMA_70B, B200_800G, 512, 1, 4096),
        (LLAMA_405B, B200_800G, 128, 1, 4096),
        (LLAMA_405B, B200_800G, 512, 1, 4096),
        (LLAMA_405B, B200_800G, 2048, 1, 4096),
    ]

    baselines = ["DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3", "HSDP", "HSDP-ZeRO1", "ZeRO++"]
    rows: List[Dict[str, Any]] = []

    for model, topo, n_gpus, b_micro, seq_len in configs:
        entry: Dict[str, Any] = {
            "model": model.name,
            "hardware": topo.name,
            "num_gpus": n_gpus,
            "micro_batch_size": b_micro,
            "seq_len": seq_len,
            "baselines": {},
        }
        best_base_mfu = 0.0
        best_base_name = "NONE"

        for kind in baselines:
            strat = make_standard_strategy(kind, n_gpus, bucket_bytes=25.0 * MIB)
            m = simulate_step(model, topo, strat, n_gpus, b_micro, seq_len)
            entry["baselines"][kind] = {
                "oom": m.oom,
                "mem_gib": round(m.memory.total_gib, 2),
                "t_step_s": round(m.t_step_s, 4),
                "exposed_comm_s": round(m.exposed_total_comm_s, 4),
                "inter_vol_gb": round(m.inter_node_volume_gb, 2),
                "mfu_pct": 0.0 if m.oom else round(100.0 * m.mfu, 2),
            }
            if not m.oom and m.mfu > best_base_mfu:
                best_base_mfu = m.mfu
                best_base_name = kind

        # Novel Algorithm 1: OptBucket-FSDP applied to FSDP2/ZeRO-3
        z3_strat = make_standard_strategy("ZeRO-3", n_gpus, bucket_bytes=25.0 * MIB)
        opt_b = solve_opt_bucket_fsdp(model, topo, z3_strat, n_gpus, b_micro, seq_len)
        entry["opt_bucket_zero3"] = {
            "b_star_mib": round(opt_b.b_star_bytes / MIB, 2),
            "regime": opt_b.regime,
            "t_step_s": round(opt_b.step_metrics_opt.t_step_s, 4),
            "t_step_25mb_s": round(opt_b.step_metrics_default_25mb.t_step_s, 4),
            "speedup_vs_25mb": round(opt_b.step_speedup_vs_25mb, 4),
            "exposed_bwd_opt_s": round(opt_b.exposed_opt_s, 4),
            "exposed_bwd_25mb_s": round(opt_b.exposed_default_25mb_s, 4),
            "mfu_pct": round(100.0 * opt_b.step_metrics_opt.mfu, 2),
            "oom": opt_b.step_metrics_opt.oom,
        }

        # Novel Algorithm 2: TopoHSDP-Q
        topo_res = solve_topo_hsdp_q(model, topo, n_gpus, b_micro, seq_len)
        entry["topo_hsdp_q"] = {
            "strategy": topo_res.best_strategy.name,
            "s_intra": topo_res.best_strategy.s_intra,
            "s_inter": topo_res.best_strategy.s_inter,
            "s_opt": topo_res.best_strategy.s_opt_total,
            "ag_bits": topo_res.best_strategy.ag_bits,
            "rs_bits": topo_res.best_strategy.rs_bits,
            "hpz": topo_res.best_strategy.hpz_secondary,
            "b_star_mib": round(topo_res.best_bucket_result.b_star_bytes / MIB, 2),
            "mem_gib": round(topo_res.best_metrics.memory.total_gib, 2),
            "t_step_s": round(topo_res.best_metrics.t_step_s, 4),
            "exposed_comm_s": round(topo_res.best_metrics.exposed_total_comm_s, 4),
            "inter_vol_gb": round(topo_res.best_metrics.inter_node_volume_gb, 2),
            "mfu_pct": round(100.0 * topo_res.best_metrics.mfu, 2),
            "grad_rel_mse": round(topo_res.grad_rel_mse, 6),
            "best_baseline_name": best_base_name,
            "best_baseline_mfu_pct": round(100.0 * best_base_mfu, 2),
            "mfu_gain_over_best_baseline_pp": round(100.0 * (topo_res.best_metrics.mfu - best_base_mfu), 2),
            "oom": topo_res.best_metrics.oom,
        }

        rows.append(entry)

    return rows


def main() -> None:
    out = {
        "strategy_matrix": run_strategy_matrix(),
        "falsifications": run_all_falsifications(),
    }
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path} ({len(out['strategy_matrix'])} matrix configs + 4 falsifications).")


if __name__ == "__main__":
    main()
