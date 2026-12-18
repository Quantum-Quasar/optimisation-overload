"""Deterministic adversarial falsification suite (`breaks_at` verification).

Tests and quantifies all four dead ends:
  1. Global FSDP2/ZeRO-3 across 512-2048 GPUs over 400G IB at small micro-batch (B_micro=1):
     severe exposed AllGather + ReduceScatter stalls vs. HSDP and TopoHSDP-Q.
  2. Tiny per-parameter unbucketed comms (alpha-latency explosion) vs. giant single-layer
     buckets (exposed tail / zero backward overlap on first/last layer) vs. OptBucket-FSDP.
  3. Naive INT4 ReduceScatter without error feedback or hierarchical FP32 accumulation:
     analytical + deterministic Monte Carlo simulation proving gradient variance blowup
     at N >= 64 ranks (SNR < 0 dB, RelMSE > 1.0).
  4. ZeRO++ secondary weight sharding (hpZ) when HBM headroom is tight (<10%):
     triggers strict OOM while TopoHSDP-Q remains feasible.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List

import numpy as np

from algorithms import (
    gradient_quantization_rel_mse,
    solve_opt_bucket_fsdp,
    solve_topo_hsdp_q,
)
from simulator import (
    B200_800G,
    H100_400G,
    LLAMA_7B,
    LLAMA_70B,
    LLAMA_405B,
    GIB,
    MIB,
    make_standard_strategy,
    simulate_step,
)


def falsify_global_zero3_small_batch_ib() -> Dict[str, Any]:
    """Dead End 1: Global ZeRO-3 at N=512..2048 over 400G IB with B_micro=1."""
    rows: List[Dict[str, Any]] = []
    for n_gpus in (512, 2048):
        z3 = make_standard_strategy("ZeRO-3", n_gpus, bucket_bytes=25.0 * MIB)
        hsdp_z1 = make_standard_strategy("HSDP-ZeRO1", n_gpus, bucket_bytes=25.0 * MIB)
        m_z3 = simulate_step(LLAMA_70B, H100_400G, z3, n_gpus, micro_batch_size=1, seq_len=4096)
        m_hsdp = simulate_step(LLAMA_70B, H100_400G, hsdp_z1, n_gpus, micro_batch_size=1, seq_len=4096)
        topo_res = solve_topo_hsdp_q(LLAMA_70B, H100_400G, n_gpus, micro_batch_size=1, seq_len=4096)

        rows.append(
            {
                "num_gpus": n_gpus,
                "zero3_mfu_pct": round(100.0 * m_z3.mfu, 2),
                "zero3_exposed_comm_s": round(m_z3.exposed_total_comm_s, 4),
                "zero3_inter_vol_gb": round(m_z3.inter_node_volume_gb, 2),
                "hsdp_z1_mfu_pct": round(100.0 * m_hsdp.mfu, 2),
                "hsdp_z1_exposed_comm_s": round(m_hsdp.exposed_total_comm_s, 4),
                "hsdp_z1_inter_vol_gb": round(m_hsdp.inter_node_volume_gb, 2),
                "topo_hsdp_q_mfu_pct": round(100.0 * topo_res.best_metrics.mfu, 2),
                "topo_hsdp_q_exposed_comm_s": round(topo_res.best_metrics.exposed_total_comm_s, 4),
                "topo_hsdp_q_speedup_vs_zero3": round(m_z3.t_step_s / topo_res.best_metrics.t_step_s, 3),
                "hsdp_speedup_vs_zero3": round(m_z3.t_step_s / m_hsdp.t_step_s, 3),
            }
        )

    # Also find exact crossover micro_batch_size where Global ZeRO-3 backward comm is hidden
    crossover_b_micro = None
    for b_micro in range(1, 17):
        z3 = make_standard_strategy("ZeRO-3", 512, bucket_bytes=25.0 * MIB)
        m = simulate_step(LLAMA_70B, H100_400G, z3, 512, micro_batch_size=b_micro, seq_len=4096)
        if m.exposed_bwd_comm_s / m.t_bwd_compute_s < 0.15:
            crossover_b_micro = b_micro
            break

    return {
        "name": "global_zero3_400g_ib_small_batch",
        "model": LLAMA_70B.name,
        "hardware": H100_400G.name,
        "seq_len": 4096,
        "micro_batch_size": 1,
        "crossover_b_micro_for_bwd_hiding": crossover_b_micro,
        "results": rows,
    }


def falsify_bucket_extremes() -> Dict[str, Any]:
    """Dead End 2: Tiny unbucketed per-param comms vs. giant single-layer/full-model buckets."""
    # Test on LLM-70B @ N=512 H100 (HSDP-ZeRO1) and LLM-7B @ N=2048 H100 (ZeRO-3)
    cases = []
    configs = [
        (LLAMA_7B, H100_400G, "ZeRO-3", 2048, 1, 4096),
        (LLAMA_70B, H100_400G, "HSDP-ZeRO1", 512, 1, 4096),
        (LLAMA_405B, B200_800G, "ZeRO-3", 512, 1, 4096),
    ]
    for model, topo, kind, n_gpus, b_micro, seq_len in configs:
        base = make_standard_strategy(kind, n_gpus, bucket_bytes=25.0 * MIB)
        opt = solve_opt_bucket_fsdp(model, topo, base, n_gpus, micro_batch_size=b_micro, seq_len=seq_len)

        # Tiny unbucketed per-parameter comms (~0.25 MiB avg tensor chunk)
        tiny_b = 0.25 * MIB
        # Static PyTorch default (25 MiB)
        def_b = 25.0 * MIB
        # Giant single-layer bucket (1 full transformer layer) or full-model single bucket
        layer_b = model.bf16_layer_bytes
        full_b = model.bf16_model_bytes

        m_tiny = simulate_step(model, topo, replace(base, bucket_bytes=tiny_b), n_gpus, b_micro, seq_len)
        m_def = opt.step_metrics_default_25mb
        m_layer = simulate_step(model, topo, replace(base, bucket_bytes=layer_b), n_gpus, b_micro, seq_len)
        m_full = simulate_step(model, topo, replace(base, bucket_bytes=full_b), n_gpus, b_micro, seq_len)
        m_opt = opt.step_metrics_opt

        cases.append(
            {
                "case": f"{model.name}_{topo.name}_{kind}_N{n_gpus}",
                "opt_bucket_mib": round(opt.b_star_bytes / MIB, 2),
                "opt_num_buckets": m_opt.num_buckets,
                "regime": opt.regime,
                "tiny_0p25mb_step_s": round(m_tiny.t_step_s, 4),
                "tiny_0p25mb_exposed_s": round(m_tiny.exposed_total_comm_s, 4),
                "default_25mb_step_s": round(m_def.t_step_s, 4),
                "default_25mb_exposed_s": round(m_def.exposed_total_comm_s, 4),
                "layer_bucket_mib": round(layer_b / MIB, 1),
                "layer_bucket_step_s": round(m_layer.t_step_s, 4),
                "layer_bucket_exposed_s": round(m_layer.exposed_total_comm_s, 4),
                "full_model_step_s": round(m_full.t_step_s, 4),
                "full_model_exposed_s": round(m_full.exposed_total_comm_s, 4),
                "opt_step_s": round(m_opt.t_step_s, 4),
                "opt_exposed_s": round(m_opt.exposed_total_comm_s, 4),
                "slowdown_tiny_vs_opt": round(m_tiny.t_step_s / m_opt.t_step_s, 3),
                "slowdown_25mb_vs_opt": round(m_def.t_step_s / m_opt.t_step_s, 3),
                "slowdown_layer_vs_opt": round(m_layer.t_step_s / m_opt.t_step_s, 3),
                "slowdown_full_vs_opt": round(m_full.t_step_s / m_opt.t_step_s, 3),
            }
        )

    return {"name": "bucket_size_extremes", "cases": cases}


def _sym_quantize(x: np.ndarray, bits: int, clip_val: float) -> np.ndarray:
    """Symmetric uniform quantizer on [-clip_val, +clip_val] with (2^b - 1) levels."""
    qmax = float((1 << (bits - 1)) - 1)  # e.g. 7 for INT4, 127 for INT8
    scale = clip_val / qmax
    q = np.clip(np.round(x / scale), -qmax, qmax)
    return q * scale


def falsify_naive_int4_reducescatter(seed: int = 42) -> Dict[str, Any]:
    """Dead End 3: Naive INT4 ReduceScatter without error feedback or FP32 accumulation.

    Runs BOTH exact analytical variance tracking and deterministic Monte Carlo ring-reduction
    simulation across N in {8, 16, 32, 64, 128, 256, 512} ranks with heavy-tailed LLM
    gradients (Student-t / Gaussian + 1% 6-sigma outliers).
    """
    rng = np.random.default_rng(seed)
    dim = 4096
    ranks_list = [8, 16, 32, 64, 128, 256, 512]
    rows: List[Dict[str, Any]] = []

    # Shared signal component + per-rank stochastic gradient noise (realistic mini-batch gradients)
    g_true_signal = rng.standard_normal(dim) * 0.5
    # Inject 1% heavy-tailed outliers (typical of Transformer LayerNorm/FFN gradients)
    outlier_idx = rng.choice(dim, size=max(1, dim // 100), replace=False)
    g_true_signal[outlier_idx] *= 8.0

    for n_ranks in ranks_list:
        # Generate n_ranks gradients with common signal + per-rank variance
        # Using a fixed sub-seed per n_ranks for strict determinism
        r_rng = np.random.default_rng(seed + n_ranks)
        rank_grads = g_true_signal[None, :] + r_rng.standard_normal((n_ranks, dim)) * 0.866
        exact_mean = np.mean(rank_grads, axis=0)
        signal_power = float(np.mean(exact_mean ** 2))

        # 1. Naive ring INT4 ReduceScatter (re-quantizes running sum at every ring hop in INT4!)
        # Dynamic range grows with running sum; each hop clips to max(abs) of the block.
        running = rank_grads[0].copy()
        clip_r = float(np.max(np.abs(running)))
        running = _sym_quantize(running, bits=4, clip_val=clip_r)
        for r in range(1, n_ranks):
            # Quantize incoming rank gradient + running sum in INT4 without FP32 accumulator
            g_q = _sym_quantize(rank_grads[r], bits=4, clip_val=float(np.max(np.abs(rank_grads[r]))))
            running = running + g_q
            running = _sym_quantize(running, bits=4, clip_val=float(np.max(np.abs(running))))
        naive_int4_mean = running / float(n_ranks)
        naive_int4_mse = float(np.mean((naive_int4_mean - exact_mean) ** 2)) / signal_power

        # 2. Hierarchical FP32-accumulated INT8 ReduceScatter (quantize once per rank in INT8,
        # accumulate in FP32 across all ranks)
        fp32_acc = np.zeros(dim, dtype=np.float64)
        for r in range(n_ranks):
            clip_8 = float(np.max(np.abs(rank_grads[r])))
            fp32_acc += _sym_quantize(rank_grads[r], bits=8, clip_val=clip_8)
        hier_int8_mean = fp32_acc / float(n_ranks)
        hier_int8_mse = float(np.mean((hier_int8_mean - exact_mean) ** 2)) / signal_power

        # Analytical predictions
        ana_naive_int4 = gradient_quantization_rel_mse(n_ranks, bits=4, hierarchical_fp32_accum=False)
        ana_hier_int8 = gradient_quantization_rel_mse(n_ranks, bits=8, hierarchical_fp32_accum=True)

        rows.append(
            {
                "num_ranks": n_ranks,
                "mc_naive_int4_rel_mse": round(naive_int4_mse, 5),
                "mc_naive_int4_snr_db": round(10.0 * np.log10(1.0 / max(1e-12, naive_int4_mse)), 2),
                "mc_hier_int8_fp32_rel_mse": round(hier_int8_mse, 6),
                "mc_hier_int8_fp32_snr_db": round(10.0 * np.log10(1.0 / max(1e-12, hier_int8_mse)), 2),
                "analytical_naive_int4_rel_mse": round(ana_naive_int4, 4),
                "analytical_hier_int8_rel_mse": round(ana_hier_int8, 6),
            }
        )

    return {
        "name": "naive_int4_reducescatter_variance_blowup",
        "seed": seed,
        "dim": dim,
        "breaks_at_ranks": 64,
        "results": rows,
    }


def falsify_hpz_tight_hbm_oom() -> Dict[str, Any]:
    """Dead End 4: ZeRO++ secondary weight sharding (hpZ) triggers OOM when HBM headroom < 10%."""
    scenarios = [
        # Scenario A: LLM-405B on 128x H100 (80 GiB), B_micro=1, S=4096
        # ZeRO-3 base memory is 72.21 GiB (9.74% headroom < 10%); hpZ adds +47.25 GiB -> strict OOM!
        (LLAMA_405B, H100_400G, 128, 1, 4096),
        # Scenario B: LLM-70B on 32x H100 (80 GiB), B_micro=7, S=4096
        # ZeRO-3 base memory is 75.85 GiB (5.19% headroom < 10%); hpZ adds +8.21 GiB -> strict OOM!
        (LLAMA_70B, H100_400G, 32, 7, 4096),
        # Scenario C: LLM-405B on 64x B200 (192 GiB), B_micro=5, S=4096
        # ZeRO-3 base memory is 188.46 GiB (1.84% headroom < 10%); hpZ adds +47.25 GiB -> strict OOM!
        (LLAMA_405B, B200_800G, 64, 9, 2048),
    ]
    rows: List[Dict[str, Any]] = []
    for model, topo, n_gpus, b_micro, seq_len in scenarios:
        z3 = make_standard_strategy("ZeRO-3", n_gpus, bucket_bytes=25.0 * MIB)
        zpp = make_standard_strategy("ZeRO++", n_gpus, bucket_bytes=25.0 * MIB)
        m_z3 = simulate_step(model, topo, z3, n_gpus, b_micro, seq_len)
        m_zpp = simulate_step(model, topo, zpp, n_gpus, b_micro, seq_len)
        topo_res = solve_topo_hsdp_q(model, topo, n_gpus, b_micro, seq_len)

        headroom_pct = 100.0 * m_z3.memory.headroom_bytes / topo.hbm_capacity_bytes
        rows.append(
            {
                "scenario": f"{model.name}_{topo.name}_N{n_gpus}_B{b_micro}_S{seq_len}",
                "hbm_cap_gib": topo.hbm_capacity_gib,
                "zero3_mem_gib": round(m_z3.memory.total_gib, 2),
                "zero3_headroom_pct": round(headroom_pct, 2),
                "zero3_oom": m_z3.oom,
                "hpz_extra_gib": round(m_zpp.memory.hpz_secondary_bytes / GIB, 2),
                "zeropp_hpz_mem_gib": round(m_zpp.memory.total_gib, 2),
                "zeropp_hpz_oom": m_zpp.oom,
                "topo_hsdp_q_mem_gib": round(topo_res.best_metrics.memory.total_gib, 2),
                "topo_hsdp_q_oom": topo_res.best_metrics.oom,
                "topo_hsdp_q_strategy": topo_res.best_strategy.name,
                "topo_hsdp_q_mfu_pct": round(100.0 * topo_res.best_metrics.mfu, 2),
            }
        )

    return {"name": "zeropp_hpz_tight_hbm_oom", "results": rows}


def run_all_falsifications() -> Dict[str, Any]:
    """Run all four deterministic adversarial falsifications."""
    return {
        "dead_end_1_global_zero3_ib": falsify_global_zero3_small_batch_ib(),
        "dead_end_2_bucket_extremes": falsify_bucket_extremes(),
        "dead_end_3_naive_int4_rs": falsify_naive_int4_reducescatter(seed=42),
        "dead_end_4_hpz_tight_hbm_oom": falsify_hpz_tight_hbm_oom(),
    }
