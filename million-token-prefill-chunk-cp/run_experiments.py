"""Run deterministic experiments for million-token-prefill-chunk-cp and save results.json."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from exact_chunk_cp_attn import (
    reference_causal_prefill_with_prefix,
    contiguous_chunk_cp_attention,
    static_global_zigzag_prefix_attention,
    prefix_aware_zigzag_chunk_cp_attention,
    hier2d_prefix_zigzag_chunk_cp_attention,
)
from b200_roofline_sim import (
    B200ClusterSpec,
    ModelSpec,
    analytical_overlap_thresholds,
    simulate_method,
)


def run_parity_suite() -> dict:
    """Verify exact FP64 and FP32 parity across all distributed chunk-CP kernels."""
    rng = np.random.default_rng(42)
    seq_len = 256
    h_q = 8
    h_kv = 4
    d = 16
    cp = 4
    cp_u = 2
    cp_r = 2

    records = []
    max_fp64 = 0.0
    max_fp32 = 0.0

    for dtype_name, dtype in [("float64", np.float64), ("float32", np.float32)]:
        for rho in (0.0, 0.5, 0.75):
            prefix_len = int(seq_len * rho)
            u_len = seq_len - prefix_len
            chunk_size = 32 if u_len >= 64 else u_len

            q_full = rng.standard_normal((seq_len, h_q, d)).astype(dtype)
            k_full = rng.standard_normal((seq_len, h_kv, d)).astype(dtype)
            v_full = rng.standard_normal((seq_len, h_kv, d)).astype(dtype)
            q_suffix = q_full[prefix_len:]

            ref = reference_causal_prefill_with_prefix(q_suffix, k_full, v_full, prefix_len)

            variants = [
                contiguous_chunk_cp_attention(q_suffix, k_full, v_full, prefix_len, cp=cp, chunk_size=chunk_size),
                static_global_zigzag_prefix_attention(q_suffix, k_full, v_full, prefix_len, cp=cp),
                prefix_aware_zigzag_chunk_cp_attention(q_suffix, k_full, v_full, prefix_len, cp=cp, chunk_size=chunk_size),
                hier2d_prefix_zigzag_chunk_cp_attention(
                    q_suffix, k_full, v_full, prefix_len, cp_u=cp_u, cp_r=cp_r, chunk_size=chunk_size, ring_direction="pass_kv"
                ),
                hier2d_prefix_zigzag_chunk_cp_attention(
                    q_suffix, k_full, v_full, prefix_len, cp_u=cp_u, cp_r=cp_r, chunk_size=chunk_size, ring_direction="pass_q"
                ),
                hier2d_prefix_zigzag_chunk_cp_attention(
                    q_suffix, k_full, v_full, prefix_len, cp_u=cp_u, cp_r=cp_r, chunk_size=chunk_size, ring_direction="adaptive"
                ),
            ]

            for res in variants:
                err = float(np.max(np.abs(res.output - ref)))
                if dtype_name == "float64":
                    max_fp64 = max(max_fp64, err)
                else:
                    max_fp32 = max(max_fp32, err)
                records.append({
                    "dtype": dtype_name,
                    "rho": rho,
                    "mode": res.mode,
                    "max_abs_err": err,
                    "imbalance_factor": round(res.imbalance_factor, 6),
                    "active_ranks": res.active_ranks,
                })

    return {
        "max_abs_err_fp64": max_fp64,
        "max_abs_err_fp32": max_fp32,
        "cases": records,
    }


def run_b200_sweeps() -> dict:
    """Run calibrated 8x-64x B200 sweeps over 512K-4M tokens and 0%-80% prefix cache hit rates."""
    hw = B200ClusterSpec()
    model = ModelSpec()
    thresholds = analytical_overlap_thresholds(hw, model)

    methods = [
        "Contiguous-ChunkCP",
        "Static-Global-ZigZag",
        "Pure-Ulysses-GQA8",
        "PrefixAware-ZigZag-ChunkCP",
        "Hier2D-PrefixZigZag-PassKV",
        "Hier2D-PrefixZigZag-ChunkCP",
    ]

    # Sweep 1: Main grid (L in {512K, 1M, 2M, 4M}, rho in {0.0, 0.5, 0.75, 0.8}, CP in {8, 16, 32, 64}, C=32768)
    main_grid = []
    for seq_len in (524_288, 1_048_576, 2_097_152, 4_194_304):
        for rho in (0.0, 0.5, 0.75, 0.8):
            for cp in (8, 16, 32, 64):
                for m in methods:
                    res = simulate_method(m, seq_len=seq_len, prefix_hit_rate=rho, cp=cp, chunk_size=32_768, hw=hw, model=model)
                    main_grid.append({
                        "method": res.method,
                        "seq_len": res.seq_len,
                        "rho": res.prefix_hit_rate,
                        "cp": res.cp,
                        "chunk_size": res.chunk_size,
                        "ttft_s": round(res.ttft_s, 6),
                        "ideal_ttft_s": round(res.ideal_ttft_s, 6),
                        "imbalance_factor": round(res.imbalance_factor, 6),
                        "exposed_comm_pct": round(res.exposed_comm_pct, 3),
                        "alpha_latency_s": round(res.alpha_latency_s, 6),
                        "effective_mfu_pct": round(res.effective_mfu_pct, 3),
                        "kv_hbm_gb_per_gpu": round(res.kv_hbm_gb_per_gpu, 3),
                        "oom": res.oom,
                        "ring_mode": res.ring_mode,
                    })

    # Sweep 2: Chunk-size sweep at L=1M, CP=32, rho=0.0 and rho=0.5 (exposes Dead End 3: C <= 512)
    chunk_sweep = []
    for rho in (0.0, 0.5, 0.8):
        for chunk_size in (256, 512, 2048, 8192, 16384, 32768, 65536):
            for m in ("PrefixAware-ZigZag-ChunkCP", "Hier2D-PrefixZigZag-PassKV", "Hier2D-PrefixZigZag-ChunkCP"):
                res = simulate_method(m, seq_len=1_048_576, prefix_hit_rate=rho, cp=32, chunk_size=chunk_size, hw=hw, model=model)
                chunk_sweep.append({
                    "method": res.method,
                    "rho": rho,
                    "cp": 32,
                    "chunk_size": chunk_size,
                    "ttft_s": round(res.ttft_s, 6),
                    "exposed_comm_pct": round(res.exposed_comm_pct, 3),
                    "alpha_latency_s": round(res.alpha_latency_s, 6),
                    "effective_mfu_pct": round(res.effective_mfu_pct, 3),
                    "ring_mode": res.ring_mode,
                })

    # Sweep 3: Contiguous single-chunk / uncached causal imbalance across CP in {8, 16, 32, 64}
    # At rho=0, full-prefill chunk C=L (or large chunk) shows exact (2 - 1/CP)x straggler imbalance.
    contig_single_chunk = []
    for cp in (8, 16, 32, 64):
        c_res = simulate_method("Contiguous-ChunkCP", seq_len=1_048_576, prefix_hit_rate=0.0, cp=cp, chunk_size=1_048_576, hw=hw, model=model)
        z_res = simulate_method("PrefixAware-ZigZag-ChunkCP", seq_len=1_048_576, prefix_hit_rate=0.0, cp=cp, chunk_size=1_048_576, hw=hw, model=model)
        h_res = simulate_method("Hier2D-PrefixZigZag-ChunkCP", seq_len=1_048_576, prefix_hit_rate=0.0, cp=cp, chunk_size=32_768, hw=hw, model=model)
        contig_single_chunk.append({
            "cp": cp,
            "contiguous_imbalance": round(c_res.imbalance_factor, 6),
            "contiguous_ttft_s": round(c_res.ttft_s, 6),
            "prefix_zigzag_imbalance": round(z_res.imbalance_factor, 6),
            "prefix_zigzag_ttft_s": round(z_res.ttft_s, 6),
            "hier2d_ttft_s": round(h_res.ttft_s, 6),
            "speedup_zigzag_vs_contig": round(c_res.ttft_s / z_res.ttft_s, 4),
        })

    return {
        "hardware": hw.name,
        "model": model.name,
        "analytical_thresholds": {k: round(v, 4) for k, v in thresholds.items()},
        "main_grid": main_grid,
        "chunk_sweep": chunk_sweep,
        "contig_single_chunk": contig_single_chunk,
    }


def main() -> None:
    parity = run_parity_suite()
    sweeps = run_b200_sweeps()
    out = {"parity": parity, "sweeps": sweeps}

    out_path = LAB_DIR / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Parity max_abs_err: fp64={parity['max_abs_err_fp64']:.3e}, fp32={parity['max_abs_err_fp32']:.3e}")
    print("Analytical overlap thresholds (B200 400G IB, GQA-8):", sweeps["analytical_thresholds"])
    print("\n--- Headline: L=2M, CP=32 (4x8 B200), C=32K across rho in {0%, 50%, 75%, 80%} ---")
    for rho in (0.0, 0.5, 0.75, 0.8):
        print(f"\nrho = {int(rho*100)}%:")
        rows = [r for r in sweeps["main_grid"] if r["seq_len"] == 2_097_152 and r["cp"] == 32 and r["rho"] == rho]
        for r in rows:
            oom_s = " [OOM]" if r["oom"] else ""
            print(
                f"  {r['method']:28s} | TTFT={r['ttft_s']:7.3f}s | imb={r['imbalance_factor']:5.3f}x | "
                f"comm={r['exposed_comm_pct']:5.1f}% | MFU={r['effective_mfu_pct']:5.1f}% | "
                f"KV={r['kv_hbm_gb_per_gpu']:5.1f}GB{oom_s} | {r['ring_mode']}"
            )

    print("\n--- Tiny-Chunk Alpha-Latency Wall: L=1M, CP=32, rho=50% ---")
    for r in sweeps["chunk_sweep"]:
        if r["rho"] == 0.5 and r["method"] in ("PrefixAware-ZigZag-ChunkCP", "Hier2D-PrefixZigZag-ChunkCP"):
            print(
                f"  {r['method']:28s} | C={r['chunk_size']:5d} | TTFT={r['ttft_s']:8.3f}s | "
                f"alpha={r['alpha_latency_s']:6.3f}s | comm={r['exposed_comm_pct']:5.1f}% | MFU={r['effective_mfu_pct']:5.1f}%"
            )


if __name__ == "__main__":
    main()
