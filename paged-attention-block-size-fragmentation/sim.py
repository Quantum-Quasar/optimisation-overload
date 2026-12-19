"""Deterministic simulator for PagedAttention Block-Size Fragmentation vs Coalescing (`OptPage-BlockSize`).

Evaluates block sizes B_blk in {4, 8, 16, 32, 64, 128} against Contiguous Pre-Allocation
across realistic bimodal (short chat + long RAG/reasoning) and log-normal sequence-length
distributions on an H100-class GPU (Llama-3-70B TP=4: 35 GB model weights/GPU, 40 GB KV pool,
HBM3 3.35 TB/s, 128B cache lines).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import numpy as np

DEFAULT_SEED = 20261218
BLOCK_SIZES = [4, 8, 16, 32, 64, 128]


@dataclass(frozen=True)
class ModelGPUConfig:
    n_layers: int = 80                  # Llama-3-70B style
    n_kv_heads_tp: int = 2              # GQA-8 sharded across TP=4 -> 2 KV heads/GPU
    head_dim: int = 128
    bytes_per_elem: int = 2             # BF16
    weights_gb_per_gpu: float = 35.0    # 70B * 2B / TP=4 = 35 GB weights read per decode step
    kv_pool_gb: float = 40.0            # Remaining HBM KV-cache budget on 80GB H100 (GB)
    hbm_bw_gbps: float = 3350.0         # H100 SXM5 HBM3 bandwidth (GB/s)
    cacheline_bytes: int = 128          # HBM 128B cache-line / sector size
    strip_bytes_per_tok: int = 16       # 16B vectorized load strip per token along B_blk
    block_indirection_ns: float = 18.0  # Per-block pointer chase & address-gen overhead per layer (ns)
    max_seq_len: int = 4096             # Max context window for contiguous pre-allocation

    @property
    def bytes_per_token(self) -> int:
        # K + V across all layers on this TP rank
        return self.n_layers * 2 * self.n_kv_heads_tp * self.head_dim * self.bytes_per_elem

    @property
    def kv_pool_bytes(self) -> float:
        return self.kv_pool_gb * 1e9

    @property
    def weight_read_us(self) -> float:
        # Fixed per-step HBM read time for model weights (amortized across concurrent batch)
        return ((self.weights_gb_per_gpu * 1e9) / (self.hbm_bw_gbps * 1e9)) * 1e6


def coalescing_efficiency(b_blk: int, cfg: ModelGPUConfig) -> float:
    """HBM 128B cache-line + DRAM burst coalescing efficiency for block size B_blk.

    At B_blk=4, strip = 64B < 128B cache line -> 50% sector utilization.
    At B_blk=8, strip = 128B = 1 cache line (half of 256B DRAM burst) -> ~85%.
    At B_blk=16, strip = 256B = full DRAM burst -> ~95%.
    At B_blk>=32 -> approaches 97.5%–99.3% peak HBM efficiency.
    """
    strip = b_blk * cfg.strip_bytes_per_tok
    if strip < cfg.cacheline_bytes:
        return strip / float(cfg.cacheline_bytes)
    burst_eff = b_blk / (b_blk + 0.85)
    return min(0.995, burst_eff)


def generate_workload_lengths(
    dist: str,
    n_seqs: int = 4096,
    max_len: int = 4096,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Generate deterministic real-world sequence-length distributions."""
    rng = np.random.default_rng(seed + (17 if dist == "bimodal" else (31 if dist == "lognormal" else 53)))
    if dist == "bimodal":
        # 65% short chat/tool-call turns (mean ~110 tokens), 35% long RAG/reasoning (mean ~1400 tokens)
        is_long = rng.random(n_seqs) < 0.35
        short_lens = rng.lognormal(mean=math.log(95.0), sigma=0.55, size=n_seqs)
        long_lens = rng.lognormal(mean=math.log(1350.0), sigma=0.45, size=n_seqs)
        raw = np.where(is_long, long_lens, short_lens)
    elif dist == "lognormal":
        # Classic ShareGPT / LMSYS log-normal serving trace (median ~260, heavy right tail)
        raw = rng.lognormal(mean=math.log(260.0), sigma=0.95, size=n_seqs)
    elif dist == "short_chat":
        # Short-turn chat / agentic tool calls (median ~48 tokens)
        raw = rng.lognormal(mean=math.log(48.0), sigma=0.50, size=n_seqs)
    else:
        raise ValueError(f"Unknown distribution: {dist}")
    return np.clip(np.rint(raw).astype(np.int64), 1, max_len)


def evaluate_paged_block_size(
    lengths: np.ndarray,
    b_blk: int,
    cfg: ModelGPUConfig,
) -> dict[str, Any]:
    """Evaluate exact fragmentation, metadata, HBM latency, and effective throughput for B_blk."""
    n_blocks = (lengths + b_blk - 1) // b_blk
    allocated_tokens = n_blocks * b_blk
    frag_tokens = allocated_tokens - lengths

    mean_len = float(np.mean(lengths))
    mean_alloc = float(np.mean(allocated_tokens))
    mean_frag = float(np.mean(frag_tokens))
    max_frag = int(np.max(frag_tokens))
    frag_pct = 100.0 * float(np.sum(frag_tokens)) / float(np.sum(allocated_tokens))

    # Page-table metadata: 4 bytes (int32) per block per sequence
    mean_blocks = float(np.mean(n_blocks))
    pt_bytes_per_seq = mean_blocks * 4.0

    # Total KV memory per sequence (allocated tokens + page table)
    mem_bytes_per_seq = mean_alloc * cfg.bytes_per_token + pt_bytes_per_seq
    max_concurrent_seqs = cfg.kv_pool_bytes / mem_bytes_per_seq

    # Decode step latency (for a batch of max_concurrent_seqs):
    # 1. Fixed per-step model-weight read time (amortized across max_concurrent_seqs)
    # 2. HBM KV read time (amplified by 1 / coalescing_efficiency)
    # 3. Block-table indirection / pointer-chase overhead across n_layers * mean_blocks
    eta_coal = coalescing_efficiency(b_blk, cfg)
    useful_kv_bytes_step = max_concurrent_seqs * mean_len * cfg.bytes_per_token
    hbm_kv_read_us = ((useful_kv_bytes_step / eta_coal) / (cfg.hbm_bw_gbps * 1e9)) * 1e6
    indirection_us = (cfg.n_layers * mean_blocks * cfg.block_indirection_ns) / 1e3
    step_latency_us = cfg.weight_read_us + hbm_kv_read_us + indirection_us

    # Effective serving throughput: output tokens generated per second across concurrent batch
    throughput_tok_s = max_concurrent_seqs / (step_latency_us * 1e-6)

    return {
        "scheme": f"Paged-B{b_blk}",
        "b_blk": b_blk,
        "mean_len": mean_len,
        "mean_frag_tokens": mean_frag,
        "max_frag_tokens": max_frag,
        "frag_pct": frag_pct,
        "mean_blocks_per_seq": mean_blocks,
        "pt_bytes_per_seq": pt_bytes_per_seq,
        "coalescing_eff": eta_coal,
        "max_concurrent_seqs": max_concurrent_seqs,
        "step_latency_us": step_latency_us,
        "throughput_tok_s": throughput_tok_s,
    }


def evaluate_contiguous(
    lengths: np.ndarray,
    cfg: ModelGPUConfig,
) -> dict[str, Any]:
    """Evaluate Contiguous Pre-Allocation (reserves max_seq_len per sequence)."""
    mean_len = float(np.mean(lengths))
    reserved = float(cfg.max_seq_len)
    mean_frag = reserved - mean_len
    frag_pct = 100.0 * mean_frag / reserved

    mem_bytes_per_seq = reserved * cfg.bytes_per_token
    max_concurrent_seqs = cfg.kv_pool_bytes / mem_bytes_per_seq

    useful_kv_bytes_step = max_concurrent_seqs * mean_len * cfg.bytes_per_token
    hbm_kv_read_us = (useful_kv_bytes_step / (cfg.hbm_bw_gbps * 1e9)) * 1e6
    step_latency_us = cfg.weight_read_us + hbm_kv_read_us
    throughput_tok_s = max_concurrent_seqs / (step_latency_us * 1e-6)

    return {
        "scheme": "Contiguous",
        "b_blk": cfg.max_seq_len,
        "mean_len": mean_len,
        "mean_frag_tokens": mean_frag,
        "max_frag_tokens": int(cfg.max_seq_len - int(np.min(lengths))),
        "frag_pct": frag_pct,
        "mean_blocks_per_seq": 1.0,
        "pt_bytes_per_seq": 0.0,
        "coalescing_eff": 1.0,
        "max_concurrent_seqs": max_concurrent_seqs,
        "step_latency_us": step_latency_us,
        "throughput_tok_s": throughput_tok_s,
    }


def run_sweep(dist: str = "bimodal", seed: int = DEFAULT_SEED) -> dict[str, Any]:
    cfg = ModelGPUConfig()
    lengths = generate_workload_lengths(dist=dist, seed=seed)
    contig = evaluate_contiguous(lengths, cfg)
    paged_rows = [evaluate_paged_block_size(lengths, b, cfg) for b in BLOCK_SIZES]
    best = max(paged_rows, key=lambda r: r["throughput_tok_s"])
    return {
        "dist": dist,
        "mean_len": float(np.mean(lengths)),
        "contiguous": contig,
        "paged": paged_rows,
        "optimal_b_blk": best["b_blk"],
        "optimal_throughput_tok_s": best["throughput_tok_s"],
        "speedup_vs_contiguous": best["throughput_tok_s"] / contig["throughput_tok_s"],
        "speedup_vs_tiny_b4": best["throughput_tok_s"] / paged_rows[0]["throughput_tok_s"],
        "speedup_vs_huge_b128": best["throughput_tok_s"] / paged_rows[-1]["throughput_tok_s"],
        "batch_gain_vs_contiguous": best["max_concurrent_seqs"] / contig["max_concurrent_seqs"],
    }


def probe_graveyard_failures(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Quantitatively measure all 4 graveyard failure modes."""
    bimodal = run_sweep("bimodal", seed=seed)
    lognorm = run_sweep("lognormal", seed=seed)
    short_chat = run_sweep("short_chat", seed=seed)

    b4_bi = bimodal["paged"][0]
    b_opt_bi = [r for r in bimodal["paged"] if r["b_blk"] == bimodal["optimal_b_blk"]][0]
    b128_bi = bimodal["paged"][-1]
    b_opt_sc = [r for r in short_chat["paged"] if r["b_blk"] == short_chat["optimal_b_blk"]][0]
    b128_sc = short_chat["paged"][-1]

    return {
        "G1_contiguous_prealloc_waste": {
            "dist": "bimodal",
            "frag_pct": bimodal["contiguous"]["frag_pct"],
            "max_concurrent_seqs": bimodal["contiguous"]["max_concurrent_seqs"],
            "opt_concurrent_seqs": b_opt_bi["max_concurrent_seqs"],
            "batch_capacity_loss_x": b_opt_bi["max_concurrent_seqs"] / bimodal["contiguous"]["max_concurrent_seqs"],
            "throughput_speedup_opt_vs_contig": bimodal["speedup_vs_contiguous"],
        },
        "G2_tiny_pages_b4_coalescing_cliff": {
            "dist": "bimodal",
            "b4_coalescing_eff": b4_bi["coalescing_eff"],
            "b4_mean_blocks": b4_bi["mean_blocks_per_seq"],
            "opt_mean_blocks": b_opt_bi["mean_blocks_per_seq"],
            "b4_throughput_tok_s": b4_bi["throughput_tok_s"],
            "opt_throughput_tok_s": b_opt_bi["throughput_tok_s"],
            "throughput_loss_pct": 100.0 * (1.0 - b4_bi["throughput_tok_s"] / b_opt_bi["throughput_tok_s"]),
        },
        "G3_huge_pages_b128_short_chat_frag": {
            "dist": "short_chat",
            "opt_b_blk": short_chat["optimal_b_blk"],
            "b128_frag_pct": b128_sc["frag_pct"],
            "opt_frag_pct": b_opt_sc["frag_pct"],
            "b128_concurrent_seqs": b128_sc["max_concurrent_seqs"],
            "opt_concurrent_seqs": b_opt_sc["max_concurrent_seqs"],
            "throughput_loss_pct": 100.0 * (1.0 - b128_sc["throughput_tok_s"] / b_opt_sc["throughput_tok_s"]),
        },
        "G4_huge_pages_b128_bimodal_regression": {
            "dist": "bimodal",
            "opt_b_blk": bimodal["optimal_b_blk"],
            "lognormal_opt_b_blk": lognorm["optimal_b_blk"],
            "b128_frag_pct": b128_bi["frag_pct"],
            "b128_throughput_tok_s": b128_bi["throughput_tok_s"],
            "opt_throughput_tok_s": b_opt_bi["throughput_tok_s"],
            "throughput_loss_pct": 100.0 * (1.0 - b128_bi["throughput_tok_s"] / b_opt_bi["throughput_tok_s"]),
        },
    }


if __name__ == "__main__":
    for d in ["bimodal", "lognormal", "short_chat"]:
        res = run_sweep(d)
        print(f"\n=== Distribution: {d} (mean_len={res['mean_len']:.1f}) | Optimal B_blk* = {res['optimal_b_blk']} ===")
        print(f"{'Scheme':>11} {'Frag%':>7} {'MeanFrag':>9} {'Blks/Seq':>9} {'CoalEff':>8} {'MaxBatch':>9} {'Step(us)':>10} {'Tok/s':>10}")
        for r in [res["contiguous"]] + res["paged"]:
            print(
                f"{r['scheme']:>11} {r['frag_pct']:6.2f}% {r['mean_frag_tokens']:9.1f} "
                f"{r['mean_blocks_per_seq']:9.2f} {r['coalescing_eff']:8.3f} "
                f"{r['max_concurrent_seqs']:9.1f} {r['step_latency_us']:10.1f} {r['throughput_tok_s']:10.1f}"
            )
