"""Analytical cost model for Multi-Frame Video / Multi-Page Document VLM pruning.

Extends Loop-1's 7B-class GQA VLM cost model to T-frame streams (T in {16, 32, 64},
24x24 = 576 patches/frame -> N = 9,216 to 36,864 visual tokens) and models:
1. Full unpruned video LLM prefill FLOPs & HBM KV cache.
2. Pre-LLM video token pruning (ST-Submod-VLM, uniform temporal subsample, etc.)
   at aggressive retention R in {0.05, 0.10} (90%-95% visual token pruning).
3. Exact O(N^2) global submodular similarity matrix memory & FLOPs blowup vs.
   block-local / Nystrom O(N * m) approximation.
4. Hierarchical Reversible ViT-Delta Paging (`Rev-Delta-Paging`) host-DRAM footprint
   (GOP keyframes + sparse FP16 or INT8 temporal deltas) vs. Loop-1 raw per-frame
   ViT-embedding offload and full 32-layer GQA LLM KV offload, plus selective
   frame-interval PCIe Gen5 DMA + re-prefill latency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .cost_model import (
    VLMConfig,
    kv_bytes_per_token_per_layer,
    llm_layer_prefill_flops,
    vit_layer_flops,
)


@dataclass(frozen=True)
class DeltaPagingConfig:
    """Configuration for Hierarchical Reversible ViT-Delta Paging."""
    gop_size: int = 16              # Keyframe interval G (frames)
    delta_quant: str = "int8"       # "fp16" (exact active delta) or "int8" (quantized delta)
    routing_key_dim: int = 128      # GPU-resident low-dim patch/frame routing key dimension
    frame_summary_dim: int = 256    # GPU-resident frame-level summary key dimension
    rehydrate_frames: int = 2       # Number of query-relevant frames reconstructed on Turn 2
    rehydrate_patch_frac: float = 0.08  # Fraction of reconstructed-frame patches re-prefilled


def exact_submod_n2_cost(n_tokens: int, d_feat: int = 64, d_vit: int = 1024) -> Dict[str, float]:
    """Exact memory (MB) and FLOPs for an unapproximated O(N^2) similarity matrix."""
    sim_matrix_bytes_fp32 = float(n_tokens) * float(n_tokens) * 4.0
    sim_matrix_bytes_fp16 = float(n_tokens) * float(n_tokens) * 2.0
    flops_d_feat = 2.0 * float(n_tokens) * float(n_tokens) * float(d_feat)
    flops_d_vit = 2.0 * float(n_tokens) * float(n_tokens) * float(d_vit)
    return {
        "n_tokens": float(n_tokens),
        "sim_matrix_fp32_mb": sim_matrix_bytes_fp32 / (1024.0 ** 2),
        "sim_matrix_fp16_mb": sim_matrix_bytes_fp16 / (1024.0 ** 2),
        "pairwise_flops_d64_gflops": flops_d_feat / 1e9,
        "pairwise_flops_d1024_gflops": flops_d_vit / 1e9,
    }


def block_local_submod_cost(
    n_tokens: int,
    n_frames: int,
    patches_per_frame: int,
    block_frames: int = 4,
    n_landmarks: int = 128,
    d_feat: int = 64,
    d_vit: int = 1024,
) -> Dict[str, float]:
    """Memory (MB) and FLOPs for block-local + Nystrom landmark ST-Submod-VLM."""
    n_blocks = max(1, (n_frames + block_frames - 1) // block_frames)
    block_tokens = min(n_tokens, block_frames * patches_per_frame)
    # Peak memory is a single block's [block_tokens, n_landmarks] similarity matrix (FP32)
    peak_sim_bytes_fp32 = float(block_tokens) * float(n_landmarks) * 4.0
    total_flops_d64 = 2.0 * float(n_tokens) * float(n_landmarks) * float(d_feat)
    total_flops_d1024 = 2.0 * float(n_tokens) * float(n_landmarks) * float(d_vit)
    exact = exact_submod_n2_cost(n_tokens, d_feat=d_feat, d_vit=d_vit)
    return {
        "n_tokens": float(n_tokens),
        "n_blocks": float(n_blocks),
        "block_tokens": float(block_tokens),
        "n_landmarks": float(n_landmarks),
        "peak_sim_fp32_mb": peak_sim_bytes_fp32 / (1024.0 ** 2),
        "mem_reduction_vs_exact_x": exact["sim_matrix_fp32_mb"] / max(peak_sim_bytes_fp32 / (1024.0 ** 2), 1e-9),
        "flops_d64_gflops": total_flops_d64 / 1e9,
        "flops_d1024_gflops": total_flops_d1024 / 1e9,
        "flops_reduction_vs_exact_x": exact["pairwise_flops_d64_gflops"] / max(total_flops_d64 / 1e9, 1e-9),
    }


def compute_delta_paging_host_ram(
    n_frames: int,
    patches_per_frame: int,
    active_delta_frac: float,
    cfg: VLMConfig = VLMConfig(),
    dp_cfg: DeltaPagingConfig = DeltaPagingConfig(),
) -> Dict[str, float]:
    """Exact host-DRAM footprint of Rev-Delta-Paging vs raw ViT offload and full LLM KV."""
    n_total = n_frames * patches_per_frame
    b_key_patch = cfg.vit_d_model * cfg.bytes_per_elem  # FP16 ViT embedding: 2048 bytes
    if dp_cfg.delta_quant == "fp16":
        # FP16 delta vector + uint16 patch index (2 bytes)
        b_delta_patch = cfg.vit_d_model * cfg.bytes_per_elem + 2
    elif dp_cfg.delta_quant == "int8":
        # INT8 symmetric delta vector (1 byte/dim) + FP16 scale (2B) + uint16 patch index (2B)
        b_delta_patch = cfg.vit_d_model * 1 + 4
    else:
        raise ValueError(f"Unknown delta_quant: {dp_cfg.delta_quant}")

    n_keyframes = (n_frames + dp_cfg.gop_size - 1) // dp_cfg.gop_size
    n_delta_frames = n_frames - n_keyframes

    keyframe_bytes = float(n_keyframes * patches_per_frame * b_key_patch)
    delta_patches_per_frame = active_delta_frac * patches_per_frame
    delta_bytes = float(n_delta_frames * delta_patches_per_frame * b_delta_patch)
    delta_paging_bytes = keyframe_bytes + delta_bytes

    raw_vit_bytes = float(n_total * b_key_patch)
    full_kv_bytes = float(cfg.llm_layers * n_total * kv_bytes_per_token_per_layer(cfg))

    # Selective interval rehydration DMA + compute latency on Turn 2
    # Worst-case: 1 keyframe + (rehydrate_frames) sparse delta frames
    rehyd_dma_bytes = float(
        patches_per_frame * b_key_patch
        + dp_cfg.rehydrate_frames * delta_patches_per_frame * b_delta_patch
    )
    dma_ms = (rehyd_dma_bytes / (cfg.pcie_bw_gb_s * 1e9)) * 1e3

    # Selective re-prefill only for top query-relevant patches in the rehydrated interval
    n_reprefill = max(1, int(round(dp_cfg.rehydrate_frames * patches_per_frame * dp_cfg.rehydrate_patch_frac)))
    reprefill_flops = cfg.llm_layers * llm_layer_prefill_flops(n_reprefill, cfg)
    compute_ms = (reprefill_flops / (cfg.gpu_tflops_fp16 * 1e12)) * 1e3

    # GPU-resident routing keys: frame summaries + sparse delta routing keys (or compressed keys)
    gpu_routing_bytes = float(
        n_frames * dp_cfg.frame_summary_dim * cfg.bytes_per_elem
        + (n_keyframes * patches_per_frame + n_delta_frames * delta_patches_per_frame)
        * dp_cfg.routing_key_dim
        * cfg.bytes_per_elem
    )

    return {
        "n_frames": float(n_frames),
        "n_visual_full": float(n_total),
        "n_keyframes": float(n_keyframes),
        "active_delta_frac": float(active_delta_frac),
        "full_kv_offload_mb": full_kv_bytes / (1024.0 ** 2),
        "raw_vit_offload_mb": raw_vit_bytes / (1024.0 ** 2),
        "delta_paging_host_mb": delta_paging_bytes / (1024.0 ** 2),
        "compression_vs_raw_vit_x": raw_vit_bytes / max(delta_paging_bytes, 1e-9),
        "compression_vs_full_kv_x": full_kv_bytes / max(delta_paging_bytes, 1e-9),
        "gpu_routing_mb": gpu_routing_bytes / (1024.0 ** 2),
        "gpu_routing_pct_of_full_kv": (gpu_routing_bytes / full_kv_bytes) * 100.0,
        "turn2_dma_ms": dma_ms,
        "turn2_reprefill_ms": compute_ms,
        "turn2_rehydrate_ms": dma_ms + compute_ms,
    }


def compute_video_method_costs(
    method: str,
    n_frames: int,
    patches_per_frame: int,
    retention_ratio: float,
    active_delta_frac: float = 0.08,
    cfg: VLMConfig = VLMConfig(),
    dp_cfg: DeltaPagingConfig = DeltaPagingConfig(),
) -> Dict[str, float]:
    """Compute LLM prefill FLOPs, HBM KV cache, Host DRAM, and Turn-2 rehydration for video methods."""
    n_full = n_frames * patches_per_frame
    n_kept = max(1, int(round(n_full * retention_ratio)))
    n_text = cfg.text_tokens

    full_llm_flops = cfg.llm_layers * llm_layer_prefill_flops(n_full + n_text, cfg)
    full_vit_flops = n_frames * cfg.vit_layers * vit_layer_flops(patches_per_frame + 1, cfg)
    kv_per_tok_layer = kv_bytes_per_token_per_layer(cfg)
    full_kv_bytes = float(cfg.llm_layers * n_full * kv_per_tok_layer)

    host_dram_mb = 0.0
    turn2_rehydrate_ms = 0.0
    gpu_routing_bytes = 0.0
    extra_flops = 0.0

    if method == "video_full":
        llm_flops = full_llm_flops
        hbm_kv_bytes = full_kv_bytes
    else:
        if method in ("st_submod_vlm", "st_submod_rev_delta"):
            # Block-local submodular + spatial HF + temporal surprise overhead
            sub_cost = block_local_submod_cost(
                n_full, n_frames, patches_per_frame, d_vit=cfg.vit_d_model
            )
            extra_flops = sub_cost["flops_d1024_gflops"] * 1e9 + 10.0 * n_full * cfg.vit_d_model
        elif method == "exact_submod_n2":
            ex_cost = exact_submod_n2_cost(n_full, d_vit=cfg.vit_d_model)
            extra_flops = ex_cost["pairwise_flops_d1024_gflops"] * 1e9
        else:
            extra_flops = 4.0 * n_full * cfg.vit_d_model

        llm_flops = cfg.llm_layers * llm_layer_prefill_flops(n_kept + n_text, cfg) + extra_flops
        hbm_kv_bytes = float(cfg.llm_layers * n_kept * kv_per_tok_layer)

        if method in ("rev_delta_paging", "st_submod_rev_delta"):
            dp = compute_delta_paging_host_ram(
                n_frames, patches_per_frame, active_delta_frac, cfg=cfg, dp_cfg=dp_cfg
            )
            host_dram_mb = dp["delta_paging_host_mb"]
            turn2_rehydrate_ms = dp["turn2_rehydrate_ms"]
            gpu_routing_bytes = dp["gpu_routing_mb"] * (1024.0 ** 2)
            hbm_kv_bytes += gpu_routing_bytes
        elif method == "loop1_frame_independent_hf_sieve":
            # Raw per-frame ViT offload if paired with Loop-1 offload
            host_dram_mb = float((n_full - n_kept) * cfg.vit_d_model * cfg.bytes_per_elem) / (1024.0 ** 2)

    llm_flops_reduction_pct = (1.0 - llm_flops / full_llm_flops) * 100.0
    kv_mem_reduction_pct = (1.0 - hbm_kv_bytes / full_kv_bytes) * 100.0
    prefill_speedup_x = full_llm_flops / max(llm_flops, 1e-9)

    return {
        "n_frames": float(n_frames),
        "n_visual_full": float(n_full),
        "n_visual_kept": float(n_kept),
        "full_llm_flops_tflops": full_llm_flops / 1e12,
        "llm_flops_tflops": llm_flops / 1e12,
        "llm_flops_reduction_pct": llm_flops_reduction_pct,
        "prefill_speedup_x": prefill_speedup_x,
        "full_kv_mb": full_kv_bytes / (1024.0 ** 2),
        "hbm_kv_mb": hbm_kv_bytes / (1024.0 ** 2),
        "kv_mem_reduction_pct": kv_mem_reduction_pct,
        "host_dram_mb": host_dram_mb,
        "turn2_rehydrate_ms": turn2_rehydrate_ms,
        "vit_flops_tflops": full_vit_flops / 1e12,
    }
