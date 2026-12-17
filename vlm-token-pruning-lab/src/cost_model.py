"""Analytical VLM prefill FLOPs, KV-cache memory, and PCIe rehydration cost model.

Models a 7B-class Vision-Language Model (LLaVA-NeXT-7B / Qwen2-VL-7B scale):
- LLM: L=32 layers, d=4096, d_ff=11008 (SwiGLU: 3 projections), H_q=32, H_kv=8 (GQA), d_h=128
- ViT: L_vit=24 layers, d_vit=1024, d_vit_ff=4096, H_vit=16
- Precision: FP16/BF16 (2 bytes/element)
- Interconnect: PCIe Gen5 x16 effective host<->device bandwidth = 50 GB/s
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class VLMConfig:
    """Architecture parameters for a 7B-class VLM."""
    llm_layers: int = 32
    d_model: int = 4096
    d_ff: int = 11008
    n_heads: int = 32
    n_kv_heads: int = 8
    head_dim: int = 128
    vit_layers: int = 24
    vit_d_model: int = 1024
    vit_d_ff: int = 4096
    bytes_per_elem: int = 2  # BF16/FP16
    text_tokens: int = 64
    pcie_bw_gb_s: float = 50.0  # Effective PCIe Gen5 x16 DMA bandwidth
    gpu_tflops_fp16: float = 400.0  # Effective achieved FP16 Tensor Core TFLOPS (H100 ~40% MFU)


def llm_layer_prefill_flops(n_tokens: int, cfg: VLMConfig) -> float:
    """Exact MACs*2 (FLOPs) for one GQA + SwiGLU transformer layer prefill.

    - Q projection: 2 * N * d * (H_q * d_h)
    - K, V projections: 2 * 2 * N * d * (H_kv * d_h)
    - O projection: 2 * N * d * d
    - Attention QK^T + AV (causal ~0.5 factor, visual prefix mostly full -> 0.5*N^2*2*2*d = 2*N^2*d):
      We use 4 * N^2 * d * 0.5 = 2 * N^2 * d for causal prefill.
    - SwiGLU FFN (gate, up, down): 3 * 2 * N * d * d_ff
    """
    d = cfg.d_model
    d_kv = cfg.n_kv_heads * cfg.head_dim
    qkv_o = 2.0 * n_tokens * d * (d + 2 * d_kv + d)
    attn = 2.0 * (n_tokens ** 2) * d
    ffn = 6.0 * n_tokens * d * cfg.d_ff
    return qkv_o + attn + ffn


def vit_layer_flops(n_patches: int, cfg: VLMConfig) -> float:
    """FLOPs for one ViT encoder layer (MHA + 2-layer MLP, bidirectional)."""
    d = cfg.vit_d_model
    qkv_o = 8.0 * n_patches * d * d
    attn = 4.0 * (n_patches ** 2) * d
    ffn = 4.0 * n_patches * d * cfg.vit_d_ff
    return qkv_o + attn + ffn


def kv_bytes_per_token_per_layer(cfg: VLMConfig) -> int:
    """KV cache bytes for 1 token in 1 LLM layer (K + V)."""
    return 2 * cfg.n_kv_heads * cfg.head_dim * cfg.bytes_per_elem


def compute_method_costs(
    method: str,
    n_visual_full: int,
    retention_ratio: float,
    cfg: VLMConfig = VLMConfig(),
    fastv_k: int = 2,
    tome_start_layer: int = 4,
    routing_key_dim: int = 128,
    turn2_rehydrate_frac: float = 0.08,
) -> Dict[str, float]:
    """Compute prefill FLOPs, KV-cache HBM/CPU memory, and Turn-2 rehydration latency.

    Returns a dictionary of verified analytical metrics for the given pruning method.
    """
    n_text = cfg.text_tokens
    n_kept = max(1, int(round(n_visual_full * retention_ratio)))
    n_full_seq = n_visual_full + n_text
    n_pruned_seq = n_kept + n_text

    # Baseline full LLM prefill + full ViT FLOPs
    full_llm_flops = cfg.llm_layers * llm_layer_prefill_flops(n_full_seq, cfg)
    full_vit_flops = cfg.vit_layers * vit_layer_flops(n_visual_full + 1, cfg)  # +1 for CLS
    full_kv_bytes = cfg.llm_layers * n_visual_full * kv_bytes_per_token_per_layer(cfg)

    kv_per_tok_layer = kv_bytes_per_token_per_layer(cfg)
    cpu_offload_bytes = 0.0
    turn2_rehydrate_ms = 0.0
    extra_overhead_flops = 0.0

    if method == "full":
        llm_flops = full_llm_flops
        vit_flops = full_vit_flops
        hbm_kv_bytes = float(full_kv_bytes)

    elif method == "fastv":
        # Layers 1..K run full visual tokens; layers K+1..L run pruned visual tokens.
        # Layer K requires attention-score extraction (FlashAttention conflict):
        # modeled as an extra QK^T score materialization pass at layer K (~1x attn FLOPs).
        extra_overhead_flops = 2.0 * (n_full_seq ** 2) * cfg.d_model
        llm_flops = (
            fastv_k * llm_layer_prefill_flops(n_full_seq, cfg)
            + (cfg.llm_layers - fastv_k) * llm_layer_prefill_flops(n_pruned_seq, cfg)
            + extra_overhead_flops
        )
        vit_flops = full_vit_flops
        # Layers 1..K retain full visual KV cache unless retroactively evicted;
        # layers K+1..L store only n_kept visual tokens.
        hbm_kv_bytes = float(
            fastv_k * n_visual_full * kv_per_tok_layer
            + (cfg.llm_layers - fastv_k) * n_kept * kv_per_tok_layer
        )

    elif method in ("visionzip", "sieve", "hf_anchor_sieve", "naive_laplacian_hf_sieve"):
        # Pre-LLM compression: all L LLM layers process only n_kept visual tokens.
        # Small pre-LLM scoring/merging overhead:
        if method == "visionzip":
            # Contextual merge cosine similarity on non-dominant tokens
            extra_overhead_flops = 2.0 * n_visual_full * max(1, int(0.15 * n_kept)) * cfg.vit_d_model
        elif method == "sieve":
            # Cross-modal query-patch alignment
            extra_overhead_flops = 2.0 * n_visual_full * n_text * cfg.d_model
        else:  # hf_anchor_sieve
            # 4-neighbor spatial Laplacian contrast + cross-modal query alignment
            extra_overhead_flops = (
                8.0 * n_visual_full * cfg.vit_d_model
                + 2.0 * n_visual_full * n_text * cfg.d_model
            )
        llm_flops = cfg.llm_layers * llm_layer_prefill_flops(n_pruned_seq, cfg) + extra_overhead_flops
        vit_flops = full_vit_flops
        hbm_kv_bytes = float(cfg.llm_layers * n_kept * kv_per_tok_layer)

    elif method == "tome":
        # Progressive bipartite soft merging inside ViT layers tome_start_layer..L_vit-1
        # Linearly reduces patch count from n_visual_full down to n_kept across ViT layers.
        merge_layers = max(1, cfg.vit_layers - tome_start_layer)
        vit_flops = 0.0
        for l in range(cfg.vit_layers):
            if l < tome_start_layer:
                n_l = n_visual_full + 1
            else:
                frac = (l - tome_start_layer + 1) / merge_layers
                n_l = int(round(n_visual_full * (1.0 - frac * (1.0 - retention_ratio)))) + 1
                # Bipartite similarity cost: (n/2)*(n/2)*d_vit
                vit_flops += 0.5 * (n_l ** 2) * cfg.vit_d_model
            vit_flops += vit_layer_flops(n_l, cfg)
        llm_flops = cfg.llm_layers * llm_layer_prefill_flops(n_pruned_seq, cfg)
        hbm_kv_bytes = float(cfg.llm_layers * n_kept * kv_per_tok_layer)

    elif method in ("reversible_kv_full_offload", "reversible_kv_vit_reprefill", "hf_reversible_hybrid"):
        # Turn 1: same pre-LLM savings as sieve / hf_anchor_sieve, plus tiny GPU-resident
        # routing keys (n_visual_full * routing_key_dim * 2 bytes) for Turn-2 retrieval.
        routing_key_bytes = float(n_visual_full * routing_key_dim * cfg.bytes_per_elem)
        extra_overhead_flops = (
            8.0 * n_visual_full * cfg.vit_d_model
            + 2.0 * n_visual_full * n_text * cfg.d_model
        )
        llm_flops = cfg.llm_layers * llm_layer_prefill_flops(n_pruned_seq, cfg) + extra_overhead_flops
        vit_flops = full_vit_flops
        hbm_kv_bytes = float(cfg.llm_layers * n_kept * kv_per_tok_layer) + routing_key_bytes

        n_pruned = max(0, n_visual_full - n_kept)
        n_rehydrate = min(n_pruned, max(1, int(round(n_visual_full * turn2_rehydrate_frac))))

        if method == "reversible_kv_full_offload":
            # Offloads full 32-layer KV states for pruned tokens to CPU RAM (requires full
            # Turn-1 prefill or async KV materialization), then DMAs n_rehydrate KV slices back.
            cpu_offload_bytes = float(cfg.llm_layers * n_pruned * kv_per_tok_layer)
            dma_bytes = float(cfg.llm_layers * n_rehydrate * kv_per_tok_layer)
            turn2_rehydrate_ms = (dma_bytes / (cfg.pcie_bw_gb_s * 1e9)) * 1e3
        else:
            # ViT-embedding offload + selective Turn-2 re-prefill:
            # Offloads ONLY pre-LLM ViT patch embeddings (d_vit FP16) to CPU RAM (~16x-64x smaller
            # than full LLM KV!), DMAs n_rehydrate embeddings on Turn 2, and runs a tiny
            # selective LLM prefill for only n_rehydrate tokens!
            cpu_offload_bytes = float(n_pruned * cfg.vit_d_model * cfg.bytes_per_elem)
            dma_bytes = float(n_rehydrate * cfg.vit_d_model * cfg.bytes_per_elem)
            dma_ms = (dma_bytes / (cfg.pcie_bw_gb_s * 1e9)) * 1e3
            reprefill_flops = cfg.llm_layers * llm_layer_prefill_flops(n_rehydrate, cfg)
            compute_ms = (reprefill_flops / (cfg.gpu_tflops_fp16 * 1e12)) * 1e3
            turn2_rehydrate_ms = dma_ms + compute_ms
    else:
        raise ValueError(f"Unknown method: {method}")

    llm_flops_reduction_pct = (1.0 - llm_flops / full_llm_flops) * 100.0
    total_flops_full = full_llm_flops + full_vit_flops
    total_flops = llm_flops + vit_flops
    total_flops_reduction_pct = (1.0 - total_flops / total_flops_full) * 100.0
    prefill_speedup_x = full_llm_flops / llm_flops
    kv_mem_reduction_pct = (1.0 - hbm_kv_bytes / full_kv_bytes) * 100.0
    kv_compression_x = full_kv_bytes / hbm_kv_bytes

    return {
        "n_visual_full": float(n_visual_full),
        "n_visual_kept": float(n_kept),
        "llm_flops_tflops": llm_flops / 1e12,
        "full_llm_flops_tflops": full_llm_flops / 1e12,
        "llm_flops_reduction_pct": llm_flops_reduction_pct,
        "total_flops_reduction_pct": total_flops_reduction_pct,
        "prefill_speedup_x": prefill_speedup_x,
        "hbm_kv_mb": hbm_kv_bytes / (1024.0 ** 2),
        "full_kv_mb": full_kv_bytes / (1024.0 ** 2),
        "kv_mem_reduction_pct": kv_mem_reduction_pct,
        "kv_compression_x": kv_compression_x,
        "cpu_offload_mb": cpu_offload_bytes / (1024.0 ** 2),
        "turn2_rehydrate_ms": turn2_rehydrate_ms,
    }
