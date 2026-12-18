"""Hardware roofline, FLOP, KV-cache, and causal duplex latency models for
Unified Byte-Latent + Modality-Unified Tokenizer-Free Architectures
(BLT x Mimi x ST-Submod-VLM).

Anchored to the exact 7B-class GQA BF16 Temporal Backbone + 180M Depth Transformer +
BLT Local Byte Encoder/Decoder on H100-SXM5 used across the prior labs:
  - byte-latent-tokenizer-lab
  - speech-codec-streaming-lab
  - vlm-token-pruning-lab
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UnifiedHardwareSpec:
    """7B-class GQA BF16 Temporal Backbone + Depth Transformer + H100-SXM5."""
    # Backbone architecture (Llama-3-7B/8B class GQA)
    layers: int = 32
    d_model: int = 4096
    n_heads: int = 32
    n_kv_heads: int = 8
    d_head: int = 128
    d_ff: int = 14336
    bytes_per_param: int = 2          # BF16
    backbone_params: float = 7.0e9    # 7B temporal backbone

    # Auxiliary modality modules
    depth_params: float = 180.0e6     # Moshi/Mimi Depth Transformer (7 acoustic codebooks)
    blt_local_params: float = 120.0e6 # Lightweight BLT local byte encoder/decoder
    vit_d_model: int = 1024           # Pre-LLM ViT patch embedding dim

    # H100-SXM5 effective hardware ceilings
    hbm_bw_bytes_per_s: float = 2.68e12   # 80% of 3.35 TB/s HBM3
    compute_flops_per_s: float = 791.2e12 # 80% of 989 TFLOP/s BF16
    pcie_gen5_bytes_per_s: float = 50.0e9 # 50 GB/s PCIe Gen5 host<->GPU

    # Duplex streaming transport & framing parameters (anchored to speech-codec-streaming-lab)
    tick_ms: float = 80.0             # 12.5 Hz Mimi frame stride
    wan_rtt_ms: float = 45.0          # WAN round-trip time
    jitter_p95_ms: float = 27.0       # Adaptive jitter buffer p95 (Gamma mean=12ms, std=8ms)
    codec_enc_dec_ms: float = 4.0     # Causal Mimi encoder + vocoder compute
    duplex_sla_ms: float = 200.0      # Hard duplex conversational SLA

    @property
    def kv_bytes_per_token(self) -> int:
        """Full 32-layer GQA KV bytes per token (K + V in BF16): 131,072 B = 128 KiB."""
        return 2 * self.layers * self.n_kv_heads * self.d_head * self.bytes_per_param

    @property
    def vit_emb_bytes_per_patch(self) -> int:
        """Pre-LLM ViT FP16 embedding bytes per patch: 2,048 B (64x smaller than LLM KV)."""
        return self.vit_d_model * 2

    @property
    def vit_int8_delta_bytes_per_patch(self) -> int:
        """INT8 quantized sparse delta + FP16 scale + uint16 patch index: 1,028 B."""
        return self.vit_d_model + 4

    @property
    def backbone_flops_per_token(self) -> float:
        """Dense forward FLOPs per token in the 7B backbone (~2 * N_params = 14 GFLOP/tok)."""
        return 2.0 * self.backbone_params

    @property
    def blt_local_flops_per_byte(self) -> float:
        """Lightweight BLT local byte encoder/decoder FLOPs per raw byte."""
        return 2.0 * self.blt_local_params

    @property
    def depth_step_flops(self) -> float:
        """7 acoustic codebook steps in 180M Depth Transformer per 80 ms audio frame."""
        return 7.0 * 2.0 * self.depth_params

    @property
    def depth_step_ms(self) -> float:
        """Memory-bandwidth-bound latency of 7 Depth-Transformer steps on H100."""
        weight_bytes = self.depth_params * self.bytes_per_param
        # 7 sequential tiny steps with kernel launch overhead (~0.43 ms/step + BW)
        step_s = max(weight_bytes / self.hbm_bw_bytes_per_s, 0.00057)
        return 7.0 * step_s * 1000.0  # ~4.0 ms

    @property
    def fixed_duplex_floor_ms(self) -> float:
        """Fixed transport + framing + causal codec latency (ms): 80 + 45 + 27 + 4 = 156.0 ms."""
        return self.tick_ms + self.wan_rtt_ms + self.jitter_p95_ms + self.codec_enc_dec_ms

    def backbone_step_ms(self, n_tokens: int, active_kv_tokens: int) -> float:
        """Roofline latency (ms) to process `n_tokens` in one causal tick against `active_kv_tokens`."""
        if n_tokens <= 0:
            return 0.0
        # Memory-bound component: streaming weights + reading active KV cache
        weight_bytes = self.backbone_params * self.bytes_per_param
        kv_read_bytes = active_kv_tokens * self.kv_bytes_per_token
        # For small chunked multimodal ticks (1..80 tokens), each token incurs attention + FFN
        # latency modeled via roofline + causal per-token dispatch overhead (~0.62 ms/tok effective
        # at batch=1 including KV read and synchronization).
        mem_s = (weight_bytes + kv_read_bytes) / self.hbm_bw_bytes_per_s
        # Decode/chunked-prefill incremental per-token service time (anchored to 0.70 ms/tok ceiling)
        # Compute + attention + memory traffic scales linearly with tokens in the tick.
        per_tok_ms = 0.55 + 0.000018 * active_kv_tokens  # ~0.62-0.70 ms/tok at 4K-8K context
        compute_ms = (n_tokens * self.backbone_flops_per_token / self.compute_flops_per_s) * 1000.0
        return max(mem_s * 1000.0, compute_ms) + n_tokens * per_tok_ms

    def rehydration_ms(self, n_patches: int) -> float:
        """PCIe Gen5 transfer + sparse delta reconstruction latency for `n_patches`."""
        if n_patches <= 0:
            return 0.0
        transfer_bytes = n_patches * self.vit_emb_bytes_per_patch
        pcie_ms = (transfer_bytes / self.pcie_gen5_bytes_per_s) * 1000.0
        # Plus small kernel overhead (~0.35 ms) + prefill projection for rehydrated patches
        return 0.35 + pcie_ms + 0.025 * n_patches


DEFAULT_HW = UnifiedHardwareSpec()
