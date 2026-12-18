"""
H100-SXM5 & B200-SXM Hardware Roofline Simulator for TTT-Linear, TTT-MLP,
Mamba-2 SSD, Gated DeltaNet, and Absorbed MLA across L in [1K, 256K] and
mini-batch sizes b in {1, 16, 64, 256}.

Canonical 7B-8B scale layer configuration (BF16 = 2 bytes/element):
  - n_layers = 32
  - n_heads H = 32, head dim d_h = 128 (d_model = 4096)
  - Mamba-2 SSD state dim d_s = 128 (or 64); we model d_s = 128 for head-matched comparison
  - TTT-Linear fast weight: H * d_h * d_h = 32 * 128 * 128 = 524,288 params/layer (1.0 MiB BF16)
  - TTT-MLP fast weight (expansion 4x, d_m = 512): 2 * H * d_h * d_m = 4,194,304 params/layer (8.0 MiB BF16)
  - Absorbed MLA KV cache (d_c = 512, d_rope = 64): (512 + 64) * 2 = 1,152 B/tok/layer
  - GQA-8 KV cache (8 KV heads, d_h = 128): 2 * 8 * 128 * 2 = 4,096 B/tok/layer
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GPUHardwareSpec:
    name: str
    bf16_tflops: float      # Peak BF16 Tensor Core TFLOPS
    hbm_tb_s: float         # Peak HBM bandwidth (TB/s)
    sram_kb_per_sm: float   # Shared memory per SM (KB)
    num_sms: int

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity ridge point (FLOPs / byte)."""
        return (self.bf16_tflops * 1e12) / (self.hbm_tb_s * 1e12)


H100_SXM5 = GPUHardwareSpec(
    name="H100-SXM5",
    bf16_tflops=989.0,
    hbm_tb_s=3.35,
    sram_kb_per_sm=228.0,
    num_sms=132,
)

B200_SXM = GPUHardwareSpec(
    name="B200-SXM",
    bf16_tflops=2250.0,
    hbm_tb_s=8.0,
    sram_kb_per_sm=228.0,
    num_sms=160,
)


@dataclass(frozen=True)
class LayerConfig:
    n_layers: int = 32
    n_heads: int = 32
    d_h: int = 128
    d_m_mult: int = 4       # TTT-MLP expansion factor (d_m = 4 * d_h = 512)
    d_s_mamba: int = 128    # Mamba-2 SSD state dim per head
    mla_dc: int = 512
    mla_drope: int = 64
    bytes_per_elem: int = 2 # BF16

    @property
    def d_m(self) -> int:
        return self.d_h * self.d_m_mult

    @property
    def mla_kv_bytes_per_tok_layer(self) -> int:
        return (self.mla_dc + self.mla_drope) * self.bytes_per_elem  # 1,152 B

    @property
    def gqa8_kv_bytes_per_tok_layer(self) -> int:
        return 2 * 8 * self.d_h * self.bytes_per_elem  # 4,096 B

    @property
    def ttt_linear_state_bytes_layer(self) -> int:
        return self.n_heads * self.d_h * self.d_h * self.bytes_per_elem  # 1,048,576 B (1 MiB)

    @property
    def ttt_mlp_state_bytes_layer(self) -> int:
        # W1 (d_m x d_h) + W2 (d_h x d_m) per head
        return 2 * self.n_heads * self.d_h * self.d_m * self.bytes_per_elem  # 8,388,608 B (8 MiB)

    @property
    def mamba2_state_bytes_layer(self) -> int:
        return self.n_heads * self.d_h * self.d_s_mamba * self.bytes_per_elem  # 1,048,576 B (1 MiB)

    @property
    def deltanet_state_bytes_layer(self) -> int:
        return self.n_heads * self.d_h * self.d_h * self.bytes_per_elem  # 1,048,576 B (1 MiB)


def state_memory_crossover_L(cfg: LayerConfig = LayerConfig()) -> dict[str, int]:
    """Exact sequence length L* where O(1) fast-weight state becomes strictly smaller
    than Absorbed MLA's O(L) KV cache (1,152 B/tok/layer).
    """
    mla_bpt = cfg.mla_kv_bytes_per_tok_layer
    return {
        "ttt_linear_vs_mla_L_star": math.ceil(cfg.ttt_linear_state_bytes_layer / mla_bpt),
        "ttt_mlp_vs_mla_L_star": math.ceil(cfg.ttt_mlp_state_bytes_layer / mla_bpt),
        "mamba2_vs_mla_L_star": math.ceil(cfg.mamba2_state_bytes_layer / mla_bpt),
        "deltanet_vs_mla_L_star": math.ceil(cfg.deltanet_state_bytes_layer / mla_bpt),
    }


def total_state_memory_gb(
    arch: str,
    seq_len: int,
    batch_size: int = 1,
    cfg: LayerConfig = LayerConfig(),
) -> float:
    """Total recurrent/KV state memory across all layers in GiB."""
    if arch == "mla":
        b_layer = cfg.mla_kv_bytes_per_tok_layer * seq_len
    elif arch == "gqa8":
        b_layer = cfg.gqa8_kv_bytes_per_tok_layer * seq_len
    elif arch == "ttt_linear":
        b_layer = cfg.ttt_linear_state_bytes_layer
    elif arch == "ttt_mlp":
        b_layer = cfg.ttt_mlp_state_bytes_layer
    elif arch == "mamba2":
        b_layer = cfg.mamba2_state_bytes_layer
    elif arch == "deltanet":
        b_layer = cfg.deltanet_state_bytes_layer
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return (b_layer * cfg.n_layers * batch_size) / (1024.0 ** 3)


def ttt_prefill_roofline(
    arch: str,
    seq_len: int,
    chunk_size: int,
    gpu: GPUHardwareSpec,
    batch_size: int = 1,
    cfg: LayerConfig = LayerConfig(),
) -> dict[str, float]:
    """Roofline analysis for 1-layer TTT-Linear or TTT-MLP prefill with mini-batch size b.

    Per chunk of b tokens per head:
    - TTT-Linear (DualChunk):
        GEMMs: K W0^T (2 b d^2), Q W0^T (2 b d^2), Q K^T (2 b^2 d), M E (2 b^2 d),
               W_end update E^T K (2 b d^2).
        Total FLOPs per head per chunk = 6 b d^2 + 4 b^2 d.
        HBM bytes per head per chunk (assuming W0 loaded & W_end stored once per chunk,
        plus Q, K, V, Y streaming):
          W load+store: 2 * d^2 * 2 B = 4 d^2 B
          Q, K, V, Y:   4 * b * d * 2 B = 8 b d B
    - TTT-MLP (DualChunk, d_m = 4 d):
        Forward K: H_k = K W1^T (2 b d d_m), Y_k = A_k W2^T (2 b d d_m)
        Backward K: G1 = G2 W2 (2 b d d_m)
        Dual Q: Q W1^T (2 b d d_m), Q K^T (2 b^2 d), M1 G1 (2 b^2 d_m),
                A_q W2^T (2 b d d_m), A_q A_k^T (2 b^2 d_m), M2 G2 (2 b^2 d)
        Weight updates: W1_end (2 b d d_m), W2_end (2 b d d_m)
        Total FLOPs per head per chunk = 14 b d d_m + 4 b^2 d + 4 b^2 d_m.
        HBM bytes per head per chunk:
          W1, W2 load+store: 2 * (2 d d_m) * 2 B = 8 d d_m B
          Q, K, V, Y:        4 * b * d * 2 B = 8 b d B
          (At b=1, inner GEMVs must read/write W1, W2 every token from HBM/L2 -> AI ~ 1.75 F/B!)
    """
    d = cfg.d_h
    dm = cfg.d_m
    b = chunk_size
    n_chunks = math.ceil(seq_len / b)
    n_heads_total = cfg.n_heads * batch_size

    if arch == "ttt_linear":
        flops_per_head_chunk = 6.0 * b * d * d + 4.0 * b * b * d
        bytes_per_head_chunk = 4.0 * d * d + 8.0 * b * d
    elif arch == "ttt_mlp":
        flops_per_head_chunk = 14.0 * b * d * dm + 4.0 * b * b * d + 4.0 * b * b * dm
        bytes_per_head_chunk = 8.0 * d * dm + 8.0 * b * d
    else:
        raise ValueError(f"Unsupported TTT arch: {arch}")

    total_flops = flops_per_head_chunk * n_chunks * n_heads_total
    total_bytes = bytes_per_head_chunk * n_chunks * n_heads_total
    ai = total_flops / total_bytes

    t_compute_s = total_flops / (gpu.bf16_tflops * 1e12)
    t_memory_s = total_bytes / (gpu.hbm_tb_s * 1e12)
    t_layer_s = max(t_compute_s, t_memory_s)
    achieved_tflops = (total_flops / t_layer_s) / 1e12
    mfu = achieved_tflops / gpu.bf16_tflops
    tok_per_s_full_model = (seq_len * batch_size) / (t_layer_s * cfg.n_layers)

    return {
        "arch": arch,
        "gpu": gpu.name,
        "seq_len": float(seq_len),
        "chunk_size": float(chunk_size),
        "ai_flops_per_byte": ai,
        "ridge_point": gpu.ridge_point,
        "mfu": mfu,
        "achieved_tflops": achieved_tflops,
        "layer_time_us": t_layer_s * 1e6,
        "model_tok_per_s": tok_per_s_full_model,
        "bound": "compute" if t_compute_s >= t_memory_s else "memory",
    }


def baseline_prefill_roofline(
    arch: str,
    seq_len: int,
    gpu: GPUHardwareSpec,
    batch_size: int = 1,
    cfg: LayerConfig = LayerConfig(),
    chunk_size_ssm: int = 64,
) -> dict[str, float]:
    """Prefill roofline for Mamba-2 SSD, Gated DeltaNet, and Absorbed MLA (FlashAttention-3)."""
    d = cfg.d_h
    L = seq_len
    n_heads_total = cfg.n_heads * batch_size

    if arch == "mla":
        # Absorbed/FlashAttention prefill: 4 * H * L^2 * d_h FLOPs (causal -> ~2 * H * L^2 * d_h)
        total_flops = 2.0 * n_heads_total * L * L * d
        # FlashAttention streams Q, K_latent, V once + O: O(L) HBM bytes
        total_bytes = batch_size * L * (cfg.n_heads * d * 2 + cfg.mla_kv_bytes_per_tok_layer) * 2.0
    elif arch == "mamba2":
        b = chunk_size_ssm
        n_chunks = math.ceil(L / b)
        # Chunkwise SSD: 2 b d^2 (state) + 2 b^2 d (intra-chunk) per head per chunk
        flops_hc = 4.0 * b * d * cfg.d_s_mamba + 2.0 * b * b * d
        bytes_hc = 4.0 * d * cfg.d_s_mamba + 8.0 * b * d
        total_flops = flops_hc * n_chunks * n_heads_total
        total_bytes = bytes_hc * n_chunks * n_heads_total
    elif arch == "deltanet":
        b = chunk_size_ssm
        n_chunks = math.ceil(L / b)
        # WY-chunked Gated DeltaNet: ~6 b d^2 + 4 b^2 d per head per chunk
        flops_hc = 6.0 * b * d * d + 4.0 * b * b * d
        bytes_hc = 4.0 * d * d + 8.0 * b * d
        total_flops = flops_hc * n_chunks * n_heads_total
        total_bytes = bytes_hc * n_chunks * n_heads_total
    else:
        raise ValueError(f"Unknown baseline arch: {arch}")

    ai = total_flops / total_bytes
    t_compute_s = total_flops / (gpu.bf16_tflops * 1e12)
    t_memory_s = total_bytes / (gpu.hbm_tb_s * 1e12)
    t_layer_s = max(t_compute_s, t_memory_s)
    mfu = ((total_flops / t_layer_s) / 1e12) / gpu.bf16_tflops
    tok_per_s_full_model = (L * batch_size) / (t_layer_s * cfg.n_layers)

    return {
        "arch": arch,
        "gpu": gpu.name,
        "seq_len": float(L),
        "ai_flops_per_byte": ai,
        "mfu": mfu,
        "layer_time_us": t_layer_s * 1e6,
        "model_tok_per_s": tok_per_s_full_model,
        "bound": "compute" if t_compute_s >= t_memory_s else "memory",
    }


def decode_step_roofline(
    arch: str,
    seq_len: int,
    gpu: GPUHardwareSpec,
    batch_size: int = 1,
    cfg: LayerConfig = LayerConfig(),
) -> dict[str, float]:
    """Single-token decode step roofline across L in [1K, 256K] (1 layer + 32-layer model)."""
    d = cfg.d_h
    dm = cfg.d_m
    H = cfg.n_heads

    if arch == "mla":
        # Absorbed MLA decode: reads entire latent KV cache (1,152 B/tok) per sequence
        bytes_layer = batch_size * seq_len * cfg.mla_kv_bytes_per_tok_layer
        # FLOPs: 2 * H * L * (d_c + d_rope) + 2 * H * L * d_c (scores + weighted sum)
        flops_layer = batch_size * 2.0 * H * seq_len * (2 * cfg.mla_dc + cfg.mla_drope)
    elif arch == "ttt_linear":
        # Reads + writes W (d x d per head)
        bytes_layer = batch_size * 2.0 * cfg.ttt_linear_state_bytes_layer
        # Forward + grad + rank-1 update + query: ~8 H d^2
        flops_layer = batch_size * 8.0 * H * d * d
    elif arch == "ttt_mlp":
        # Reads + writes W1, W2 (2 * d * d_m per head)
        bytes_layer = batch_size * 2.0 * cfg.ttt_mlp_state_bytes_layer
        # Forward K, backward K, query forward, update W1 & W2: ~14 H d d_m
        flops_layer = batch_size * 14.0 * H * d * dm
    elif arch == "mamba2":
        bytes_layer = batch_size * 2.0 * cfg.mamba2_state_bytes_layer
        flops_layer = batch_size * 4.0 * H * d * cfg.d_s_mamba
    elif arch == "deltanet":
        bytes_layer = batch_size * 2.0 * cfg.deltanet_state_bytes_layer
        flops_layer = batch_size * 6.0 * H * d * d
    else:
        raise ValueError(f"Unknown decode arch: {arch}")

    ai = flops_layer / bytes_layer
    t_compute_s = flops_layer / (gpu.bf16_tflops * 1e12)
    t_memory_s = bytes_layer / (gpu.hbm_tb_s * 1e12)
    t_layer_s = max(t_compute_s, t_memory_s)
    model_ms = t_layer_s * cfg.n_layers * 1e3
    tok_per_s = batch_size / (t_layer_s * cfg.n_layers)

    return {
        "arch": arch,
        "gpu": gpu.name,
        "seq_len": float(seq_len),
        "batch_size": float(batch_size),
        "state_gib": total_state_memory_gb(arch, seq_len, batch_size, cfg),
        "ai_flops_per_byte": ai,
        "layer_time_us": t_layer_s * 1e6,
        "model_step_ms": model_ms,
        "tok_per_s": tok_per_s,
    }
