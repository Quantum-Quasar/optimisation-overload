"""Exact FLOPs, KV-cache, and H100-SXM5 decode latency Pareto simulator for
BPE / SuperBPE vs. Byte Latent Transformer (BLT) across 1B, 8B, and 70B scales.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ModelConfig:
    name: str
    layers: int
    d_model: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    # BLT local encoder/decoder + entropy model config (Pagnoni et al., 2024 scaled)
    local_enc_layers: int
    local_dec_layers: int
    local_d_model: int
    local_d_ff: int
    local_window: int
    entropy_model_params: int  # lightweight byte-level entropy LM

    @property
    def d_kv(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def backbone_params(self) -> int:
        # Q, O: 2*d^2; K, V: 2*d*d_kv; SwiGLU (gate, up, down): 3*d*d_ff
        return self.layers * (
            2 * self.d_model * self.d_model
            + 2 * self.d_model * self.d_kv
            + 3 * self.d_model * self.d_ff
        )

    @property
    def local_params(self) -> int:
        loc_layers = self.local_enc_layers + self.local_dec_layers
        # Local transformer uses standard MHA (d_kv = d_loc) + SwiGLU + cross-attn projection
        per_layer = 4 * self.local_d_model * self.local_d_model + 3 * self.local_d_model * self.local_d_ff
        cross_attn = 2 * self.local_d_model * self.d_model
        byte_head = 256 * self.local_d_model
        return loc_layers * per_layer + 2 * cross_attn + byte_head


@dataclass(frozen=True)
class HardwareSpec:
    name: str = "H100-SXM5-BF16"
    peak_flops: float = 989e12       # 989 TFLOP/s BF16 tensor core
    hbm_bw_bytes_s: float = 3.35e12  # 3.35 TB/s HBM3
    dtype_bytes: int = 2             # BF16


MODELS: Dict[str, ModelConfig] = {
    "1B": ModelConfig(
        name="1B",
        layers=16,
        d_model=2048,
        d_ff=8192,
        n_heads=32,
        n_kv_heads=8,
        head_dim=64,
        local_enc_layers=1,
        local_dec_layers=4,
        local_d_model=768,
        local_d_ff=2048,
        local_window=512,
        entropy_model_params=25_000_000,
    ),
    "8B": ModelConfig(
        name="8B",
        layers=32,
        d_model=4096,
        d_ff=14336,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        local_enc_layers=1,
        local_dec_layers=6,
        local_d_model=1024,
        local_d_ff=3072,
        local_window=512,
        entropy_model_params=100_000_000,
    ),
    "70B": ModelConfig(
        name="70B",
        layers=80,
        d_model=8192,
        d_ff=28672,
        n_heads=64,
        n_kv_heads=8,
        head_dim=128,
        local_enc_layers=1,
        local_dec_layers=9,
        local_d_model=1024,
        local_d_ff=3072,
        local_window=512,
        entropy_model_params=100_000_000,
    ),
}


def bpe_metrics(
    cfg: ModelConfig,
    compression_bytes_per_tok: float,
    vocab_size: int,
    context_bytes: int = 16384,
    batch_size: int = 1,
    hw: HardwareSpec = HardwareSpec(),
    tied_embeddings: bool = False,
) -> Dict[str, float]:
    """Exact per-byte FLOPs, KV-cache footprint, and decode latency for BPE / SuperBPE."""
    seq_len = context_bytes / compression_bytes_per_tok
    f_lin = 2.0 * cfg.backbone_params
    # Causal decode attention at sequence length S: 2 * 2 * L * d * S (QK^T + PV)
    f_attn = 4.0 * cfg.layers * cfg.d_model * seq_len
    f_lm = 2.0 * cfg.d_model * vocab_size
    f_step = f_lin + f_attn + f_lm
    flops_per_byte = f_step / compression_bytes_per_tok

    # KV cache per token: 2 (K,V) * L * d_kv * dtype_bytes
    kv_bytes_per_tok = 2.0 * cfg.layers * cfg.d_kv * hw.dtype_bytes
    kv_bytes_per_input_byte = kv_bytes_per_tok / compression_bytes_per_tok
    kv_total_bytes = batch_size * seq_len * kv_bytes_per_tok

    # Weight traffic per decode step (backbone + LM head)
    lm_weight_bytes = cfg.d_model * vocab_size * hw.dtype_bytes
    backbone_weight_bytes = cfg.backbone_params * hw.dtype_bytes
    # Total static HBM (backbone + input emb + untied LM head)
    emb_multiplier = 1 if tied_embeddings else 2
    total_weight_gb = (
        backbone_weight_bytes + emb_multiplier * lm_weight_bytes
    ) / (1024**3)

    step_hbm_bytes = backbone_weight_bytes + lm_weight_bytes + kv_total_bytes
    t_compute = (batch_size * f_step) / hw.peak_flops
    t_mem = step_hbm_bytes / hw.hbm_bw_bytes_s
    step_latency_s = max(t_compute, t_mem)
    latency_us_per_byte = (step_latency_s / compression_bytes_per_tok) * 1e6

    return {
        "model": cfg.name,
        "compression": compression_bytes_per_tok,
        "vocab_size": float(vocab_size),
        "seq_len": seq_len,
        "flops_per_byte": flops_per_byte,
        "gflops_per_byte": flops_per_byte / 1e9,
        "kv_bytes_per_input_byte": kv_bytes_per_input_byte,
        "total_weight_gb": total_weight_gb,
        "decode_latency_us_per_byte": latency_us_per_byte,
        "is_memory_bound": float(t_mem >= t_compute),
    }


def blt_metrics(
    cfg: ModelConfig,
    mean_patch_bytes: float,
    context_bytes: int = 16384,
    batch_size: int = 1,
    hw: HardwareSpec = HardwareSpec(),
    include_entropy_model_in_decode: bool = True,
) -> Dict[str, float]:
    """Exact per-byte FLOPs, KV-cache footprint, and decode latency for BLT."""
    num_patches = context_bytes / mean_patch_bytes

    # Global latent transformer (runs once per patch)
    f_global_lin = 2.0 * cfg.backbone_params
    f_global_attn = 4.0 * cfg.layers * cfg.d_model * num_patches
    f_global_step = f_global_lin + f_global_attn

    # Local encoder + local decoder + lightweight entropy model (run once per byte)
    f_local_lin = 2.0 * cfg.local_params
    f_local_attn = (
        4.0
        * (cfg.local_enc_layers + cfg.local_dec_layers)
        * cfg.local_d_model
        * min(context_bytes, cfg.local_window)
    )
    f_entropy = (2.0 * cfg.entropy_model_params) if include_entropy_model_in_decode else 0.0
    f_local_per_byte = f_local_lin + f_local_attn + f_entropy

    flops_per_byte = f_local_per_byte + (f_global_step / mean_patch_bytes)

    # KV cache: global KV scales as 1/P; local sliding-window KV is O(W_loc) constant!
    global_kv_per_patch = 2.0 * cfg.layers * cfg.d_kv * hw.dtype_bytes
    local_kv_total_per_seq = (
        2.0
        * (cfg.local_enc_layers + cfg.local_dec_layers)
        * cfg.local_d_model
        * min(context_bytes, cfg.local_window)
        * hw.dtype_bytes
    )
    kv_bytes_per_input_byte = (
        global_kv_per_patch / mean_patch_bytes
        + local_kv_total_per_seq / context_bytes
    )
    global_kv_total = batch_size * num_patches * global_kv_per_patch
    local_kv_total = batch_size * local_kv_total_per_seq

    # Decode latency per byte:
    # - Local byte step runs every byte (reads local_params + entropy_model_params + local_kv)
    # - Global patch step runs once every mean_patch_bytes bytes (reads backbone + global_kv)
    local_weight_bytes = (
        cfg.local_params + (cfg.entropy_model_params if include_entropy_model_in_decode else 0)
    ) * hw.dtype_bytes
    global_weight_bytes = cfg.backbone_params * hw.dtype_bytes
    total_weight_gb = (global_weight_bytes + local_weight_bytes) / (1024**3)

    t_local_compute = (batch_size * f_local_per_byte) / hw.peak_flops
    t_local_mem = (local_weight_bytes + local_kv_total) / hw.hbm_bw_bytes_s
    t_local_per_byte = max(t_local_compute, t_local_mem)

    t_global_compute = (batch_size * f_global_step) / hw.peak_flops
    t_global_mem = (global_weight_bytes + global_kv_total) / hw.hbm_bw_bytes_s
    t_global_per_patch = max(t_global_compute, t_global_mem)

    latency_us_per_byte = (t_local_per_byte + t_global_per_patch / mean_patch_bytes) * 1e6

    return {
        "model": cfg.name,
        "mean_patch_bytes": mean_patch_bytes,
        "num_patches": num_patches,
        "flops_per_byte": flops_per_byte,
        "gflops_per_byte": flops_per_byte / 1e9,
        "local_flops_per_byte": f_local_per_byte,
        "global_flops_per_byte": f_global_step / mean_patch_bytes,
        "kv_bytes_per_input_byte": kv_bytes_per_input_byte,
        "total_weight_gb": total_weight_gb,
        "decode_latency_us_per_byte": latency_us_per_byte,
    }


def exact_blt_crossover_patch_size(
    cfg: ModelConfig,
    bpe_compression: float,
    vocab_size: int,
    context_bytes: int = 16384,
    include_entropy_model_in_decode: bool = True,
) -> float:
    """Exact closed-form positive root P* where BLT FLOPs/byte equals BPE FLOPs/byte.

    Equation:
      F_local + F_lin / P + A / P^2 = F_bpe_per_byte
    where A = 4 * L * d * context_bytes.
    Rearranging as a quadratic in u = 1/P:
      A * u^2 + F_lin * u - (F_bpe_per_byte - F_local) = 0
    """
    bpe = bpe_metrics(cfg, bpe_compression, vocab_size, context_bytes=context_bytes)
    f_bpe = bpe["flops_per_byte"]

    f_local = (
        2.0 * cfg.local_params
        + 4.0
        * (cfg.local_enc_layers + cfg.local_dec_layers)
        * cfg.local_d_model
        * min(context_bytes, cfg.local_window)
        + (2.0 * cfg.entropy_model_params if include_entropy_model_in_decode else 0.0)
    )
    rhs = f_bpe - f_local
    if rhs <= 0.0:
        return float("inf")

    f_lin = 2.0 * cfg.backbone_params
    A = 4.0 * cfg.layers * cfg.d_model * context_bytes
    # Positive root for u = 1/P
    disc = f_lin * f_lin + 4.0 * A * rhs
    u = (-f_lin + disc**0.5) / (2.0 * A)
    return 1.0 / u
