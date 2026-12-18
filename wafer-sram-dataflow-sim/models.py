"""Exact architectural specifications and decode FLOPs/memory models for Llama-3 family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ModelSpec:
    """Dense Transformer LLM architecture specification (Llama-3 GQA + SwiGLU)."""

    name: str
    n_layers: int
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    d_head: int
    d_ff: int
    vocab_size: int = 128_256

    @property
    def params_per_layer(self) -> int:
        """Exact parameter count in one Transformer block (QKV, O, SwiGLU MLP, RMSNorm)."""
        q_params = self.d_model * (self.n_q_heads * self.d_head)
        kv_params = 2 * self.d_model * (self.n_kv_heads * self.d_head)
        o_params = (self.n_q_heads * self.d_head) * self.d_model
        mlp_params = 3 * self.d_model * self.d_ff  # SwiGLU: gate, up, down
        norm_params = 2 * self.d_model
        return q_params + kv_params + o_params + mlp_params + norm_params

    @property
    def non_embedding_params(self) -> int:
        return self.n_layers * self.params_per_layer + self.d_model

    @property
    def embedding_and_head_params(self) -> int:
        # Llama-3 uses untied input embedding and output LM head.
        return 2 * self.vocab_size * self.d_model

    @property
    def total_params(self) -> int:
        return self.non_embedding_params + self.embedding_and_head_params

    @property
    def active_linear_params(self) -> int:
        """Parameters participating in matrix-vector / GEMM projections per decode step."""
        return self.non_embedding_params + self.vocab_size * self.d_model

    def weight_bytes(self, weight_dtype_bytes: float = 1.0) -> float:
        """Total model weight footprint in bytes (embedding + layers + LM head)."""
        # Keep embeddings & norms at least FP16 (2 B) for numerical fidelity; linear weights at weight_dtype_bytes.
        linear_bytes = self.active_linear_params * weight_dtype_bytes
        emb_bytes = self.vocab_size * self.d_model * max(weight_dtype_bytes, 1.0)
        return float(linear_bytes + emb_bytes)

    def kv_bytes_per_token(self, kv_dtype_bytes: float = 1.0) -> float:
        """Total K+V cache bytes stored per sequence token across all layers."""
        return float(2 * self.n_layers * self.n_kv_heads * self.d_head * kv_dtype_bytes)

    def kv_cache_bytes(self, batch_size: int, seq_len: int, kv_dtype_bytes: float = 1.0) -> float:
        """Total KV cache footprint in bytes for `batch_size` sequences of length `seq_len`."""
        return float(batch_size * seq_len) * self.kv_bytes_per_token(kv_dtype_bytes)

    def decode_projection_flops(self, batch_size: int) -> float:
        """FLOPs for all linear projections (QKV, O, SwiGLU MLP, LM head) in 1 decode step."""
        return float(2 * batch_size * self.active_linear_params)

    def decode_attention_flops(self, batch_size: int, seq_len: int) -> float:
        """FLOPs for GQA attention (QK^T and PV) across all layers in 1 decode step."""
        return float(4 * batch_size * self.n_layers * self.n_q_heads * self.d_head * seq_len)

    def decode_total_flops(self, batch_size: int, seq_len: int) -> float:
        return self.decode_projection_flops(batch_size) + self.decode_attention_flops(batch_size, seq_len)

    def decode_activation_bytes(self, batch_size: int, act_dtype_bytes: float = 2.0) -> float:
        """Residual/activation read-write traffic across layers in 1 decode step (FP16/BF16)."""
        return float(4 * batch_size * self.n_layers * self.d_model * act_dtype_bytes)

    def decode_total_bytes(
        self,
        batch_size: int,
        seq_len: int,
        weight_dtype_bytes: float = 1.0,
        kv_dtype_bytes: float = 1.0,
        act_dtype_bytes: float = 2.0,
    ) -> float:
        """Total memory traffic (weights read once + KV read + new KV write + activations)."""
        w_bytes = self.weight_bytes(weight_dtype_bytes)
        kv_read = self.kv_cache_bytes(batch_size, seq_len, kv_dtype_bytes)
        kv_write = batch_size * self.kv_bytes_per_token(kv_dtype_bytes)
        act_bytes = self.decode_activation_bytes(batch_size, act_dtype_bytes)
        return float(w_bytes + kv_read + kv_write + act_bytes)

    def arithmetic_intensity(
        self,
        batch_size: int,
        seq_len: int,
        weight_dtype_bytes: float = 1.0,
        kv_dtype_bytes: float = 1.0,
    ) -> float:
        """Operational intensity (FLOPs / byte) of one autoregressive decode step."""
        flops = self.decode_total_flops(batch_size, seq_len)
        mem_bytes = self.decode_total_bytes(batch_size, seq_len, weight_dtype_bytes, kv_dtype_bytes)
        return flops / mem_bytes


LLAMA3_8B = ModelSpec(
    name="Llama-3-8B",
    n_layers=32,
    d_model=4096,
    n_q_heads=32,
    n_kv_heads=8,
    d_head=128,
    d_ff=14336,
)

LLAMA3_70B = ModelSpec(
    name="Llama-3-70B",
    n_layers=80,
    d_model=8192,
    n_q_heads=64,
    n_kv_heads=8,
    d_head=128,
    d_ff=28672,
)

LLAMA3_405B = ModelSpec(
    name="Llama-3-405B",
    n_layers=126,
    d_model=16384,
    n_q_heads=128,
    n_kv_heads=8,
    d_head=128,
    d_ff=53248,
)

MODELS: Dict[str, ModelSpec] = {
    "8B": LLAMA3_8B,
    "70B": LLAMA3_70B,
    "405B": LLAMA3_405B,
}
