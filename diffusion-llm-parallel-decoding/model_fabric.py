"""Roofline hardware and Transformer cost model for Diffusion LLM vs AR decoding.

Models an 8B Llama-3-class BF16 Transformer running on 1x H100-80GB SXM GPU:
  - 32 layers, d_model=4096, 32 Q heads, 8 KV heads (GQA 4:1), d_head=128
  - Active weights: 16.0 GB (8B params x 2 bytes BF16)
  - KV cache: 128 KB/token (2 * 32 * 8 * 128 * 2 bytes)
  - Linear FLOPs: 16 GFLOPs/token; Attention FLOPs: 0.524288 MFLOPs * q * kv
  - H100 SXM effective roofline: 640 TFLOPs/s BF16 compute, 2.8 TB/s HBM3 bandwidth
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelGPUProfile:
    """Hardware and Transformer architecture parameters."""

    # 8B Llama-3-class BF16 architecture
    num_params_b: float = 8.0
    bytes_per_param: int = 2
    num_layers: int = 32
    hidden_dim: int = 4096
    num_kv_heads: int = 8
    head_dim: int = 128

    # H100-80GB SXM effective roofline
    compute_tflops_eff: float = 640.0  # ~65% of 989 TFLOPs BF16 peak
    hbm_bw_tbps_eff: float = 2.80  # ~84% of 3.35 TB/s HBM3 peak
    kernel_launch_ms: float = 0.04  # 40 us CUDA-graph step overhead

    # EAGLE-3 lightweight draft head latency per drafted token (ms)
    eagle3_draft_ms_per_tok: float = 0.35

    @property
    def weight_bytes(self) -> float:
        """Total model weight bytes streamed per forward step."""
        return self.num_params_b * 1e9 * float(self.bytes_per_param)

    @property
    def kv_bytes_per_token(self) -> float:
        """Exact KV-cache bytes per token across all layers (K and V)."""
        return float(2 * self.num_layers * self.num_kv_heads * self.head_dim * self.bytes_per_param)

    @property
    def linear_flops_per_token(self) -> float:
        """Exact linear projection FLOPs (2 * N_params) per query token."""
        return 2.0 * self.num_params_b * 1e9

    @property
    def attn_flops_per_q_kv(self) -> float:
        """Exact attention QK^T + AV FLOPs per (query, key/value) pair across all layers."""
        return float(4 * self.num_layers * self.hidden_dim)

    def forward_step_ms(self, q_tokens: int, kv_tokens: int) -> tuple[float, float, float, bool]:
        """Compute roofline forward step latency (ms), FLOPs, bytes moved, and compute-bound flag."""
        if q_tokens < 1 or kv_tokens < 1:
            raise ValueError("q_tokens and kv_tokens must be >= 1")
        bytes_moved = self.weight_bytes + float(kv_tokens) * self.kv_bytes_per_token
        flops = (
            float(q_tokens) * self.linear_flops_per_token
            + self.attn_flops_per_q_kv * float(q_tokens) * float(kv_tokens)
        )
        mem_ms = (bytes_moved / (self.hbm_bw_tbps_eff * 1e12)) * 1000.0
        comp_ms = (flops / (self.compute_tflops_eff * 1e12)) * 1000.0
        is_compute_bound = comp_ms > mem_ms
        return self.kernel_launch_ms + max(mem_ms, comp_ms), flops, bytes_moved, is_compute_bound

    def ridge_point_tokens(self, kv_tokens: int = 1024) -> float:
        """Approximate query batch size q where compute_time == memory_time."""
        bytes_moved = self.weight_bytes + float(kv_tokens) * self.kv_bytes_per_token
        mem_s = bytes_moved / (self.hbm_bw_tbps_eff * 1e12)
        flops_per_q = self.linear_flops_per_token + self.attn_flops_per_q_kv * float(kv_tokens)
        return (mem_s * self.compute_tflops_eff * 1e12) / flops_per_q

    def full_mdlm_crossover_length(self, k_unmask: float, ref_tok_per_s: float) -> int:
        """Smallest total sequence length L* where Full-MDLM throughput drops below ref_tok_per_s."""
        for length in range(64, 32769, 32):
            step_ms, _, _, _ = self.forward_step_ms(q_tokens=length, kv_tokens=length)
            mdlm_tps = (k_unmask * 1000.0) / step_ms
            if mdlm_tps < ref_tok_per_s:
                return length
        return 32768


def default_h100_8b_profile() -> ModelGPUProfile:
    """Return canonical 8B BF16 on 1x H100-80GB SXM profile."""
    return ModelGPUProfile()
