"""H100-SXM5 (TP=4, FP8) and B200-SXM (TP=2, FP8) hardware roofline model for
Span-Adaptive Diffusion-Autoregressive Hybrid Speculative Decoding.

Calibrated to Llama-3-70B FP8 target + 1.2B lightweight draft models
(matching `diffusion-llm-parallel-decode/` and `causal-speculative-verification-tree/`):
  - H100-SXM5 (TP=4, FP8): 4 x 1979 TFLOP/s (0.65 util), 4 x 3.35 TB/s HBM3 (0.80 util)
  - B200-SXM  (TP=2, FP8): 2 x 4500 TFLOP/s (0.65 util), 2 x 8.00 TB/s HBM3e (0.80 util)

Models:
  - Target AR verification pass for B requests x q_tokens_per_req query tokens over L KV tokens.
  - Block-Diffusion draft pass (1.2B, S_d parallel denoising steps over block size B_d with frozen prefix KV).
  - Causal AR / EAGLE-3 tree draft pass (1.2B, D sequential depth steps with small branching width).
  - Dual-head parallel draft pass (pays BOTH diffusion + AR draft latency every step — Dead End 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ModelConfig:
    name: str
    n_layers: int
    d_model: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    d_head: int
    weight_bytes_per_param: float = 1.0  # FP8
    kv_bytes_per_elem: float = 1.0       # FP8

    @property
    def linear_params_per_layer(self) -> int:
        qkv_o = (
            self.d_model * (self.n_heads * self.d_head)
            + 2 * self.d_model * (self.n_kv_heads * self.d_head)
            + self.d_model * self.d_model
        )
        ffn = 3 * self.d_model * self.d_ff
        return qkv_o + ffn

    @property
    def total_params(self) -> int:
        return self.n_layers * self.linear_params_per_layer

    @property
    def weight_bytes_total(self) -> float:
        return float(self.total_params) * self.weight_bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        return float(2 * self.n_layers * self.n_kv_heads * self.d_head) * self.kv_bytes_per_elem

    @property
    def linear_flops_per_token(self) -> float:
        return 2.0 * float(self.total_params)

    def attn_flops(self, q_tokens: int, kv_tokens: int) -> float:
        return 4.0 * float(self.n_layers * self.n_heads * self.d_head) * float(q_tokens) * float(kv_tokens)


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    tp: int
    peak_tflops_per_gpu: float
    hbm_tbps_per_gpu: float
    compute_util: float = 0.65
    bw_util: float = 0.80
    allreduce_lat_us: float = 12.0

    @property
    def eff_flops_per_sec(self) -> float:
        return self.tp * self.peak_tflops_per_gpu * 1e12 * self.compute_util

    @property
    def eff_bytes_per_sec(self) -> float:
        return self.tp * self.hbm_tbps_per_gpu * 1e12 * self.bw_util

    @property
    def ridge_point(self) -> float:
        """FLOPs/byte ridge point separating memory-bound from compute-bound regimes."""
        return self.eff_flops_per_sec / self.eff_bytes_per_sec

    def tp_comm_sec(self, model: ModelConfig) -> float:
        return 2.0 * model.n_layers * self.allreduce_lat_us * 1e-6


LLAMA70B_TARGET = ModelConfig(
    name="Llama-3-70B-FP8",
    n_layers=80,
    d_model=8192,
    d_ff=28672,
    n_heads=64,
    n_kv_heads=8,
    d_head=128,
)

DRAFT_1_2B = ModelConfig(
    name="Draft-1.2B-FP8",
    n_layers=16,
    d_model=2048,
    d_ff=8192,
    n_heads=16,
    n_kv_heads=4,
    d_head=128,
)

H100_TP4 = HardwareSpec(
    name="H100-SXM5-TP4-FP8",
    tp=4,
    peak_tflops_per_gpu=1979.0,
    hbm_tbps_per_gpu=3.35,
    allreduce_lat_us=12.0,
)

B200_TP2 = HardwareSpec(
    name="B200-SXM-TP2-FP8",
    tp=2,
    peak_tflops_per_gpu=4500.0,
    hbm_tbps_per_gpu=8.00,
    allreduce_lat_us=9.0,
)


def forward_pass_ms(
    hw: HardwareSpec,
    model: ModelConfig,
    B: int,
    q_tokens_per_req: int,
    kv_tokens_per_req: int,
    tp_comm_scale: float = 1.0,
) -> float:
    """Roofline latency (ms) for a single Transformer forward pass."""
    total_q = B * q_tokens_per_req
    flops = total_q * model.linear_flops_per_token + B * model.attn_flops(q_tokens_per_req, kv_tokens_per_req)
    total_bytes = model.weight_bytes_total + B * kv_tokens_per_req * model.kv_bytes_per_token
    t_compute = flops / hw.eff_flops_per_sec
    t_mem = total_bytes / hw.eff_bytes_per_sec
    t_comm = hw.tp_comm_sec(model) * tp_comm_scale
    return (max(t_compute, t_mem) + t_comm) * 1e3


def ar_step_ms(hw: HardwareSpec, B: int, L: int) -> float:
    """Single Autoregressive target decode step (ms/token/request)."""
    return forward_pass_ms(hw, LLAMA70B_TARGET, B=B, q_tokens_per_req=1, kv_tokens_per_req=L)


def target_verify_ms(hw: HardwareSpec, B: int, L: int, n_verify_tokens: int) -> float:
    """Single parallel target AR verification pass over `n_verify_tokens` candidate tokens."""
    return forward_pass_ms(
        hw,
        LLAMA70B_TARGET,
        B=B,
        q_tokens_per_req=n_verify_tokens,
        kv_tokens_per_req=L + n_verify_tokens,
    )


def diff_draft_ms(hw: HardwareSpec, B: int, L: int, block_size: int, denoise_steps: int = 2) -> float:
    """Semi-autoregressive block-diffusion draft latency (ms) with exact prefix KV freezing.

    Runs `denoise_steps` parallel forward passes of the 1.2B block-diffusion draft head
    (no TP all-reduce overhead since 1.2B draft fits replicated on each GPU).
    """
    per_step = forward_pass_ms(
        hw,
        DRAFT_1_2B,
        B=B,
        q_tokens_per_req=block_size,
        kv_tokens_per_req=L + block_size,
        tp_comm_scale=0.0,
    )
    return denoise_steps * per_step


def ar_tree_draft_ms(hw: HardwareSpec, B: int, L: int, tree_depth: int, avg_width: int = 2) -> float:
    """Causal AR / EAGLE-3 tree draft latency (ms): `tree_depth` sequential draft steps."""
    per_step = forward_pass_ms(
        hw,
        DRAFT_1_2B,
        B=B,
        q_tokens_per_req=avg_width,
        kv_tokens_per_req=L + tree_depth,
        tp_comm_scale=0.0,
    )
    return tree_depth * per_step


def diffspec_round_ms(
    hw: HardwareSpec, B: int, L: int, block_size: int, denoise_steps: int = 2
) -> float:
    """Total step latency (ms) for one `DiffSpec-Hybrid-Exact` round:
    parallel block-diffusion draft + single-pass exact AR target verification."""
    return diff_draft_ms(hw, B, L, block_size, denoise_steps) + target_verify_ms(hw, B, L, block_size)


def artree_round_ms(
    hw: HardwareSpec, B: int, L: int, tree_nodes: int, tree_depth: int
) -> float:
    """Total step latency (ms) for one `EntropyMorph-SpecTree` round:
    sequential causal draft + single-pass exact tree-mask target verification."""
    avg_width = max(1, (tree_nodes + max(1, tree_depth) - 1) // max(1, tree_depth))
    return ar_tree_draft_ms(hw, B, L, tree_depth, avg_width) + target_verify_ms(hw, B, L, tree_nodes)


def dual_head_round_ms(
    hw: HardwareSpec,
    B: int,
    L: int,
    block_size: int,
    denoise_steps: int,
    tree_nodes: int,
    tree_depth: int,
    chosen_verify_tokens: int,
) -> float:
    """Dead End 3: Runs BOTH diffusion draft and AR tree draft every step, then verifies chosen."""
    avg_width = max(1, (tree_nodes + max(1, tree_depth) - 1) // max(1, tree_depth))
    c_diff = diff_draft_ms(hw, B, L, block_size, denoise_steps)
    c_ar = ar_tree_draft_ms(hw, B, L, tree_depth, avg_width)
    c_ver = target_verify_ms(hw, B, L, chosen_verify_tokens)
    return c_diff + c_ar + c_ver


def is_verify_compute_bound(hw: HardwareSpec, B: int, L: int, n_verify_tokens: int) -> Tuple[bool, float]:
    """Return (is_compute_bound, arithmetic_intensity_flops_per_byte) for target verification."""
    total_q = B * n_verify_tokens
    flops = total_q * LLAMA70B_TARGET.linear_flops_per_token + B * LLAMA70B_TARGET.attn_flops(
        n_verify_tokens, L + n_verify_tokens
    )
    total_bytes = LLAMA70B_TARGET.weight_bytes_total + B * (L + n_verify_tokens) * LLAMA70B_TARGET.kv_bytes_per_token
    ai = flops / total_bytes
    return (ai >= hw.ridge_point, ai)
