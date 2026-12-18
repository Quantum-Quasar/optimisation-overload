"""LLM decode & prefill operator graphs for 70B Dense and 671B-MoE architectures.

Captures exact per-operator FLOPs, weight/KV byte traffic, arithmetic intensity,
bank-aligned vs unaligned reduction traffic, and MoE active-expert routing occupancy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class ModelSpec:
    """Transformer architecture parameters."""

    name: str
    num_layers: int
    d_model: int
    d_ff: int
    n_q_heads: int
    n_kv_heads: int
    d_head: int
    is_moe: bool = False
    num_routed_experts: int = 1
    top_k_experts: int = 1
    num_shared_experts: int = 0
    d_moe_ff: int = 0
    mla_kv_lora_rank: int = 0
    mla_rope_dim: int = 0

    @property
    def gqa_group_size(self) -> int:
        return self.n_q_heads // self.n_kv_heads

    @property
    def total_params_b(self) -> float:
        attn_params = (
            self.d_model * (self.n_q_heads * self.d_head)
            + 2 * self.d_model * (self.n_kv_heads * self.d_head)
            + (self.n_q_heads * self.d_head) * self.d_model
        )
        if self.is_moe:
            moe_params = (
                (self.num_routed_experts + self.num_shared_experts)
                * 3
                * self.d_model
                * self.d_moe_ff
            )
            layer_params = attn_params + moe_params
        else:
            layer_params = attn_params + 3 * self.d_model * self.d_ff
        return (self.num_layers * layer_params) / 1e9

    def expected_active_experts(self, batch_size: int) -> float:
        """Expected distinct routed experts activated across a batch of B tokens
        under uniform load-balanced routing: E * (1 - (1 - k/E)^B).
        """
        if not self.is_moe:
            return 1.0
        p_not_chosen = 1.0 - (self.top_k_experts / self.num_routed_experts)
        return self.num_routed_experts * (1.0 - (p_not_chosen**batch_size))

    def effective_expert_batch(self, batch_size: int) -> float:
        """Average tokens routed to each active expert: B * k / E_active(B)."""
        if not self.is_moe:
            return float(batch_size)
        e_act = self.expected_active_experts(batch_size)
        return (batch_size * self.top_k_experts) / max(1e-9, e_act)


@dataclass(frozen=True)
class DecodeOperator:
    """Single operator inside one transformer decode layer."""

    name: str
    category: str  # "dense_proj" | "kv_attn" | "dense_ffn" | "moe_routed" | "moe_shared"
    flops: float  # Total FLOPs across batch B for this layer
    bytes_read: float  # Weight or KV bytes read from HBM
    output_bytes: float  # Output activation bytes written back
    aligned_pin_bytes: float  # Pin traffic under bank-aligned reduction (bytes)
    unaligned_pin_bytes: float  # Pin traffic under unaligned K-split / score transfer (bytes)
    precision: str  # "fp16" | "int4"
    effective_batch: float  # Effective batch reuse of weights/KV
    kv_seq_len: int = 0  # Non-zero only for KV attention

    @property
    def ai(self) -> float:
        """Arithmetic intensity (FLOP / byte read)."""
        return self.flops / max(1.0, self.bytes_read)


def weight_bytes_per_param(precision: str) -> float:
    """Effective storage bytes per weight parameter (including INT4 group-128 scales)."""
    if precision == "fp16":
        return 2.0
    if precision == "fp8":
        return 1.0
    if precision == "int4":
        return 0.53125
    raise ValueError(f"Unsupported precision: {precision}")


def build_decode_layer_ops(
    model: ModelSpec,
    batch_size: int,
    context_len: int,
    weight_precision: str = "fp16",
    kv_precision: str = "fp16",
    num_stacks: int = 8,
    pseudo_channels_per_stack: int = 64,
) -> List[DecodeOperator]:
    """Construct exact per-layer operator list for a decode step of (B, L)."""
    b_w = weight_bytes_per_param(weight_precision)
    b_kv = 2.0 if kv_precision == "fp16" else 1.0
    b_act = 2.0  # FP16 activations
    total_pcs = num_stacks * pseudo_channels_per_stack  # 512 pseudo-channels across 8 stacks

    ops: List[DecodeOperator] = []

    # 1. QKV + O Projections (dense, shared across all B tokens)
    q_dim = model.n_q_heads * model.d_head
    kv_dim = model.n_kv_heads * model.d_head
    proj_params = model.d_model * (q_dim + 2 * kv_dim) + q_dim * model.d_model
    proj_flops = 2.0 * batch_size * proj_params
    proj_bytes = proj_params * b_w
    proj_out_bytes = batch_size * (q_dim + 2 * kv_dim + model.d_model) * b_act
    # Bank-aligned output-stationary split: only output activations cross pins (1x)
    proj_aligned_pin = proj_out_bytes
    # Unaligned K-split across all 512 pseudo-channels: each PC streams partial sums over pins
    proj_unaligned_pin = proj_out_bytes * total_pcs
    ops.append(
        DecodeOperator(
            name="qkv_o_proj",
            category="dense_proj",
            flops=proj_flops,
            bytes_read=proj_bytes,
            output_bytes=proj_out_bytes,
            aligned_pin_bytes=proj_aligned_pin,
            unaligned_pin_bytes=proj_unaligned_pin,
            precision=weight_precision,
            effective_batch=float(batch_size),
        )
    )

    # 2. KV-Cache Attention Scoring (Q*K^T + P*V)
    if model.mla_kv_lora_rank > 0:
        kv_bytes_per_tok = (model.mla_kv_lora_rank + model.mla_rope_dim) * b_kv
        kv_bytes = batch_size * context_len * kv_bytes_per_tok
        attn_flops = (
            2.0
            * batch_size
            * context_len
            * model.n_q_heads
            * (2 * model.mla_kv_lora_rank + model.mla_rope_dim)
        )
    else:
        kv_bytes = batch_size * context_len * 2.0 * model.n_kv_heads * model.d_head * b_kv
        attn_flops = 4.0 * batch_size * context_len * model.n_q_heads * model.d_head

    attn_out_bytes = batch_size * model.n_q_heads * model.d_head * b_act
    # BankTileStream-PIM: each stack streams online (m_s, l_s, o_s) -> num_stacks * B * n_q * (d_head + 2)
    attn_aligned_pin = num_stacks * batch_size * model.n_q_heads * (model.d_head + 2) * b_act
    # Unaligned cross-stack reduction: streams raw O(B * n_q * L) scores + partial V reductions over pins
    attn_unaligned_pin = (
        batch_size * model.n_q_heads * context_len * b_act * 2.0
        + total_pcs * attn_out_bytes
    )
    ops.append(
        DecodeOperator(
            name="kv_cache_attn",
            category="kv_attn",
            flops=attn_flops,
            bytes_read=kv_bytes,
            output_bytes=attn_out_bytes,
            aligned_pin_bytes=attn_aligned_pin,
            unaligned_pin_bytes=attn_unaligned_pin,
            precision="fp16",
            effective_batch=1.0,
            kv_seq_len=context_len,
        )
    )

    # 3. Feed-Forward Network (Dense or MoE)
    if not model.is_moe:
        ffn_params = 3 * model.d_model * model.d_ff
        ffn_flops = 2.0 * batch_size * ffn_params
        ffn_bytes = ffn_params * b_w
        ffn_out_bytes = batch_size * model.d_model * b_act
        ops.append(
            DecodeOperator(
                name="dense_ffn",
                category="dense_ffn",
                flops=ffn_flops,
                bytes_read=ffn_bytes,
                output_bytes=ffn_out_bytes,
                aligned_pin_bytes=ffn_out_bytes,
                unaligned_pin_bytes=ffn_out_bytes * total_pcs,
                precision=weight_precision,
                effective_batch=float(batch_size),
            )
        )
    else:
        if model.num_shared_experts > 0:
            sh_params = model.num_shared_experts * 3 * model.d_model * model.d_moe_ff
            sh_flops = 2.0 * batch_size * sh_params
            sh_bytes = sh_params * b_w
            sh_out_bytes = batch_size * model.d_model * b_act
            ops.append(
                DecodeOperator(
                    name="moe_shared_ffn",
                    category="moe_shared",
                    flops=sh_flops,
                    bytes_read=sh_bytes,
                    output_bytes=sh_out_bytes,
                    aligned_pin_bytes=sh_out_bytes,
                    unaligned_pin_bytes=sh_out_bytes * total_pcs,
                    precision=weight_precision,
                    effective_batch=float(batch_size),
                )
            )

        e_active = model.expected_active_experts(batch_size)
        b_eff = model.effective_expert_batch(batch_size)
        per_expert_params = 3 * model.d_model * model.d_moe_ff
        routed_flops = 2.0 * batch_size * model.top_k_experts * per_expert_params
        routed_bytes = e_active * per_expert_params * b_w
        routed_out_bytes = batch_size * model.top_k_experts * model.d_model * b_act
        ops.append(
            DecodeOperator(
                name="moe_routed_ffn",
                category="moe_routed",
                flops=routed_flops,
                bytes_read=routed_bytes,
                output_bytes=routed_out_bytes,
                aligned_pin_bytes=routed_out_bytes,
                unaligned_pin_bytes=routed_out_bytes * total_pcs,
                precision=weight_precision,
                effective_batch=b_eff,
            )
        )

    return ops


LLAMA3_70B_DENSE = ModelSpec(
    name="Llama-3-70B-Dense",
    num_layers=80,
    d_model=8192,
    d_ff=28672,
    n_q_heads=64,
    n_kv_heads=8,
    d_head=128,
    is_moe=False,
)

DEEPSEEK_671B_MOE = ModelSpec(
    name="DeepSeek-671B-MoE",
    num_layers=61,
    d_model=7168,
    d_ff=18432,
    n_q_heads=128,
    n_kv_heads=16,
    d_head=128,
    is_moe=True,
    num_routed_experts=256,
    top_k_experts=8,
    num_shared_experts=1,
    d_moe_ff=2048,
    mla_kv_lora_rank=0,
)
