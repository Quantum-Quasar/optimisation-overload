"""Fine-grained Transformer layer computation graph with exact per-operator bytes and FLOPs.

Models modern Llama-style Transformer layers (RMSNorm, QKV proj, RoPE, FlashAttention-2/3 O(L)
vs. Eager O(L^2) attention, O proj, Dropout/Residual, SwiGLU MLP Gate/Up, SiLU*Mul, Down proj)
for 7B and 70B architectures across L in {4K, 16K, 64K, 128K}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


AttentionMode = Literal["flash", "eager"]


@dataclass(frozen=True)
class ModelConfig:
    """Transformer architecture configuration."""

    name: str
    num_layers: int
    hidden_size: int           # d
    num_q_heads: int           # H_q
    num_kv_heads: int          # H_kv (GQA)
    ffn_hidden_size: int       # d_ff (SwiGLU intermediate)
    vocab_size: int = 128256
    bytes_per_elem: int = 2    # BF16 activations

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_q_heads

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def params_per_layer(self) -> int:
        d = self.hidden_size
        kv = self.kv_dim
        dff = self.ffn_hidden_size
        # Q, K, V, O + Gate, Up, Down + 2 RMSNorms
        attn_params = d * (d + 2 * kv) + d * d
        mlp_params = 3 * d * dff
        norm_params = 2 * d
        return attn_params + mlp_params + norm_params

    @property
    def total_params(self) -> int:
        # Transformer layers + input embedding + lm_head (untied)
        return self.num_layers * self.params_per_layer + 2 * self.vocab_size * self.hidden_size

    def static_memory_bytes(self, fsdp_dp_degree: int = 1, tp_degree: int = 1) -> int:
        """Approximate static HBM per GPU for BF16 weights/grads + FP32 AdamW states (16 B/param).

        Under ZeRO-3 / FSDP + TP, static parameters/grads/optimizer states shard across
        `fsdp_dp_degree * tp_degree` ranks, plus 1 unsharded layer weight buffer (~2 * layer_params).
        """
        shard = max(1, fsdp_dp_degree * tp_degree)
        sharded_states = int((self.total_params * 16) // shard)
        allgather_buf = self.params_per_layer * 4  # BF16 param + grad prefetch buffer
        return sharded_states + allgather_buf


# Standard Llama-7B (MHA, ~6.7B) and Llama-70B (GQA-8, ~70.6B) configs
LLAMA_7B = ModelConfig(
    name="Llama-7B",
    num_layers=32,
    hidden_size=4096,
    num_q_heads=32,
    num_kv_heads=32,
    ffn_hidden_size=11008,
    vocab_size=32000,
)

LLAMA_70B = ModelConfig(
    name="Llama-70B",
    num_layers=80,
    hidden_size=8192,
    num_q_heads=64,
    num_kv_heads=8,
    ffn_hidden_size=28672,
    vocab_size=128256,
)

MODEL_CATALOG: dict[str, ModelConfig] = {
    "7b": LLAMA_7B,
    "70b": LLAMA_70B,
}


@dataclass(frozen=True)
class OpNode:
    """Single operator inside a Transformer layer computation graph.

    Attributes:
        index: Topological index inside the layer (0..K-1).
        name: Human-readable operator identifier.
        category: One of {'norm', 'gemm', 'attention', 'elementwise', 'dropout', 'softmax'}.
        activation_bytes: Size of activation tensor(s) produced by this op that must be
            saved for backward if not recomputed (bytes).
        fwd_flops: Forward-pass floating-point operations (exact MAC = 2 FLOPs).
        bwd_flops: Backward-pass FLOPs (typically ~2x fwd_flops for GEMMs/elementwise,
            ~2.5x for FlashAttention because FlashAttn backward recomputes S/P in SRAM).
        fwd_hbm_io_bytes: HBM read+write traffic for running this op forward (used for
            roofline wall-clock timing, crucial for memory-bound elementwise/norm ops).
        bwd_hbm_io_bytes: HBM read+write traffic for backward pass of this op.
        depends_on: Index of upstream operator needed to recompute this op (-1 means layer input x_l).
        subblock: 0 for Attention sub-block, 1 for MLP sub-block (residual boundary between them).
    """

    index: int
    name: str
    category: str
    activation_bytes: int
    fwd_flops: float
    bwd_flops: float
    fwd_hbm_io_bytes: int
    bwd_hbm_io_bytes: int
    depends_on: int
    subblock: int

    @property
    def bytes_per_flop(self) -> float:
        """Bytes of activation memory saved per recomputation FLOP."""
        if self.fwd_flops <= 0:
            return float("inf")
        return self.activation_bytes / self.fwd_flops


@dataclass(frozen=True)
class TransformerGraph:
    """Complete multi-layer Transformer computation graph."""

    model: ModelConfig
    batch_size: int
    seq_len: int
    attention_mode: AttentionMode
    tp_degree: int
    layer_input_bytes: int            # Boundary tensor x_l between layers
    ops: tuple[OpNode, ...]           # Per-layer operator DAG (replicated across num_layers)
    num_layers: int

    @property
    def per_layer_activation_bytes(self) -> int:
        """Total activation bytes stored per layer with NO checkpointing (excluding x_0)."""
        return sum(op.activation_bytes for op in self.ops)

    @property
    def total_activation_bytes(self) -> int:
        """Total activation bytes across all layers with NO checkpointing."""
        return self.layer_input_bytes + self.num_layers * self.per_layer_activation_bytes

    @property
    def per_layer_fwd_flops(self) -> float:
        return sum(op.fwd_flops for op in self.ops)

    @property
    def per_layer_bwd_flops(self) -> float:
        return sum(op.bwd_flops for op in self.ops)

    @property
    def total_base_flops(self) -> float:
        """Total forward + backward FLOPs with zero recomputation."""
        return self.num_layers * (self.per_layer_fwd_flops + self.per_layer_bwd_flops)

    @property
    def per_layer_fwd_io_bytes(self) -> int:
        return sum(op.fwd_hbm_io_bytes for op in self.ops)

    @property
    def per_layer_bwd_io_bytes(self) -> int:
        return sum(op.bwd_hbm_io_bytes for op in self.ops)


def build_transformer_graph(
    model: ModelConfig,
    seq_len: int,
    batch_size: int = 1,
    attention_mode: AttentionMode = "flash",
    tp_degree: int = 1,
    num_layers_override: int | None = None,
) -> TransformerGraph:
    """Construct exact per-operator Transformer layer graph.

    Under Tensor Parallelism (tp_degree >= 1) with Sequence Parallelism (Megatron SP),
    activations and FLOPs per GPU scale by 1/tp_degree.
    """
    if tp_degree < 1:
        raise ValueError("tp_degree must be >= 1")
    B = batch_size
    L = seq_len
    d = model.hidden_size
    Hq = model.num_q_heads
    Hkv = model.num_kv_heads
    dh = model.head_dim
    kv_dim = Hkv * dh
    dff = model.ffn_hidden_size
    b = model.bytes_per_elem
    tp = tp_degree

    # Per-GPU effective dimensions under TP+SP
    # Sequence-parallel norms/dropouts shard L by tp; TP projections shard heads/dff by tp.
    BL = B * L
    BL_sp = BL // tp
    d_tp = d // tp
    kv_tp = max(dh, kv_dim // tp) if kv_dim >= tp else kv_dim
    Hq_tp = max(1, Hq // tp)
    dff_tp = dff // tp

    # Layer input residual x_l (sharded along sequence in SP)
    x_bytes = BL_sp * d * b

    ops: list[OpNode] = []

    # 0. attn_rmsnorm: h1 = RMSNorm(x_l)
    # Needed by QKV proj backward. Very cheap: ~4 FLOPs/elem; HBM IO = read x + write h1.
    attn_norm_act = BL_sp * d * b + BL_sp * 4  # BF16 h1 + FP32 rstd
    attn_norm_flops = 4.0 * BL_sp * d
    ops.append(
        OpNode(
            index=0,
            name="attn_rmsnorm",
            category="norm",
            activation_bytes=attn_norm_act,
            fwd_flops=attn_norm_flops,
            bwd_flops=2.0 * attn_norm_flops,
            fwd_hbm_io_bytes=2 * BL_sp * d * b,
            bwd_hbm_io_bytes=3 * BL_sp * d * b,
            depends_on=-1,
            subblock=0,
        )
    )

    # 1. qkv_proj (+ fused RoPE): Q, K, V = RoPE(h1 @ W_qkv)
    # Q: [B, L, d/tp], K,V: [B, L, kv_tp]. Needed by Attention backward.
    qkv_out_elems = BL * (d_tp + 2 * kv_tp)
    qkv_act = qkv_out_elems * b
    qkv_flops = 2.0 * BL * d * (d_tp + 2 * kv_tp) + 6.0 * BL * (d_tp + kv_tp)
    qkv_weight_bytes = d * (d_tp + 2 * kv_tp) * b
    ops.append(
        OpNode(
            index=1,
            name="qkv_proj",
            category="gemm",
            activation_bytes=qkv_act,
            fwd_flops=qkv_flops,
            bwd_flops=2.0 * qkv_flops,
            fwd_hbm_io_bytes=BL * d * b + qkv_act + qkv_weight_bytes,
            bwd_hbm_io_bytes=2 * (BL * d * b + qkv_act + qkv_weight_bytes),
            depends_on=0,
            subblock=0,
        )
    )

    # 2. attention_core: FlashAttention-2/3 O(L) vs Eager O(L^2)
    # Causal attention FLOPs: 0.5 * (2*B*Hq*L^2*dh + 2*B*Hq*L^2*dh) = 2 * B * Hq_tp * L^2 * dh
    attn_matmul_flops = 2.0 * B * Hq_tp * (L ** 2) * dh
    softmax_flops = 5.0 * 0.5 * B * Hq_tp * (L ** 2)  # Causal lower-triangle softmax
    if attention_mode == "flash":
        # FlashAttention-2/3 saves only output O ([B, L, d/tp] BF16) + logsumexp ([B, Hq/tp, L] FP32).
        # Backward recomputes QK^T and softmax in SRAM (~2.5x forward FLOPs).
        attn_act = BL * d_tp * b + B * Hq_tp * L * 4
        attn_fwd_flops = attn_matmul_flops + softmax_flops
        attn_bwd_flops = 2.5 * attn_matmul_flops + 2.0 * softmax_flops
        attn_fwd_io = qkv_act + attn_act
        attn_bwd_io = 3 * (qkv_act + attn_act)
        ops.append(
            OpNode(
                index=2,
                name="flash_attn",
                category="attention",
                activation_bytes=attn_act,
                fwd_flops=attn_fwd_flops,
                bwd_flops=attn_bwd_flops,
                fwd_hbm_io_bytes=attn_fwd_io,
                bwd_hbm_io_bytes=attn_bwd_io,
                depends_on=1,
                subblock=0,
            )
        )
        next_dep = 2
    else:
        # Eager attention materializes S = QK^T and P = softmax(S) in HBM: O(L^2)!
        # Split into eager_qk_softmax (massive O(L^2) bytes, relatively cheap softmax)
        # and eager_pv (output O).
        p_bytes = B * Hq_tp * (L ** 2) * b  # BF16 attention probabilities P
        qk_flops = 1.0 * B * Hq_tp * (L ** 2) * dh + softmax_flops
        ops.append(
            OpNode(
                index=2,
                name="eager_qk_softmax",
                category="softmax",
                activation_bytes=p_bytes,
                fwd_flops=qk_flops,
                bwd_flops=2.0 * qk_flops,
                fwd_hbm_io_bytes=qkv_act + p_bytes,
                bwd_hbm_io_bytes=2 * p_bytes + qkv_act,
                depends_on=1,
                subblock=0,
            )
        )
        pv_flops = 1.0 * B * Hq_tp * (L ** 2) * dh
        o_act = BL * d_tp * b
        ops.append(
            OpNode(
                index=3,
                name="eager_pv",
                category="attention",
                activation_bytes=o_act,
                fwd_flops=pv_flops,
                bwd_flops=2.0 * pv_flops,
                fwd_hbm_io_bytes=p_bytes + o_act + BL * kv_tp * b,
                bwd_hbm_io_bytes=2 * (p_bytes + o_act),
                depends_on=2,
                subblock=0,
            )
        )
        next_dep = 3

    # 3 (or 4). o_proj: y_attn = O @ W_o
    # Produces post-O_proj activation / residual x_mid needed for MLP sub-block.
    o_idx = len(ops)
    o_proj_act = BL_sp * d * b
    o_proj_flops = 2.0 * BL * d_tp * d
    o_weight_bytes = d_tp * d * b
    ops.append(
        OpNode(
            index=o_idx,
            name="o_proj",
            category="gemm",
            activation_bytes=o_proj_act,
            fwd_flops=o_proj_flops,
            bwd_flops=2.0 * o_proj_flops,
            fwd_hbm_io_bytes=BL * d_tp * b + o_proj_act + o_weight_bytes,
            bwd_hbm_io_bytes=2 * (BL * d_tp * b + o_proj_act + o_weight_bytes),
            depends_on=next_dep,
            subblock=0,
        )
    )

    # 4 (or 5). attn_dropout_resid: uint8 dropout mask (1 byte/elem)
    adrop_idx = len(ops)
    adrop_act = BL_sp * d * 1  # 1 byte/elem mask
    adrop_flops = 2.0 * BL_sp * d
    ops.append(
        OpNode(
            index=adrop_idx,
            name="attn_dropout_resid",
            category="dropout",
            activation_bytes=adrop_act,
            fwd_flops=adrop_flops,
            bwd_flops=adrop_flops,
            fwd_hbm_io_bytes=3 * BL_sp * d * b + adrop_act,
            bwd_hbm_io_bytes=2 * BL_sp * d * b + adrop_act,
            depends_on=o_idx,
            subblock=0,
        )
    )

    # 5 (or 6). mlp_rmsnorm: h2 = RMSNorm(x_mid)
    mnorm_idx = len(ops)
    mlp_norm_act = BL_sp * d * b + BL_sp * 4
    mlp_norm_flops = 4.0 * BL_sp * d
    ops.append(
        OpNode(
            index=mnorm_idx,
            name="mlp_rmsnorm",
            category="norm",
            activation_bytes=mlp_norm_act,
            fwd_flops=mlp_norm_flops,
            bwd_flops=2.0 * mlp_norm_flops,
            fwd_hbm_io_bytes=2 * BL_sp * d * b,
            bwd_hbm_io_bytes=3 * BL_sp * d * b,
            depends_on=adrop_idx,
            subblock=1,
        )
    )

    # 6 (or 7). mlp_gate_up: g = h2 @ W_gate, u = h2 @ W_up (SwiGLU parallel projections)
    # Produces g and u, each [B, L, d_ff/tp] -> 2 * B * L * dff_tp * b bytes!
    mgu_idx = len(ops)
    mgu_act = 2 * BL * dff_tp * b
    mgu_flops = 4.0 * BL * d * dff_tp
    mgu_weight_bytes = 2 * d * dff_tp * b
    ops.append(
        OpNode(
            index=mgu_idx,
            name="mlp_gate_up",
            category="gemm",
            activation_bytes=mgu_act,
            fwd_flops=mgu_flops,
            bwd_flops=2.0 * mgu_flops,
            fwd_hbm_io_bytes=BL * d * b + mgu_act + mgu_weight_bytes,
            bwd_hbm_io_bytes=2 * (BL * d * b + mgu_act + mgu_weight_bytes),
            depends_on=mnorm_idx,
            subblock=1,
        )
    )

    # 7 (or 8). mlp_swiglu_act: z = SiLU(g) * u
    # Produces z ([B, L, d_ff/tp] BF16) needed for Down proj backward.
    # Huge bytes (d_ff/d ~ 2.7-3.5x hidden_size) for tiny elementwise FLOPs (~6 FLOPs/elem)!
    mswiglu_idx = len(ops)
    mswiglu_act = BL * dff_tp * b
    mswiglu_flops = 6.0 * BL * dff_tp
    ops.append(
        OpNode(
            index=mswiglu_idx,
            name="mlp_swiglu_act",
            category="elementwise",
            activation_bytes=mswiglu_act,
            fwd_flops=mswiglu_flops,
            bwd_flops=2.0 * mswiglu_flops,
            fwd_hbm_io_bytes=3 * BL * dff_tp * b,  # read g, u; write z
            bwd_hbm_io_bytes=5 * BL * dff_tp * b,
            depends_on=mgu_idx,
            subblock=1,
        )
    )

    # 8 (or 9). mlp_down_proj: y_mlp = z @ W_down
    # Output feeds residual add into x_{l+1}. Saving x_{l+1} is the next layer's input boundary.
    # Here we account for the layer boundary tensor x_{l+1} (needed for next layer) + mlp_dropout mask.
    mdown_idx = len(ops)
    mdown_act = BL_sp * d * b  # layer boundary x_{l+1}
    mdown_flops = 2.0 * BL * dff_tp * d
    mdown_weight_bytes = dff_tp * d * b
    ops.append(
        OpNode(
            index=mdown_idx,
            name="mlp_down_proj",
            category="gemm",
            activation_bytes=mdown_act,
            fwd_flops=mdown_flops,
            bwd_flops=2.0 * mdown_flops,
            fwd_hbm_io_bytes=BL * dff_tp * b + mdown_act + mdown_weight_bytes,
            bwd_hbm_io_bytes=2 * (BL * dff_tp * b + mdown_act + mdown_weight_bytes),
            depends_on=mswiglu_idx,
            subblock=1,
        )
    )

    # 9 (or 10). mlp_dropout_resid: uint8 dropout mask (1 byte/elem)
    mdrop_idx = len(ops)
    mdrop_act = BL_sp * d * 1
    mdrop_flops = 2.0 * BL_sp * d
    ops.append(
        OpNode(
            index=mdrop_idx,
            name="mlp_dropout_resid",
            category="dropout",
            activation_bytes=mdrop_act,
            fwd_flops=mdrop_flops,
            bwd_flops=mdrop_flops,
            fwd_hbm_io_bytes=3 * BL_sp * d * b + mdrop_act,
            bwd_hbm_io_bytes=2 * BL_sp * d * b + mdrop_act,
            depends_on=mdown_idx,
            subblock=1,
        )
    )

    return TransformerGraph(
        model=model,
        batch_size=B,
        seq_len=L,
        attention_mode=attention_mode,
        tp_degree=tp,
        layer_input_bytes=x_bytes,
        ops=tuple(ops),
        num_layers=num_layers_override if num_layers_override is not None else model.num_layers,
    )
