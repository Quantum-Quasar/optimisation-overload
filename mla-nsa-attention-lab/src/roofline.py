"""Hardware Roofline, KV Memory, Arithmetic Intensity, and Decode Latency Model.

Models NVIDIA H100 SXM5 (80 GB) and NVIDIA B200 SXM (192 GB) across:
  - MHA (64 Q / 64 KV heads)
  - GQA-8 (64 Q / 8 KV heads)
  - SWA-4K (GQA-8 + Sliding Window W=4096)
  - MLA-Absorbed (DeepSeek-V2/V3 style: d_c=512, d_rope=64, exact absorption)
  - MLA-Naive-Materialized (No absorption: expands K^C, V^C every decode step)
  - NSA-GQA8 (3-branch hardware-aligned: l=32, d=16, l'=64, n=16, w=512)
  - NSA-GQA8-Ungrouped (Dead-end ablation: per-head independent block selection)
  - Hybrid-MLA-NSA-1G (MLA latent storage + NSA 3-branch, 1 shared 64-head group)
  - Hybrid-MLA-NSA-4G (MLA latent storage + NSA 3-branch, 4 x 16-head groups)
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GPUSpec:
    name: str
    bf16_tflops: float      # Peak dense BF16 Tensor Core TFLOPS
    hbm_bw_tb_s: float      # Peak HBM bandwidth (TB/s)
    hbm_capacity_gb: float  # Total HBM capacity (GB)

    @property
    def ridge_point(self) -> float:
        """FLOPs/Byte ridge point separating memory-bound from compute-bound."""
        return (self.bf16_tflops * 1e12) / (self.hbm_bw_tb_s * 1e12)


H100_SXM5 = GPUSpec(name="H100-SXM5-80GB", bf16_tflops=989.0, hbm_bw_tb_s=3.35, hbm_capacity_gb=80.0)
B200_SXM = GPUSpec(name="B200-SXM-192GB", bf16_tflops=2250.0, hbm_bw_tb_s=8.00, hbm_capacity_gb=192.0)


@dataclass(frozen=True)
class ModelRooflineSpec:
    """Canonical 70B/671B-attention-scale layer configuration (64 Q heads, d_h=128)."""
    n_layers: int = 64
    d_model: int = 8192
    n_heads: int = 64
    n_kv_heads_gqa: int = 8
    head_dim: int = 128
    # MLA parameters (DeepSeek-V2/V3 proportions)
    d_c: int = 512
    d_c_q: int = 1536
    d_nope: int = 128
    d_rope: int = 64
    d_v: int = 128
    # SWA / NSA parameters
    swa_window: int = 4096
    nsa_l_cmp: int = 32
    nsa_stride_d: int = 16
    nsa_l_slc: int = 64
    nsa_top_n: int = 16
    nsa_window_w: int = 512
    ungrouped_union_factor: float = 5.2  # Empirical G=8 union expansion at rho=0.3
    bytes_per_elem: int = 2  # BF16


@dataclass(frozen=True)
class DecodeRooflineResult:
    arch: str
    gpu: str
    seq_len: int
    batch_size: int
    kv_bytes_per_tok_layer: float
    total_kv_gb_all_layers: float
    fits_gpu_hbm: bool
    attn_bytes_read_layer: float
    attn_flops_layer: float
    attn_arithmetic_intensity: float
    total_bytes_layer: float
    total_flops_layer: float
    total_arithmetic_intensity: float
    attn_latency_us: float
    total_layer_latency_us: float
    bottleneck: str


def kv_bytes_per_token_layer(arch: str, spec: ModelRooflineSpec, seq_len: int) -> float:
    """Effective stored KV cache bytes per token per layer (BF16)."""
    bpe = spec.bytes_per_elem
    if arch == "MHA":
        return 2.0 * spec.n_heads * spec.head_dim * bpe
    if arch == "GQA-8":
        return 2.0 * spec.n_kv_heads_gqa * spec.head_dim * bpe
    if arch == "SWA-4K":
        eff_frac = min(seq_len, spec.swa_window) / float(seq_len)
        return 2.0 * spec.n_kv_heads_gqa * spec.head_dim * bpe * eff_frac
    if arch in ("MLA-Absorbed", "MLA-Naive-Materialized"):
        return float(spec.d_c + spec.d_rope) * bpe
    if arch in ("NSA-GQA8", "NSA-GQA8-Ungrouped"):
        # Full GQA-8 KV cache + 1/stride_d compressed-block KV cache
        return 2.0 * spec.n_kv_heads_gqa * spec.head_dim * bpe * (1.0 + 1.0 / spec.nsa_stride_d)
    if arch in ("Hybrid-MLA-NSA-1G", "Hybrid-MLA-NSA-4G"):
        # Full MLA latent cache + 1/stride_d compressed-block latent cache
        return float(spec.d_c + spec.d_rope) * bpe * (1.0 + 1.0 / spec.nsa_stride_d)
    raise ValueError(f"Unknown architecture: {arch}")


def _nsa_active_tokens(seq_len: int, spec: ModelRooflineSpec, sel_multiplier: float = 1.0) -> tuple[int, int, int]:
    """Return (n_cmp, n_slc_toks, n_win_toks) read during one NSA decode step."""
    n_cmp = max(1, (seq_len - spec.nsa_l_cmp) // spec.nsa_stride_d + 1) if seq_len >= spec.nsa_l_cmp else 1
    n_slc_max_blocks = math.ceil(seq_len / spec.nsa_l_slc)
    eff_blocks = min(n_slc_max_blocks, spec.nsa_top_n * sel_multiplier)
    n_slc_toks = int(round(eff_blocks * spec.nsa_l_slc))
    n_win_toks = min(seq_len, spec.nsa_window_w)
    return n_cmp, n_slc_toks, n_win_toks


def model_decode_roofline(
    arch: str,
    gpu: GPUSpec,
    seq_len: int,
    batch_size: int,
    spec: ModelRooflineSpec = ModelRooflineSpec(),
) -> DecodeRooflineResult:
    """Compute exact attention + projection roofline metrics for one decode step."""
    bpe = spec.bytes_per_elem
    L = seq_len
    B = batch_size
    nh = spec.n_heads
    nkv = spec.n_kv_heads_gqa
    dh = spec.head_dim

    kv_b_tok = kv_bytes_per_token_layer(arch, spec, L)
    total_kv_gb = (spec.n_layers * B * L * kv_b_tok) / 1e9
    fits_hbm = total_kv_gb < (gpu.hbm_capacity_gb * 0.85)  # Reserve 15% for weights/activations

    # Attention-only KV bytes & FLOPs per layer across batch B
    if arch == "MHA":
        attn_bytes = B * L * (2 * nh * dh * bpe)
        attn_flops = B * L * (4 * nh * dh)
        proj_params = 4 * spec.d_model * (nh * dh)
    elif arch == "GQA-8":
        attn_bytes = B * L * (2 * nkv * dh * bpe)
        attn_flops = B * L * (4 * nh * dh)
        proj_params = 2 * spec.d_model * (nh * dh) + 2 * spec.d_model * (nkv * dh)
    elif arch == "SWA-4K":
        L_act = min(L, spec.swa_window)
        attn_bytes = B * L_act * (2 * nkv * dh * bpe)
        attn_flops = B * L_act * (4 * nh * dh)
        proj_params = 2 * spec.d_model * (nh * dh) + 2 * spec.d_model * (nkv * dh)
    elif arch == "MLA-Absorbed":
        # Reads (c_kv, k_r) once per token, shared across all nh=64 query heads!
        attn_bytes = B * L * ((spec.d_c + spec.d_rope) * bpe)
        # QK: 2 * nh * (d_c + d_rope); A * c_kv: 2 * nh * d_c
        attn_flops = B * L * (2 * nh * (spec.d_c + spec.d_rope) + 2 * nh * spec.d_c)
        # Per-token projections (W_dq, W_uq, W_qr, W_dkv, W_kr, W_uk, W_uv, W_o)
        proj_params = (
            spec.d_model * spec.d_c_q
            + spec.d_c_q * nh * (spec.d_nope + spec.d_rope)
            + spec.d_model * (spec.d_c + spec.d_rope)
            + spec.d_c * nh * (spec.d_nope + spec.d_v)
            + nh * spec.d_v * spec.d_model
        )
    elif arch == "MLA-Naive-Materialized":
        # Reads compressed latents from HBM, then up-projects EVERY cached token
        # by W_uk and W_uv (2 * d_c * nh * (d_nope + d_v) FLOPs/token) + standard attention!
        # Even in the optimistic fused-recompute case (no HBM writeback of K^C, V^C),
        # FLOPs explode by >120x per token!
        attn_bytes = B * L * ((spec.d_c + spec.d_rope) * bpe)
        upproj_flops = B * L * (2 * spec.d_c * nh * (spec.d_nope + spec.d_v))
        sdpa_flops = B * L * (2 * nh * (spec.d_nope + spec.d_rope) + 2 * nh * spec.d_v)
        attn_flops = upproj_flops + sdpa_flops
        proj_params = (
            spec.d_model * spec.d_c_q
            + spec.d_c_q * nh * (spec.d_nope + spec.d_rope)
            + spec.d_model * (spec.d_c + spec.d_rope)
            + spec.d_c * nh * (spec.d_nope + spec.d_v)
            + nh * spec.d_v * spec.d_model
        )
    elif arch == "NSA-GQA8":
        n_cmp, n_slc_toks, n_win_toks = _nsa_active_tokens(L, spec, sel_multiplier=1.0)
        active_toks = n_cmp + n_slc_toks + n_win_toks
        attn_bytes = B * active_toks * (2 * nkv * dh * bpe)
        attn_flops = B * active_toks * (4 * nh * dh)
        proj_params = 2 * spec.d_model * (nh * dh) + 2 * spec.d_model * (nkv * dh)
    elif arch == "NSA-GQA8-Ungrouped":
        # Per-head independent selection forces loading the union of selected blocks
        # (~5.2x more selected blocks for G=8 at rho=0.3), while each head still computes
        # only over its own top_n blocks -> HBM bytes amplify without useful FLOP gain.
        n_cmp, n_slc_toks_union, n_win_toks = _nsa_active_tokens(
            L, spec, sel_multiplier=spec.ungrouped_union_factor
        )
        _, n_slc_toks_compute, _ = _nsa_active_tokens(L, spec, sel_multiplier=1.0)
        attn_bytes = B * (n_cmp + n_slc_toks_union + n_win_toks) * (2 * nkv * dh * bpe)
        attn_flops = B * (n_cmp + n_slc_toks_compute + n_win_toks) * (4 * nh * dh)
        proj_params = 2 * spec.d_model * (nh * dh) + 2 * spec.d_model * (nkv * dh)
    elif arch == "Hybrid-MLA-NSA-1G":
        n_cmp, n_slc_toks, n_win_toks = _nsa_active_tokens(L, spec, sel_multiplier=1.0)
        active_toks = n_cmp + n_slc_toks + n_win_toks
        attn_bytes = B * active_toks * ((spec.d_c + spec.d_rope) * bpe)
        attn_flops = B * active_toks * (2 * nh * (spec.d_c + spec.d_rope) + 2 * nh * spec.d_c)
        proj_params = (
            spec.d_model * spec.d_c_q
            + spec.d_c_q * nh * (spec.d_nope + spec.d_rope)
            + spec.d_model * (spec.d_c + spec.d_rope)
            + spec.d_c * nh * (spec.d_nope + spec.d_v)
            + nh * spec.d_v * spec.d_model
        )
    elif arch == "Hybrid-MLA-NSA-4G":
        # 4 head sub-groups of 16 heads each: cmp & win shared across all 64 heads,
        # slc reads up to ~2.8x blocks (worst-case 4x if disjoint) across the 4 groups
        # while each group computes on its own top_n blocks.
        n_cmp, n_slc_union, n_win_toks = _nsa_active_tokens(L, spec, sel_multiplier=2.8)
        _, n_slc_compute, _ = _nsa_active_tokens(L, spec, sel_multiplier=1.0)
        attn_bytes = B * (n_cmp + n_slc_union + n_win_toks) * ((spec.d_c + spec.d_rope) * bpe)
        attn_flops = B * (n_cmp + n_slc_compute + n_win_toks) * (
            2 * nh * (spec.d_c + spec.d_rope) + 2 * nh * spec.d_c
        )
        proj_params = (
            spec.d_model * spec.d_c_q
            + spec.d_c_q * nh * (spec.d_nope + spec.d_rope)
            + spec.d_model * (spec.d_c + spec.d_rope)
            + spec.d_c * nh * (spec.d_nope + spec.d_v)
            + nh * spec.d_v * spec.d_model
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    # Linear projections (weights read once per batch B, FLOPs scale with B)
    proj_bytes = proj_params * bpe
    proj_flops = 2.0 * B * proj_params

    total_bytes = attn_bytes + proj_bytes
    total_flops = attn_flops + proj_flops

    attn_ai = attn_flops / max(attn_bytes, 1.0)
    total_ai = total_flops / max(total_bytes, 1.0)

    bw_b_s = gpu.hbm_bw_tb_s * 1e12
    peak_flops = gpu.bf16_tflops * 1e12

    attn_t_mem = attn_bytes / bw_b_s
    attn_t_cmp = attn_flops / peak_flops
    attn_lat_us = max(attn_t_mem, attn_t_cmp) * 1e6

    tot_t_mem = total_bytes / bw_b_s
    tot_t_cmp = total_flops / peak_flops
    tot_lat_us = max(tot_t_mem, tot_t_cmp) * 1e6
    bottleneck = "compute-bound" if attn_t_cmp > attn_t_mem else "memory-bound"

    return DecodeRooflineResult(
        arch=arch,
        gpu=gpu.name,
        seq_len=L,
        batch_size=B,
        kv_bytes_per_tok_layer=kv_b_tok,
        total_kv_gb_all_layers=total_kv_gb,
        fits_gpu_hbm=fits_hbm,
        attn_bytes_read_layer=attn_bytes,
        attn_flops_layer=attn_flops,
        attn_arithmetic_intensity=attn_ai,
        total_bytes_layer=total_bytes,
        total_flops_layer=total_flops,
        total_arithmetic_intensity=total_ai,
        attn_latency_us=attn_lat_us,
        total_layer_latency_us=tot_lat_us,
        bottleneck=bottleneck,
    )


def run_roofline_sweep(
    archs: tuple[str, ...] = (
        "MHA",
        "GQA-8",
        "SWA-4K",
        "MLA-Absorbed",
        "MLA-Naive-Materialized",
        "NSA-GQA8",
        "NSA-GQA8-Ungrouped",
        "Hybrid-MLA-NSA-1G",
        "Hybrid-MLA-NSA-4G",
    ),
    gpus: tuple[GPUSpec, ...] = (H100_SXM5, B200_SXM),
    seq_lens: tuple[int, ...] = (4096, 32768, 131072, 524288),
    batch_sizes: tuple[int, ...] = (1, 8, 32, 128),
) -> list[DecodeRooflineResult]:
    """Sweep all architectures across GPUs, context lengths, and batch sizes."""
    out: list[DecodeRooflineResult] = []
    for gpu in gpus:
        for L in seq_lens:
            for B in batch_sizes:
                for arch in archs:
                    out.append(model_decode_roofline(arch, gpu, L, B))
    return out
