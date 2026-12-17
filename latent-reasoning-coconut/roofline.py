"""Analytical H100-SXM5 Systems & Roofline Model for Continuous Latent Reasoning vs. Explicit CoT.

Quantifies:
1. Per-step LM-head vocabulary GEMM + FP32 logit/sampling elimination savings across
   model scales (Llama-3-1B, 3B, 8B, 70B with V = 128,256) in BF16 and FP8.
2. End-to-end decode latency and KV-cache memory savings as a function of step
   compression ratio R = T_CoT / K (standard Coconut KV-append vs. Looped-Transformer
   O(1) scratchpad).
3. Speculative-Decoding Incompatibility Crossover:
   Exact threshold R*(B) = T_CoT / K below which Explicit CoT + EAGLE-3 outperforms
   Coconut because continuous latent steps cannot use lossless token-level rejection
   sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab_size: int
    tp: int = 1

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def body_params(self) -> int:
        """Non-embedding, non-LM-head transformer body parameters (GQA + SwiGLU)."""
        # Q, K, V, O projections
        attn = self.d_model * (self.d_model + 2 * self.n_kv_heads * self.d_head + self.d_model)
        # SwiGLU: gate, up, down
        mlp = 3 * self.d_model * self.d_ff
        return self.num_layers * (attn + mlp)

    def lm_head_params(self) -> int:
        return self.vocab_size * self.d_model

    def kv_bytes_per_token(self, kv_dtype_bytes: int = 2) -> int:
        """Total KV cache bytes per token across all layers (unsharded)."""
        return 2 * self.num_layers * self.n_kv_heads * self.d_head * kv_dtype_bytes


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    hbm_bw_bytes_s: float  # per GPU
    bf16_flops_s: float  # per GPU
    fp8_flops_s: float  # per GPU
    sampling_overhead_ms: float = 0.06  # FP32 softmax + top-p/argmax kernel launch


H100_SXM5 = HardwareSpec(
    name="H100-SXM5",
    hbm_bw_bytes_s=3.35e12,
    bf16_flops_s=989e12,
    fp8_flops_s=1979e12,
    sampling_overhead_ms=0.06,
)

MODEL_SPECS: Dict[str, ModelSpec] = {
    "Llama-3-1B": ModelSpec("Llama-3-1B", 16, 2048, 32, 8, 8192, 128256, tp=1),
    "Llama-3-3B": ModelSpec("Llama-3-3B", 28, 3072, 24, 8, 8192, 128256, tp=1),
    "Llama-3-8B": ModelSpec("Llama-3-8B", 32, 4096, 32, 8, 14336, 128256, tp=1),
    "Llama-3-70B": ModelSpec("Llama-3-70B", 80, 8192, 64, 8, 28672, 128256, tp=4),
}


def step_latency_ms(
    model: ModelSpec,
    hw: HardwareSpec,
    batch_size: int,
    context_len: int,
    include_lm_head: bool,
    dtype: str = "bf16",
) -> Dict[str, float]:
    """Roofline step time (ms) for 1 decode step with or without LM-head + sampling."""
    if dtype == "bf16":
        w_bytes = 2
        kv_bytes = 2
        peak_flops = hw.bf16_flops_s
    elif dtype == "fp8":
        w_bytes = 1
        kv_bytes = 1
        peak_flops = hw.fp8_flops_s
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    tp = model.tp
    # Transformer body: weights + KV read
    body_w_bytes = (model.body_params() * w_bytes) / tp
    kv_read_bytes = (batch_size * context_len * model.kv_bytes_per_token(kv_bytes)) / tp
    body_flops = (
        2.0 * batch_size * model.body_params()
        + 4.0 * batch_size * context_len * model.num_layers * model.d_model
    ) / tp

    body_mem_s = (body_w_bytes + kv_read_bytes) / hw.hbm_bw_bytes_s
    body_comp_s = body_flops / peak_flops
    body_s = max(body_mem_s, body_comp_s)

    if not include_lm_head:
        return {
            "total_ms": body_s * 1e3,
            "body_ms": body_s * 1e3,
            "lm_head_ms": 0.0,
            "lm_head_frac": 0.0,
        }

    # LM-head GEMM is typically kept in BF16 even in FP8 models for numerical precision
    lm_w_bytes = (model.lm_head_params() * 2) / tp
    logits_fp32_bytes = (batch_size * model.vocab_size * 4) / tp
    lm_flops = (2.0 * batch_size * model.lm_head_params()) / tp

    lm_mem_s = (lm_w_bytes + logits_fp32_bytes) / hw.hbm_bw_bytes_s
    lm_comp_s = lm_flops / hw.bf16_flops_s
    lm_s = max(lm_mem_s, lm_comp_s) + hw.sampling_overhead_ms * 1e-3

    total_s = body_s + lm_s
    return {
        "total_ms": total_s * 1e3,
        "body_ms": body_s * 1e3,
        "lm_head_ms": lm_s * 1e3,
        "lm_head_frac": lm_s / total_s,
    }


def compare_end_to_end_reasoning(
    model: ModelSpec,
    hw: HardwareSpec = H100_SXM5,
    batch_size: int = 1,
    prompt_len: int = 1024,
    cot_tokens: int = 64,
    latent_steps: int = 8,
    dtype: str = "bf16",
    eagle3_speedup: float = 1.0,
) -> Dict[str, float]:
    """Compare Explicit CoT (optionally + EAGLE-3) vs. Coconut vs. Looped-Scratchpad."""
    t_cot_step = step_latency_ms(
        model, hw, batch_size, prompt_len + cot_tokens // 2, include_lm_head=True, dtype=dtype
    )["total_ms"]
    t_lat_step = step_latency_ms(
        model, hw, batch_size, prompt_len + latent_steps // 2, include_lm_head=False, dtype=dtype
    )["total_ms"]

    cot_total_ms = (cot_tokens * t_cot_step) / eagle3_speedup
    # Coconut runs `latent_steps` latent forward passes + 1 final discrete readout pass
    coconut_total_ms = latent_steps * t_lat_step + 1.0 * t_cot_step

    kv_per_tok = model.kv_bytes_per_token(kv_dtype_bytes=2 if dtype == "bf16" else 1)
    kv_cot_mb = (batch_size * cot_tokens * kv_per_tok) / (1024.0**2)
    kv_coconut_mb = (batch_size * (latent_steps + 1) * kv_per_tok) / (1024.0**2)
    kv_looped_mb = (batch_size * 2 * kv_per_tok) / (1024.0**2)  # 1 scratchpad slot + 1 answer

    # Exact crossover compression ratio R* = T_CoT / K where Coconut matches CoT + EAGLE-3:
    # (T_CoT * t_cot) / eagle3 = K * t_lat + t_cot  =>  R* = eagle3 * (t_lat / t_cot + 1/K)
    r_star = eagle3_speedup * (t_lat_step / t_cot_step + 1.0 / latent_steps)

    return {
        "t_cot_step_ms": t_cot_step,
        "t_lat_step_ms": t_lat_step,
        "per_step_lm_head_speedup": t_cot_step / t_lat_step,
        "cot_total_ms": cot_total_ms,
        "coconut_total_ms": coconut_total_ms,
        "end_to_end_speedup": cot_total_ms / coconut_total_ms,
        "kv_cot_mb": kv_cot_mb,
        "kv_coconut_mb": kv_coconut_mb,
        "kv_looped_mb": kv_looped_mb,
        "kv_savings_coconut_ratio": kv_cot_mb / kv_coconut_mb,
        "kv_savings_looped_ratio": kv_cot_mb / kv_looped_mb,
        "eagle3_crossover_compression_R_star": r_star,
    }


def sweep_model_scales(
    batch_size: int = 1, context_len: int = 1024, dtype: str = "bf16"
) -> List[Dict[str, float]]:
    """Quantify per-step LM-head elimination across 1B, 3B, 8B, and 70B models."""
    rows = []
    for name, spec in MODEL_SPECS.items():
        with_lm = step_latency_ms(spec, H100_SXM5, batch_size, context_len, True, dtype)
        no_lm = step_latency_ms(spec, H100_SXM5, batch_size, context_len, False, dtype)
        rows.append(
            {
                "model": name,
                "lm_head_frac_pct": with_lm["lm_head_frac"] * 100.0,
                "cot_step_ms": with_lm["total_ms"],
                "latent_step_ms": no_lm["total_ms"],
                "per_step_speedup": with_lm["total_ms"] / no_lm["total_ms"],
            }
        )
    return rows
