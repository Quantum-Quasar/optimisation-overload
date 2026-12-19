"""Four-way decoder comparison: Causal AR, AR + EAGLE-3, Full MDLM, and BlockDiff-EntRemask."""

from __future__ import annotations

from dataclasses import dataclass

from coherence_sim import simulate_block_diffusion_trajectory
from model_fabric import ModelGPUProfile


@dataclass(frozen=True)
class DecoderMetrics:
    """End-to-end decoding throughput, latency, FLOPs, and coherence metrics."""

    decoder_name: str
    prompt_len: int
    gen_len: int
    total_time_ms: float
    throughput_tok_per_s: float
    total_steps: int
    effective_k: float
    total_tflops: float
    coherence_violation_rate: float
    total_remasks: int
    terminated_cleanly: bool


def run_causal_ar(profile: ModelGPUProfile, prompt_len: int, gen_len: int) -> DecoderMetrics:
    """Baseline 1: Causal Autoregressive decode with full KV caching (q=1 per step)."""
    total_ms = 0.0
    total_flops = 0.0
    for t in range(gen_len):
        step_ms, flops, _, _ = profile.forward_step_ms(q_tokens=1, kv_tokens=prompt_len + t + 1)
        total_ms += step_ms
        total_flops += flops
    return DecoderMetrics(
        decoder_name="Causal-AR-KVCache",
        prompt_len=prompt_len,
        gen_len=gen_len,
        total_time_ms=total_ms,
        throughput_tok_per_s=(gen_len * 1000.0) / total_ms,
        total_steps=gen_len,
        effective_k=1.0,
        total_tflops=total_flops / 1e12,
        coherence_violation_rate=0.0,
        total_remasks=0,
        terminated_cleanly=True,
    )


def run_eagle3_specdec(
    profile: ModelGPUProfile,
    prompt_len: int,
    gen_len: int,
    gamma: int = 5,
    acceptance_alpha: float = 0.78,
) -> DecoderMetrics:
    """Baseline 2: Causal AR + EAGLE-3 Speculative Decoding (lossless exact target dist)."""
    # Exact geometric expected accepted tokens per verification cycle:
    # E[accept] = (1 - alpha^(gamma + 1)) / (1 - alpha)
    if acceptance_alpha >= 0.999999:
        e_accept = float(gamma + 1)
    else:
        e_accept = (1.0 - (acceptance_alpha ** (gamma + 1))) / (1.0 - acceptance_alpha)

    num_cycles = int(round(gen_len / e_accept))
    num_cycles = max(1, num_cycles)
    draft_ms_per_cycle = gamma * profile.eagle3_draft_ms_per_tok

    total_ms = 0.0
    total_flops = 0.0
    pos = 0.0
    for _ in range(num_cycles):
        kv_len = prompt_len + int(round(pos)) + gamma + 1
        verify_ms, flops, _, _ = profile.forward_step_ms(q_tokens=gamma + 1, kv_tokens=kv_len)
        total_ms += draft_ms_per_cycle + verify_ms
        total_flops += flops
        pos += e_accept

    # Scale exact total_ms to match exact gen_len tokens
    scale = float(gen_len) / max(pos, 1e-9)
    total_ms *= scale
    total_flops *= scale

    return DecoderMetrics(
        decoder_name="AR-EAGLE3-SpecDec",
        prompt_len=prompt_len,
        gen_len=gen_len,
        total_time_ms=total_ms,
        throughput_tok_per_s=(gen_len * 1000.0) / total_ms,
        total_steps=num_cycles,
        effective_k=e_accept,
        total_tflops=total_flops / 1e12,
        coherence_violation_rate=0.0,  # Exact lossless speculative rejection sampling (TVD=0)
        total_remasks=0,
        terminated_cleanly=True,
    )


def run_full_bidirectional_mdlm(
    profile: ModelGPUProfile,
    prompt_len: int,
    gen_len: int,
    pair_fraction: float = 0.25,
    k_unmask: int = 4,
    seed: int = 42,
) -> DecoderMetrics:
    """Baseline 3: Full-sequence bidirectional MDLM (no KV cache -> O(L^2) per denoising step)."""
    # Simulate global greedy parallel unmasking on full sequence (single block of size gen_len)
    trace = simulate_block_diffusion_trajectory(
        gen_len=gen_len,
        block_size=gen_len,
        pair_fraction=pair_fraction,
        mode="greedy_parallel",
        fixed_k=k_unmask,
        seed=seed,
    )
    seq_len = prompt_len + gen_len
    step_ms, step_flops, _, _ = profile.forward_step_ms(q_tokens=seq_len, kv_tokens=seq_len)
    total_ms = step_ms * trace.total_steps
    total_flops = step_flops * trace.total_steps
    return DecoderMetrics(
        decoder_name="Full-Bidir-MDLM",
        prompt_len=prompt_len,
        gen_len=gen_len,
        total_time_ms=total_ms,
        throughput_tok_per_s=(gen_len * 1000.0) / total_ms,
        total_steps=trace.total_steps,
        effective_k=trace.effective_k,
        total_tflops=total_flops / 1e12,
        coherence_violation_rate=trace.coherence_violation_rate,
        total_remasks=trace.total_remasks,
        terminated_cleanly=trace.terminated_cleanly,
    )


def run_blockdiff_ent_remask(
    profile: ModelGPUProfile,
    prompt_len: int,
    gen_len: int,
    block_size: int = 64,
    pair_fraction: float = 0.25,
    mode: str = "ent_remask",
    fixed_k: int = 8,
    tau_unmask: float = 0.80,
    tau_remask: float = 0.55,
    max_remasks_per_pos: int = 1,
    k_max: int = 16,
    seed: int = 42,
    name: str = "BlockDiff-EntRemask",
) -> DecoderMetrics:
    """Novel `BlockDiff-EntRemask`: Semi-AR block-causal KV caching + entropy-gated unmask/remask."""
    trace = simulate_block_diffusion_trajectory(
        gen_len=gen_len,
        block_size=block_size,
        pair_fraction=pair_fraction,
        mode=mode,
        fixed_k=fixed_k,
        tau_unmask=tau_unmask,
        tau_remask=tau_remask,
        max_remasks_per_pos=max_remasks_per_pos,
        k_max=k_max,
        seed=seed,
    )
    num_blocks = gen_len // block_size
    steps_per_block = float(trace.total_steps) / float(num_blocks)
    total_ms = 0.0
    total_flops = 0.0
    for b in range(num_blocks):
        # Cached prefix = prompt_len + b * block_size; active bidirectional block = block_size
        kv_len = prompt_len + (b + 1) * block_size
        step_ms, step_flops, _, _ = profile.forward_step_ms(q_tokens=block_size, kv_tokens=kv_len)
        total_ms += step_ms * steps_per_block
        total_flops += step_flops * steps_per_block

    return DecoderMetrics(
        decoder_name=name,
        prompt_len=prompt_len,
        gen_len=gen_len,
        total_time_ms=total_ms,
        throughput_tok_per_s=(gen_len * 1000.0) / total_ms,
        total_steps=trace.total_steps,
        effective_k=trace.effective_k,
        total_tflops=total_flops / 1e12,
        coherence_violation_rate=trace.coherence_violation_rate,
        total_remasks=trace.total_remasks,
        terminated_cleanly=trace.terminated_cleanly,
    )
