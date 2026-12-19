"""End-to-End 1M-Context Disaggregated LLM Serving Simulator (MillionCtx-DisaggSim).

Composes:
  1. Ring / Context-Parallel (CP) prefill with overlapped KV ring transfer across the prefill pool
  2. Paged / INT2-KV decode (8x raw KV compression, 7.55x net with block-table metadata)
  3. Prefix-cache LRU retention (effective hit rate scales with resident KV block capacity)
  4. Chunked prefill vs Disaggregated Prefill/Decode GPU pools (N_P + N_D = 64 GPUs)
  5. Speculative draft-tree decoding (gamma=4, alpha=0.78 -> E[tau]=3.24 tokens/verify)

Models TTFT, TPOT, raw throughput, SLO attainment, and SLO-compliant goodput across
context lengths L in {32K, 128K, 512K, 1M} and prefill/decode GPU pool splits.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ModelClusterSpec:
    # 70B GQA Transformer (Llama-3-70B class) on 64x H100-80GB (8 nodes x 8 GPUs)
    total_gpus: int = 64
    gpus_per_node: int = 8
    gpu_hbm_gb: float = 80.0
    gpu_bf16_tflops: float = 520.0      # Sustained effective BF16 TFLOP/s per H100
    gpu_hbm_bw_tbps: float = 2.65       # Effective HBM3 bandwidth per H100 (TB/s)
    ring_link_bw_gbps: float = 180.0    # Per-GPU Ring-CP inter-rank link BW (GB/s)
    kv_xfer_bw_gbps: float = 40.0       # Cross-pool InfiniBand KV transfer BW per replica (GB/s)

    n_layers: int = 80
    n_q_heads: int = 64
    n_kv_heads: int = 8
    d_head: int = 128
    d_model: int = 8192
    model_params_b: float = 70.0
    weights_gb_bf16: float = 140.0
    output_tokens: int = 1024           # Mean decode output length per request (long-context synthesis)


@dataclass(frozen=True)
class ServingResult:
    system: str
    context_len: int
    n_prefill_gpus: int
    n_decode_gpus: int
    cp_degree: int
    kv_gb_per_seq: float
    ttft_s: float
    tpot_ms: float
    ttft_slo_s: float
    tpot_slo_ms: float
    slo_attainment: float
    raw_throughput_rps: float
    goodput_rps: float
    prefix_hit_rate: float
    max_decode_batch: int
    hbm_feasible: bool


def slo_targets_for_context(context_len: int) -> tuple[float, float]:
    """Return (TTFT_SLO_s, TPOT_SLO_ms) scaled realistically to context length."""
    if context_len <= 32768:
        return (2.5, 50.0)
    if context_len <= 131072:
        return (8.0, 50.0)
    if context_len <= 524288:
        return (35.0, 50.0)
    return (85.0, 50.0)


def kv_bytes_per_token(spec: ModelClusterSpec, kv_bits: int) -> float:
    """Per-token KV bytes across all layers including 6% PagedAttention metadata for quantized KV."""
    elems_per_tok = 2 * spec.n_layers * spec.n_kv_heads * spec.d_head  # 163,840 elems/tok
    raw_bytes = elems_per_tok * (kv_bits / 8.0)
    meta_factor = 1.06 if kv_bits < 16 else 1.0
    return raw_bytes * meta_factor


def expected_spec_accepted_tokens(gamma: int, alpha: float) -> float:
    """Expected accepted tokens per verification step for draft tree depth `gamma` and rate `alpha`."""
    if gamma <= 0 or alpha <= 0.0:
        return 1.0
    return (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)


def _compute_slo_attainment(
    ttft_s: float,
    tpot_ms: float,
    ttft_slo_s: float,
    tpot_slo_ms: float,
    cv_ttft: float,
    cv_tpot: float,
    seed: int = 42,
) -> float:
    """Deterministic log-normal Monte Carlo joint SLO attainment P(TTFT <= SLO and TPOT <= SLO)."""
    rng = np.random.default_rng(seed)
    n_samples = 2000
    s1 = math.sqrt(math.log(1.0 + cv_ttft ** 2))
    m1 = math.log(max(1e-9, ttft_s)) - 0.5 * s1 ** 2
    s2 = math.sqrt(math.log(1.0 + cv_tpot ** 2))
    m2 = math.log(max(1e-9, tpot_ms)) - 0.5 * s2 ** 2

    ttft_draws = rng.lognormal(m1, s1, size=n_samples)
    tpot_draws = rng.lognormal(m2, s2, size=n_samples)
    ok = (ttft_draws <= ttft_slo_s) & (tpot_draws <= tpot_slo_ms)
    return float(np.mean(ok))


def simulate_serving_config(
    system: str,
    context_len: int,
    n_prefill_gpus: int,
    n_decode_gpus: int,
    kv_bits: int,
    disaggregated: bool,
    use_ring_cp: bool,
    use_prefix_cache: bool,
    use_chunked_prefill: bool,
    spec_gamma: int,
    spec_alpha: float,
    spec: ModelClusterSpec = ModelClusterSpec(),
    seed: int = 42,
) -> ServingResult:
    """Simulate TTFT, TPOT, SLO attainment, and goodput for a given serving architecture."""
    if disaggregated and (n_prefill_gpus + n_decode_gpus != spec.total_gpus):
        raise ValueError("Disaggregated pool must conserve total_gpus")

    ttft_slo_s, tpot_slo_ms = slo_targets_for_context(context_len)
    kv_b_tok = kv_bytes_per_token(spec, kv_bits)
    kv_gb_seq = (kv_b_tok * context_len) / 1e9

    node_gpus = spec.gpus_per_node
    node_hbm_gb = node_gpus * spec.gpu_hbm_gb  # 640 GB per 8-GPU node
    usable_kv_hbm_per_node = node_hbm_gb - spec.weights_gb_bf16 - 64.0  # 436 GB usable for KV+activations

    # Unpaged BF16 incurs 1.35x contiguous reservation/fragmentation overhead -> OOM at 1M (463.9 GB > 436 GB)
    frag_factor = 1.04 if kv_bits < 16 else 1.35
    eff_kv_gb_seq = kv_gb_seq * frag_factor
    max_batch_per_node = int(usable_kv_hbm_per_node // eff_kv_gb_seq)
    hbm_feasible = max_batch_per_node >= 1

    if not hbm_feasible:
        return ServingResult(
            system=system,
            context_len=context_len,
            n_prefill_gpus=n_prefill_gpus,
            n_decode_gpus=n_decode_gpus,
            cp_degree=0,
            kv_gb_per_seq=kv_gb_seq,
            ttft_s=float("inf"),
            tpot_ms=float("inf"),
            ttft_slo_s=ttft_slo_s,
            tpot_slo_ms=tpot_slo_ms,
            slo_attainment=0.0,
            raw_throughput_rps=0.0,
            goodput_rps=0.0,
            prefix_hit_rate=0.0,
            max_decode_batch=0,
            hbm_feasible=False,
        )

    # Prefix-cache LRU hit rate: scales with resident KV capacity
    if use_prefix_cache:
        resident_slots = max(1, max_batch_per_node)
        prefix_hit = min(0.50, 0.12 + 0.11 * math.log2(1.0 + resident_slots))
    else:
        prefix_hit = 0.0

    l_hit = context_len * prefix_hit
    l_miss = context_len - l_hit

    # --- PREFILL STAGE (TTFT) ---
    linear_flops = 2.0 * (spec.model_params_b * 1e9) * l_miss
    attn_flops = 2.0 * spec.n_layers * spec.n_q_heads * spec.d_head * (context_len ** 2 - l_hit ** 2)
    total_prefill_flops = linear_flops + attn_flops

    # Adaptive Ring/Context-Parallel degree: scales up to 32/48 GPUs across the prefill pool for 512K-1M
    if use_ring_cp:
        target_cp = node_gpus if context_len <= 131072 else (24 if context_len <= 524288 else 40)
        pool_limit = n_prefill_gpus if disaggregated else node_gpus
        cp_ranks = max(node_gpus, min(pool_limit, target_cp))
    else:
        cp_ranks = 4

    t_comp_s = total_prefill_flops / (cp_ranks * spec.gpu_bf16_tflops * 1e12)
    if use_ring_cp:
        ring_kv_bytes = kv_b_tok * context_len * ((cp_ranks - 1) / cp_ranks)
        t_ring_s = ring_kv_bytes / (cp_ranks * spec.ring_link_bw_gbps * 1e9)
        t_prefill_exec_s = max(t_comp_s, t_ring_s) * (1.03 + 0.002 * (cp_ranks / node_gpus))
    else:
        t_prefill_exec_s = t_comp_s * 1.28

    t_kv_xfer_s = ((kv_b_tok * l_miss) / (spec.kv_xfer_bw_gbps * 1e9)) if disaggregated else 0.0
    ttft_s = t_prefill_exec_s + t_kv_xfer_s

    # --- DECODE STAGE (TPOT) ---
    active_batch = min(max_batch_per_node, 16)
    node_hbm_bw = node_gpus * spec.gpu_hbm_bw_tbps * 1e12

    e_tau = expected_spec_accepted_tokens(spec_gamma, spec_alpha)
    verify_weight_s = (spec.weights_gb_bf16 * 1e9) / node_hbm_bw
    verify_kv_s = (active_batch * kv_gb_seq * 1e9) / node_hbm_bw
    draft_overhead_s = (spec_gamma * 0.00075) if spec_gamma > 0 else 0.0
    t_verify_step_s = verify_weight_s + verify_kv_s + draft_overhead_s
    base_tpot_ms = (t_verify_step_s / e_tau) * 1e3

    if disaggregated:
        tpot_ms = base_tpot_ms
        cv_ttft, cv_tpot = 0.14, 0.10
    elif use_chunked_prefill:
        chunk_flops = 2.0 * (spec.model_params_b * 1e9) * 4096.0 + (
            2.0 * spec.n_layers * spec.n_q_heads * spec.d_head * 4096.0 * (context_len * 0.5)
        )
        chunk_ms = (chunk_flops / (node_gpus * spec.gpu_bf16_tflops * 1e12)) * 1e3
        tpot_ms = base_tpot_ms + 0.35 * chunk_ms
        cv_ttft, cv_tpot = 0.22, 0.28
    else:
        tpot_ms = base_tpot_ms + 0.18 * (t_prefill_exec_s * 1e3)
        cv_ttft, cv_tpot = 0.25, 0.45

    # --- CLUSTER THROUGHPUT & GOODPUT ---
    if disaggregated:
        prefill_replicas = n_prefill_gpus / float(cp_ranks)
        n_d_nodes = n_decode_gpus / float(node_gpus)
        prefill_rps = prefill_replicas / max(1e-9, t_prefill_exec_s)
        decode_rps = (n_d_nodes * active_batch) / max(1e-9, (spec.output_tokens * tpot_ms / 1e3))
        raw_rps = min(prefill_rps, decode_rps)
    else:
        n_nodes = spec.total_gpus / float(node_gpus)
        node_cycle_s = active_batch * t_prefill_exec_s + (spec.output_tokens * tpot_ms / 1e3)
        raw_rps = (n_nodes * active_batch) / max(1e-9, node_cycle_s)

    slo_att = _compute_slo_attainment(ttft_s, tpot_ms, ttft_slo_s, tpot_slo_ms, cv_ttft, cv_tpot, seed=seed)
    goodput_rps = raw_rps * slo_att

    return ServingResult(
        system=system,
        context_len=context_len,
        n_prefill_gpus=n_prefill_gpus,
        n_decode_gpus=n_decode_gpus,
        cp_degree=cp_ranks,
        kv_gb_per_seq=kv_gb_seq,
        ttft_s=ttft_s,
        tpot_ms=tpot_ms,
        ttft_slo_s=ttft_slo_s,
        tpot_slo_ms=tpot_slo_ms,
        slo_attainment=slo_att,
        raw_throughput_rps=raw_rps,
        goodput_rps=goodput_rps,
        prefix_hit_rate=prefix_hit,
        max_decode_batch=active_batch,
        hbm_feasible=True,
    )


def optimize_disagg_pool_ratio(
    context_len: int,
    spec: ModelClusterSpec = ModelClusterSpec(),
    seed: int = 42,
) -> tuple[ServingResult, list[ServingResult]]:
    """Sweep all valid 8-GPU-node prefill/decode splits (N_P, N_D) to maximize goodput."""
    sweep: list[ServingResult] = []
    for n_p in range(spec.gpus_per_node, spec.total_gpus, spec.gpus_per_node):
        n_d = spec.total_gpus - n_p
        res = simulate_serving_config(
            system="millionctx_disagg_opt",
            context_len=context_len,
            n_prefill_gpus=n_p,
            n_decode_gpus=n_d,
            kv_bits=2,
            disaggregated=True,
            use_ring_cp=True,
            use_prefix_cache=True,
            use_chunked_prefill=False,
            spec_gamma=4,
            spec_alpha=0.78,
            spec=spec,
            seed=seed,
        )
        sweep.append(res)
    best = max(sweep, key=lambda r: (r.goodput_rps, r.slo_attainment, -r.tpot_ms))
    return best, sweep


def run_context_benchmark(
    context_lengths: tuple[int, ...] = (32768, 131072, 524288, 1048576),
    spec: ModelClusterSpec = ModelClusterSpec(),
    seed: int = 42,
) -> dict[int, dict[str, ServingResult]]:
    """Compare all 4 serving architectures across 32K, 128K, 512K, and 1M context lengths."""
    out: dict[int, dict[str, ServingResult]] = {}
    for L in context_lengths:
        opt_res, _ = optimize_disagg_pool_ratio(L, spec=spec, seed=seed)
        out[L] = {
            "colocated_bf16_naive": simulate_serving_config(
                "colocated_bf16_naive", L, 64, 0,
                kv_bits=16, disaggregated=False, use_ring_cp=False,
                use_prefix_cache=False, use_chunked_prefill=False,
                spec_gamma=0, spec_alpha=0.0, spec=spec, seed=seed,
            ),
            "disagg_bf16_static": simulate_serving_config(
                "disagg_bf16_static", L, 32, 32,
                kv_bits=16, disaggregated=True, use_ring_cp=True,
                use_prefix_cache=False, use_chunked_prefill=False,
                spec_gamma=0, spec_alpha=0.0, spec=spec, seed=seed,
            ),
            "colocated_chunked_int2": simulate_serving_config(
                "colocated_chunked_int2", L, 64, 0,
                kv_bits=2, disaggregated=False, use_ring_cp=True,
                use_prefix_cache=True, use_chunked_prefill=True,
                spec_gamma=0, spec_alpha=0.0, spec=spec, seed=seed,
            ),
            "millionctx_disagg_opt": opt_res,
        }
    return out
