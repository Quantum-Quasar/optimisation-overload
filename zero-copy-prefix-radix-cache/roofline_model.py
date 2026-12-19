"""H100-SXM5 (TP=4) roofline, fragmentation, and lock-contention queueing model
for zero-copy prefix-radix KV caching (Llama-3-70B GQA serving regime).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ServingHardwareSpec:
    """Calibrated 4x H100-SXM5 (TP=4) node serving a 70B GQA model in FP16."""

    name: str = "4xH100-SXM5-TP4-70B-GQA"
    effective_tflops: float = 2176.0  # 4 * 989 TFLOPS * 0.55 MFU
    effective_hbm_tb_s: float = 10.8  # 4 * 3.35 TB/s * 0.806 util
    n_layers: int = 80
    n_q_heads: int = 64
    n_kv_heads: int = 8
    head_dim: int = 128
    params_billions: float = 70.0
    kv_bytes_per_token: int = 327_680  # 2 * 80 * 8 * 128 * 2 bytes = 320 KiB/tok
    launch_overhead_ms: float = 2.0
    per_page_meta_ms: float = 0.045  # PagedAttention block-table + radix indirection per page
    page_meta_bytes: int = 128  # Host/GPU page-table descriptor & radix node metadata


DEFAULT_SPEC = ServingHardwareSpec()


def compute_prefill_compute_ms(
    prompt_len: int,
    matched_tokens: int,
    page_size: int,
    spec: ServingHardwareSpec = DEFAULT_SPEC,
) -> float:
    """Compute prefill execution time (ms) excluding lock-contention wait.

    When `matched_tokens` prefix tokens are reused zero-copy from KV cache:
    - Dense projection + FFN FLOPs run only on `unmatched = prompt_len - matched_tokens`.
    - Attention FLOPs run for `unmatched` queries attending to `matched + unmatched/2` keys.
    - Cached KV bytes are read from HBM3 at `effective_hbm_tb_s`.
    - Page-table indirection / radix metadata overhead scales with `ceil(prompt_len / page_size)`.
    """
    if prompt_len <= 0:
        return spec.launch_overhead_ms
    matched = max(0, min(matched_tokens, prompt_len))
    unmatched = prompt_len - matched

    # Dense projection + FFN FLOPs: ~2 * P_params per unmatched token
    dense_flops = 2.0 * (spec.params_billions * 1e9) * unmatched
    # Causal attention FLOPs for unmatched queries attending over cached + new keys
    attn_flops = (
        4.0
        * spec.n_layers
        * spec.n_q_heads
        * spec.head_dim
        * unmatched
        * (matched + 0.5 * unmatched)
    )
    compute_ms = ((dense_flops + attn_flops) / (spec.effective_tflops * 1e12)) * 1e3

    # HBM read time for zero-copy reused prefix KV pages
    cached_kv_bytes = matched * spec.kv_bytes_per_token
    hbm_read_ms = (cached_kv_bytes / (spec.effective_hbm_tb_s * 1e12)) * 1e3

    # PagedAttention block-table + radix node indirection overhead
    n_pages = math.ceil(prompt_len / max(1, page_size))
    meta_ms = n_pages * spec.per_page_meta_ms

    return spec.launch_overhead_ms + compute_ms + hbm_read_ms + meta_ms


def compute_lock_wait_ms(
    qps: float,
    num_shards: int,
    critical_section_ms: float,
    write_fraction: float = 1.0,
    lock_free_reads: bool = False,
    saturation_cap_ms: float = 500.0,
) -> tuple[float, float, bool]:
    """M/M/1 queueing delay (ms) for radix-tree lock contention.

    Returns `(wait_plus_service_ms, rho, saturated)`.
    - Global mutex: `num_shards=1`, `lock_free_reads=False`, `write_fraction=1.0`.
    - Sharded lock-free (`TenantGuard-RadixKV`): `num_shards=S`, `lock_free_reads=True`,
      so only write/CoW/eviction operations (`write_fraction`) contend per shard, while
      read-only prefix hits pay only a constant 0.05 ms RCU traversal.
    """
    if qps <= 0.0 or critical_section_ms <= 0.0:
        return (0.0, 0.0, False)

    eff_qps = (qps * write_fraction if lock_free_reads else qps) / max(1, num_shards)
    t_cs_sec = critical_section_ms / 1e3
    rho = eff_qps * t_cs_sec

    if rho >= 0.995:
        return (saturation_cap_ms, rho, True)

    # M/M/1 expected queueing wait + service time for contending requests
    queue_wait_ms = (rho / (1.0 - rho)) * critical_section_ms
    total_contend_ms = critical_section_ms + queue_wait_ms

    if lock_free_reads:
        rcu_read_ms = 0.05
        expected_ms = write_fraction * total_contend_ms + (1.0 - write_fraction) * rcu_read_ms
        return (min(expected_ms, saturation_cap_ms), rho, False)

    return (min(total_contend_ms, saturation_cap_ms), rho, False)


def page_internal_fragmentation(seq_len: int, page_size: int) -> int:
    """Exact tail-page wasted token slots in [0, page_size - 1]."""
    if page_size <= 1 or seq_len <= 0:
        return 0
    return (page_size - (seq_len % page_size)) % page_size
