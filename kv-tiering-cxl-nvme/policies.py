"""Eviction, prefetching, and admission policies for 3-tier KV-cache hierarchies.

Implements:
  - Baselines:
      1. ReactiveLRUPolicy (uniform LRU, reactive sync fetch, unfiltered NVMe write)
      2. BeladyMinOraclePolicy (clairvoyant Belady-MIN oracle, reactive fetch)
      3. PrefixDepthLFULRUPolicy (prefix-depth weighted LFU-LRU, reactive fetch)
  - Novel Methods:
      4. LookaheadCNBeladyPolicy (Layer-Lookahead Predictive Prefetching + Cost-Normalized Belady)
      5. TierGateKVPolicy (Admission-Filtered Dual-Tier Write-Back + Fetch-vs-Recompute)
      6. LookaheadTierGatePolicy (Full composed stack: Lookahead-CN-Belady + TierGate-KV)
  - Adversarial Dead-End Variants (for falsification):
      7. SyncNVMeBlockingPolicy (blocking NVMe decode stalls)
      8. SmallPage4KNVMePolicy (naive 4KB uncoalesced NVMe reads hitting IOPS wall)
      9. OverAggressivePrefetchPolicy (excessive delta or low predictor accuracy -> HBM pollution)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Set

from hardware_model import (
    HardwareProfile,
    ModelKVSpec,
    exact_admission_threshold,
    exact_lookahead_depth,
)
from workloads import KVPageMeta, WorkloadTrace


@dataclass
class PageRuntimeStats:
    """Online telemetry tracked per KV page (strictly causal, zero oracle peeking)."""

    page_id: int
    last_access_step: int = -1
    access_count: int = 0
    inserted_step: int = 0


@dataclass(frozen=True)
class PolicyConfig:
    """Configuration flags controlling eviction, prefetching, admission, and IO chunking."""

    name: str
    eviction_mode: str = "lru"  # lru | belady_oracle | prefix_lfu_lru | cn_belady
    enable_lookahead_prefetch: bool = False
    fixed_lookahead_delta: Optional[int] = None  # None -> auto exact delta*
    prefetch_accuracy: float = 0.94
    prefetch_buffer_cap_frac: float = 0.06       # bounded staging (<= 6% HBM)
    pollute_hbm_unbounded: bool = False          # True for adversarial over-aggressive prefetch
    enable_tiergate_admission: bool = False      # TierGate-KV write-back filter
    enable_fetch_vs_recompute: bool = False      # Dynamic NVMe fetch vs GPU recompute
    io_chunk_bytes: int = 2 * 1024 * 1024        # 2 MB coalesced vs 4 KB small-page
    force_sync_nvme_decode: bool = False         # Adversarial sync blocking NVMe during decode
    admit_all_to_nvme: bool = True


def estimate_online_reuse_prob(
    meta: KVPageMeta,
    stats: PageRuntimeStats,
    current_step: int,
    session_turn_counts: Dict[int, int],
    global_reuse_rate: float,
) -> float:
    """Strictly causal online reuse probability estimator.

    Combines only past observable signals:
      - `stats.access_count`: observed page hits (>= 2 strongly confirms hot reuse)
      - `session_turn_counts[meta.session_id]`: whether the owning session/doc has returned
      - `meta.prefix_depth`: shallower prefix-tree nodes have higher fanout/reuse
      - `global_reuse_rate`: online EWMA hit ratio (collapses to ~0 on single-turn traffic)
      - Recency exponential decay
    """
    sess_turns = session_turn_counts.get(meta.session_id, 1)

    if stats.access_count >= 2:
        # Directly observed page reuse
        base = min(0.96, 0.58 + 0.14 * (stats.access_count - 1))
    elif meta.session_id == -1:
        # Shared system prompt root
        base = 0.72 * max(0.25, global_reuse_rate)
    elif sess_turns >= 2:
        # Active multi-turn session or repeated corpus doc
        depth_w = 1.0 / (1.0 + 0.08 * meta.prefix_depth)
        base = min(0.85, (0.38 + 0.10 * min(sess_turns - 1, 4)) * depth_w)
    else:
        # First-seen single-turn page: shrink tightly toward observed global reuse rate
        depth_w = 0.30 / (1.0 + 0.35 * meta.prefix_depth)
        base = depth_w * global_reuse_rate

    age = max(0, current_step - stats.last_access_step)
    decay = 0.975 ** min(age, 120)
    return max(0.0, min(0.99, base * decay))


def select_eviction_victim(
    config: PolicyConfig,
    candidates: Set[int],
    tier: int,
    pages_meta: Dict[int, KVPageMeta],
    stats_map: Dict[int, PageRuntimeStats],
    session_turn_counts: Dict[int, int],
    global_reuse_rate: float,
    current_step: int,
    hw: HardwareProfile,
    model: ModelKVSpec,
    trace: WorkloadTrace,
    next_use_cursor: Dict[int, int],
    pinned: Set[int],
) -> int:
    """Selects a single victim page_id from `candidates` (avoiding `pinned` if possible)."""
    pool = [pid for pid in candidates if pid not in pinned]
    if not pool:
        pool = list(candidates)
    pool.sort()

    mode = config.eviction_mode

    if mode == "lru":
        return min(pool, key=lambda pid: (stats_map[pid].last_access_step, pid))

    if mode == "belady_oracle":
        def next_use_dist(pid: int) -> int:
            pos_list = trace.page_access_positions.get(pid, [])
            cur = next_use_cursor.get(pid, 0)
            while cur < len(pos_list) and pos_list[cur] <= current_step:
                cur += 1
            next_use_cursor[pid] = cur
            if cur >= len(pos_list):
                return 10**9
            return pos_list[cur] - current_step

        return max(pool, key=lambda pid: (next_use_dist(pid), -pid))

    if mode == "prefix_lfu_lru":
        def keep_score(pid: int) -> float:
            meta = pages_meta[pid]
            st = stats_map[pid]
            age = max(1, current_step - st.last_access_step + 1)
            depth_w = 1.0 / (1.0 + 0.25 * meta.prefix_depth)
            return depth_w * (st.access_count + 0.5) / (age ** 0.5)

        return min(pool, key=lambda pid: (keep_score(pid), pid))

    if mode == "cn_belady":
        # Cost-Normalized Belady: v(p) = ReuseProb(p) * C_miss(tier(p)) / Size(p)
        def cn_value(pid: int) -> float:
            meta = pages_meta[pid]
            st = stats_map[pid]
            p_reuse = estimate_online_reuse_prob(
                meta, st, current_step, session_turn_counts, global_reuse_rate
            )
            t_recomp = hw.page_recompute_time_us(model, meta.context_pos_tokens)
            t_dram = hw.fetch_time_us(1, meta.size_bytes_per_layer)
            t_nvme = hw.fetch_time_us(2, meta.size_bytes_per_layer, config.io_chunk_bytes)

            if tier == 0:
                c_miss = t_dram + 0.30 * min(t_nvme, t_recomp)
            elif tier == 1:
                c_miss = min(t_nvme, t_recomp)
            else:
                c_miss = t_recomp

            size_mb = max(1e-6, meta.size_bytes_per_layer / (1024.0 * 1024.0))
            return (p_reuse * c_miss) / size_mb

        return min(pool, key=lambda pid: (cn_value(pid), pid))

    raise ValueError(f"Unknown eviction_mode: {mode}")


def should_admit_to_nvme(
    config: PolicyConfig,
    meta: KVPageMeta,
    stats: PageRuntimeStats,
    session_turn_counts: Dict[int, int],
    global_reuse_rate: float,
    current_step: int,
    hw: HardwareProfile,
    model: ModelKVSpec,
) -> bool:
    """TierGate-KV admission filter: admit to NVMe iff expected reuse >= p*_reuse."""
    if not config.enable_tiergate_admission:
        return config.admit_all_to_nvme

    t_write = hw.nvme_write_time_us(meta.size_bytes_per_layer, config.io_chunk_bytes)
    t_read = hw.fetch_time_us(2, meta.size_bytes_per_layer, config.io_chunk_bytes)
    t_recompute = hw.page_recompute_time_us(model, meta.context_pos_tokens)

    if t_read >= t_recompute:
        return False

    p_star = exact_admission_threshold(t_write, t_read, t_recompute)
    if p_star > 1.0:
        return False

    p_hat = estimate_online_reuse_prob(
        meta, stats, current_step, session_turn_counts, global_reuse_rate
    )
    return p_hat >= p_star


def compute_effective_lookahead(
    config: PolicyConfig,
    tier: int,
    transfer_bytes: int,
    layer_time_us: float,
    hw: HardwareProfile,
) -> int:
    """Returns lookahead depth delta used for prefetching from `tier`."""
    if not config.enable_lookahead_prefetch:
        return 0
    if config.fixed_lookahead_delta is not None:
        return config.fixed_lookahead_delta
    t_fetch = hw.fetch_time_us(tier, transfer_bytes, config.io_chunk_bytes)
    return exact_lookahead_depth(t_fetch, layer_time_us)


# Canonical policy presets
POLICY_REACTIVE_LRU = PolicyConfig(
    name="Reactive-LRU",
    eviction_mode="lru",
    enable_lookahead_prefetch=False,
    enable_tiergate_admission=False,
    enable_fetch_vs_recompute=False,
    io_chunk_bytes=2 * 1024 * 1024,
)

POLICY_BELADY_ORACLE = PolicyConfig(
    name="Belady-MIN-Oracle",
    eviction_mode="belady_oracle",
    enable_lookahead_prefetch=False,
    enable_tiergate_admission=False,
    enable_fetch_vs_recompute=False,
    io_chunk_bytes=2 * 1024 * 1024,
)

POLICY_PREFIX_LFU_LRU = PolicyConfig(
    name="Prefix-Depth-LFU-LRU",
    eviction_mode="prefix_lfu_lru",
    enable_lookahead_prefetch=False,
    enable_tiergate_admission=False,
    enable_fetch_vs_recompute=False,
    io_chunk_bytes=2 * 1024 * 1024,
)

POLICY_LOOKAHEAD_CN_BELADY = PolicyConfig(
    name="Lookahead-CN-Belady",
    eviction_mode="cn_belady",
    enable_lookahead_prefetch=True,
    fixed_lookahead_delta=None,
    prefetch_accuracy=0.94,
    prefetch_buffer_cap_frac=0.06,
    enable_tiergate_admission=False,
    enable_fetch_vs_recompute=True,
    io_chunk_bytes=2 * 1024 * 1024,
)

POLICY_TIERGATE_KV = PolicyConfig(
    name="TierGate-KV",
    eviction_mode="cn_belady",
    enable_lookahead_prefetch=False,
    enable_tiergate_admission=True,
    enable_fetch_vs_recompute=True,
    io_chunk_bytes=2 * 1024 * 1024,
)

POLICY_LOOKAHEAD_TIERGATE = PolicyConfig(
    name="Lookahead-CN-Belady+TierGate-KV",
    eviction_mode="cn_belady",
    enable_lookahead_prefetch=True,
    fixed_lookahead_delta=None,
    prefetch_accuracy=0.94,
    prefetch_buffer_cap_frac=0.06,
    enable_tiergate_admission=True,
    enable_fetch_vs_recompute=True,
    io_chunk_bytes=2 * 1024 * 1024,
)

# Adversarial falsification presets
POLICY_SYNC_NVME_DECODE = PolicyConfig(
    name="Adv-Sync-NVMe-Decode",
    eviction_mode="lru",
    enable_lookahead_prefetch=False,
    enable_tiergate_admission=False,
    enable_fetch_vs_recompute=False,
    io_chunk_bytes=2 * 1024 * 1024,
    force_sync_nvme_decode=True,
)

POLICY_SMALL_PAGE_4K = PolicyConfig(
    name="Adv-SmallPage-4KB-NVMe",
    eviction_mode="lru",
    enable_lookahead_prefetch=False,
    enable_tiergate_admission=False,
    enable_fetch_vs_recompute=False,
    io_chunk_bytes=4 * 1024,
)

POLICY_OVER_AGGRESSIVE_PREFETCH = PolicyConfig(
    name="Adv-OverAggressive-Prefetch",
    eviction_mode="lru",
    enable_lookahead_prefetch=True,
    fixed_lookahead_delta=18,
    prefetch_accuracy=0.25,
    prefetch_buffer_cap_frac=0.65,
    pollute_hbm_unbounded=True,
    enable_tiergate_admission=False,
    enable_fetch_vs_recompute=False,
    io_chunk_bytes=2 * 1024 * 1024,
)
