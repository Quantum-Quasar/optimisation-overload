"""
FairPin-MultiTurnKV: Deterministic Multi-Tenant Multi-Turn KV Cache Simulator
=============================================================================

Models 8 heterogeneous agentic tenants sharing a 1024-block HBM KV cache
(16 tokens/block = 16,384 cached KV tokens, ~40 GB HBM KV pool on H100):
  - 2 Hog Agents (T0, T1): heavy long-context coding/search agents firing
    rapid back-to-back turns with large 300-block sessions & bursty tool calls.
  - 4 Interactive Multi-Turn Agents (T2..T5): conversational/tool-use agents
    with 96-112 block reusable prefixes and realistic think-time gaps between turns.
  - 2 Elastic / Intermittently Idle Tenants (T6, T7): active in half the phases
    with 160-block working sets (> static slice 128), idle in the other half,
    creating elastic slack that work-conserving policies can harvest.

Compares 4 KV-cache eviction policies on the exact same deterministic trace:
  1. Global-LRU: single global LRU pool (hog bursts evict interactive prefixes).
  2. Unbounded-Pin: pins every active session until completion with no cap
     (hog tenants fill HBM -> OOM admission rejections / starvation).
  3. Static-Partition: hard C/K = 128-block slice per tenant (fair, zero OOM,
     but non-work-conserving: idle slices wasted while 160-block sessions thrash).
  4. FairPin-MultiTurnKV: per-tenant protected fair-share floor F = C/K = 128
     (pinned prefixes immune to cross-tenant eviction) + work-conserving elastic
     borrowing of idle slack + max-over-share weighted-LRU reclamation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class TurnEvent:
    step: int
    tenant_id: int
    session_id: str
    tenant_class: str          # "hog", "interactive", "elastic"
    prefix_blocks: Tuple[str, ...]
    new_blocks: Tuple[str, ...]
    is_session_end: bool = False


@dataclass(frozen=True)
class PolicyMetrics:
    policy_name: str
    total_turns: int
    oom_rejections: int
    overall_prefix_hit_rate: float
    interactive_prefix_hit_rate: float
    elastic_prefix_hit_rate: float
    hog_prefix_hit_rate: float
    jain_fairness_hit_rate: float
    jain_fairness_occupancy: float
    avg_ttft_ms: float
    p95_ttft_ms: float
    interactive_p95_ttft_ms: float
    avg_hbm_utilization: float
    re_prefill_blocks: int


def generate_deterministic_workload(num_steps: int = 240) -> List[TurnEvent]:
    """
    Generate a 100% deterministic bursty multi-tenant agentic trace (8 tenants).
    - T0, T1 ("hog"): bursty heavy coding agents; each turn touches 260-block
      rapidly rotating working set (tool dumps + long context), firing frequently.
    - T2, T3, T4, T5 ("interactive"): 4 multi-turn agents with 96-block shared
      prefix + 4 new blocks/turn (total <= 120 <= floor 128), spaced by think-time.
    - T6, T7 ("elastic"): 160-block working set (> static 128); T6 active in steps
      [0, 120) while T7 is idle; T7 active in [120, 240) while T6 is idle.
    """
    events: List[TurnEvent] = []
    # Track per-tenant session counters and prefix pools
    inter_turn_count = {t: 0 for t in (2, 3, 4, 5)}
    elastic_turn_count = {t: 0 for t in (6, 7)}
    hog_turn_count = {t: 0 for t in (0, 1)}

    for step in range(num_steps):
        # 1. Hog tenants (T0, T1) fire bursts almost every step with rotating tool dumps
        for hog_id in (0, 1):
            if (step + hog_id) % 2 == 0 or (step % 15 in (3, 4, 5, 6)):
                k = hog_turn_count[hog_id]
                hog_turn_count[hog_id] += 1
                # Each hog rotates sessions every 8 turns, holding 220 prefix + 40 new blocks
                sess_idx = k // 8
                turn_in_sess = k % 8
                sess_id = f"T{hog_id}_S{sess_idx}"
                base_prefix = tuple(f"{sess_id}_P{b}" for b in range(200))
                # Accumulate previous turn blocks up to 240, then add 24 fresh tool-output blocks
                prev_hist = tuple(f"{sess_id}_H{t}_{b}" for t in range(turn_in_sess) for b in range(8))
                prefix = base_prefix + prev_hist
                new_blks = tuple(f"{sess_id}_H{turn_in_sess}_{b}" for b in range(24))
                events.append(
                    TurnEvent(
                        step=step,
                        tenant_id=hog_id,
                        session_id=sess_id,
                        tenant_class="hog",
                        prefix_blocks=prefix,
                        new_blocks=new_blks,
                        is_session_end=(turn_in_sess == 7),
                    )
                )

        # 2. Interactive multi-turn tenants (T2..T5): fire every 6 steps (realistic think-time)
        # During those 6 steps, hog bursts flood the cache!
        inter_id = 2 + (step % 4)
        if step % 2 == 0:
            k = inter_turn_count[inter_id]
            inter_turn_count[inter_id] += 1
            sess_idx = k // 6
            turn_in_sess = k % 6
            sess_id = f"T{inter_id}_S{sess_idx}"
            # 96-block system+repo prefix + 4 blocks/turn -> max 120 blocks (<= floor 128)
            base_prefix = tuple(f"{sess_id}_P{b}" for b in range(96))
            prev_hist = tuple(f"{sess_id}_H{t}_{b}" for t in range(turn_in_sess) for b in range(4))
            prefix = base_prefix + prev_hist
            new_blks = tuple(f"{sess_id}_H{turn_in_sess}_{b}" for b in range(4))
            events.append(
                TurnEvent(
                    step=step,
                    tenant_id=inter_id,
                    session_id=sess_id,
                    tenant_class="interactive",
                    prefix_blocks=prefix,
                    new_blocks=new_blks,
                    is_session_end=(turn_in_sess == 5),
                )
            )

        # 3. Elastic tenants (T6 active first half, T7 active second half):
        # 160-block working set (> static slice 128, but easily fits with elastic borrowing!)
        active_el = 6 if step < num_steps // 2 else 7
        if step % 3 == 0:
            k = elastic_turn_count[active_el]
            elastic_turn_count[active_el] += 1
            sess_idx = k // 8
            turn_in_sess = k % 8
            sess_id = f"T{active_el}_S{sess_idx}"
            base_prefix = tuple(f"{sess_id}_P{b}" for b in range(148))
            prev_hist = tuple(f"{sess_id}_H{t}_{b}" for t in range(turn_in_sess) for b in range(2))
            prefix = base_prefix + prev_hist
            new_blks = tuple(f"{sess_id}_H{turn_in_sess}_{b}" for b in range(4))
            events.append(
                TurnEvent(
                    step=step,
                    tenant_id=active_el,
                    session_id=sess_id,
                    tenant_class="elastic",
                    prefix_blocks=prefix,
                    new_blocks=new_blks,
                    is_session_end=(turn_in_sess == 7),
                )
            )

    return events


def jain_index(values: List[float]) -> float:
    """Exact Jain's Fairness Index: (sum x)^2 / (n * sum(x^2))."""
    if not values:
        return 1.0
    s = sum(values)
    sq = sum(v * v for v in values)
    if sq == 0.0:
        return 1.0
    return (s * s) / (len(values) * sq)


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1))))
    return s[idx]


class KVCacheSimulator:
    """Deterministic block-level KV cache simulator supporting 4 policies."""

    def __init__(
        self,
        policy: str,
        capacity_blocks: int = 1024,
        num_tenants: int = 8,
    ) -> None:
        self.policy = policy
        self.capacity = capacity_blocks
        self.num_tenants = num_tenants
        self.floor = capacity_blocks // num_tenants  # 128 blocks/tenant

        # block_id -> (tenant_id, session_id, last_used_tick, is_pinned, reuse_weight)
        self.blocks: Dict[str, Tuple[int, str, int, bool, float]] = {}
        self.tenant_blocks: Dict[int, Set[str]] = {t: set() for t in range(num_tenants)}
        self.tick = 0

    def _evict_block(self, blk: str) -> None:
        tid, _, _, _, _ = self.blocks.pop(blk)
        self.tenant_blocks[tid].remove(blk)

    def _select_victim(self, requester: int) -> str | None:
        if not self.blocks:
            return None

        if self.policy == "global_lru":
            return min(self.blocks.keys(), key=lambda b: self.blocks[b][2])

        if self.policy == "unbounded_pin":
            # Only unpinned blocks can be evicted
            unpinned = [b for b, meta in self.blocks.items() if not meta[3]]
            if not unpinned:
                return None
            return min(unpinned, key=lambda b: self.blocks[b][2])

        if self.policy == "static_partition":
            # Only evict from requester's own static slice
            own = self.tenant_blocks[requester]
            if not own:
                return None
            return min(own, key=lambda b: self.blocks[b][2])

        if self.policy == "fairpin":
            # Max-min fair-share reclamation + weighted LRU:
            # 1. Find tenants strictly over their protected floor (u_j > F)
            over_tenants = [
                t for t in range(self.num_tenants) if len(self.tenant_blocks[t]) > self.floor
            ]
            if over_tenants:
                # Pick tenant with largest excess (u_j - F); evict its lowest priority block
                # (prefer unpinned, then lowest score = tick + weight_bonus)
                max_excess = max(len(self.tenant_blocks[t]) - self.floor for t in over_tenants)
                candidates_t = [
                    t for t in over_tenants if (len(self.tenant_blocks[t]) - self.floor) == max_excess
                ]
                cand_blocks = [b for t in candidates_t for b in self.tenant_blocks[t]]
                return min(
                    cand_blocks,
                    key=lambda b: (
                        1 if self.blocks[b][3] else 0,            # unpinned first
                        self.blocks[b][2] + self.blocks[b][4],    # weighted LRU
                    ),
                )
            # 2. If no tenant is over floor, evict from requester's own blocks
            own = self.tenant_blocks[requester]
            if own:
                return min(
                    own,
                    key=lambda b: (
                        1 if self.blocks[b][3] else 0,
                        self.blocks[b][2] + self.blocks[b][4],
                    ),
                )
            return min(self.blocks.keys(), key=lambda b: self.blocks[b][2])

        raise ValueError(f"Unknown policy: {self.policy}")

    def _admit_block(
        self,
        blk: str,
        tenant_id: int,
        session_id: str,
        pin_desired: bool,
        reuse_weight: float,
    ) -> bool:
        self.tick += 1
        if blk in self.blocks:
            tid, sid, _, was_pinned, w = self.blocks[blk]
            self.blocks[blk] = (tid, sid, self.tick, was_pinned or pin_desired, max(w, reuse_weight))
            return True

        # Static partition enforces hard per-tenant slice F
        if self.policy == "static_partition":
            while len(self.tenant_blocks[tenant_id]) >= self.floor:
                v = self._select_victim(tenant_id)
                if v is None:
                    return False
                self._evict_block(v)
        else:
            # Global capacity check
            while len(self.blocks) >= self.capacity:
                v = self._select_victim(tenant_id)
                if v is None:
                    return False  # OOM / starvation!
                self._evict_block(v)

        # Determine effective pin status
        if self.policy == "unbounded_pin":
            eff_pin = True
        elif self.policy == "fairpin":
            # Only pin up to per-tenant protected floor F (zero-OOM invariant!)
            cur_pinned = sum(1 for b in self.tenant_blocks[tenant_id] if self.blocks[b][3])
            eff_pin = pin_desired and (cur_pinned < self.floor)
        else:
            eff_pin = False

        self.blocks[blk] = (tenant_id, session_id, self.tick, eff_pin, reuse_weight)
        self.tenant_blocks[tenant_id].add(blk)
        assert len(self.blocks) <= self.capacity, "HBM capacity invariant violated!"
        return True

    def _release_session_pins(self, tenant_id: int, session_id: str) -> None:
        for blk in list(self.tenant_blocks[tenant_id]):
            tid, sid, t, pinned, w = self.blocks[blk]
            if sid == session_id and pinned:
                self.blocks[blk] = (tid, sid, t, False, 0.0)

    def run(self, events: List[TurnEvent]) -> PolicyMetrics:
        oom_rejections = 0
        total_prefix_req = 0
        total_prefix_hit = 0
        re_prefill_blocks = 0

        class_req = {"hog": 0, "interactive": 0, "elastic": 0}
        class_hit = {"hog": 0, "interactive": 0, "elastic": 0}
        tenant_req = {t: 0 for t in range(self.num_tenants)}
        tenant_hit = {t: 0 for t in range(self.num_tenants)}
        tenant_occ_sum = {t: 0.0 for t in range(self.num_tenants)}

        ttfts: List[float] = []
        inter_ttfts: List[float] = []
        util_samples: List[float] = []

        for ev in events:
            t_id = ev.tenant_id
            # Count prefix hits BEFORE admitting missing prefix blocks
            req_n = len(ev.prefix_blocks)
            hits = sum(1 for b in ev.prefix_blocks if b in self.blocks)
            misses = req_n - hits

            # Check if unbounded_pin can even admit the missing + new blocks
            if self.policy == "unbounded_pin":
                unpinned_avail = sum(1 for meta in self.blocks.values() if not meta[3])
                free_slots = (self.capacity - len(self.blocks)) + unpinned_avail
                needed = misses + len(ev.new_blocks)
                if needed > free_slots:
                    # Admission OOM rejection! Turn suffers full penalty & 0 hits
                    oom_rejections += 1
                    total_prefix_req += req_n
                    class_req[ev.tenant_class] += req_n
                    tenant_req[t_id] += req_n
                    re_prefill_blocks += req_n
                    # OOM queuing / retry penalty TTFT
                    ttft_ms = 250.0 + 0.45 * (req_n + len(ev.new_blocks))
                    ttfts.append(ttft_ms)
                    if ev.tenant_class == "interactive":
                        inter_ttfts.append(ttft_ms)
                    util_samples.append(len(self.blocks) / self.capacity)
                    for t in range(self.num_tenants):
                        tenant_occ_sum[t] += len(self.tenant_blocks[t])
                    continue

            total_prefix_req += req_n
            total_prefix_hit += hits
            re_prefill_blocks += misses
            class_req[ev.tenant_class] += req_n
            class_hit[ev.tenant_class] += hits
            tenant_req[t_id] += req_n
            tenant_hit[t_id] += hits

            # Admit / refresh prefix blocks (with higher reuse weight for early shared prefix)
            for idx, b in enumerate(ev.prefix_blocks):
                # Pin multi-turn shared prefix blocks within tenant's floor
                pin_flag = (idx < self.floor)
                weight = 40.0 if idx < 96 else 10.0
                self._admit_block(b, t_id, ev.session_id, pin_flag, weight)

            # Admit newly generated turn blocks
            for b in ev.new_blocks:
                self._admit_block(b, t_id, ev.session_id, False, 5.0)

            if ev.is_session_end:
                self._release_session_pins(t_id, ev.session_id)

            # TTFT model (ms): base scheduling 12ms + 0.45ms/missed-block + 0.04ms/hit-block + 0.45ms/new-block
            ttft_ms = 12.0 + 0.45 * (misses + len(ev.new_blocks)) + 0.04 * hits
            ttfts.append(ttft_ms)
            if ev.tenant_class == "interactive":
                inter_ttfts.append(ttft_ms)

            util_samples.append(len(self.blocks) / self.capacity)
            for t in range(self.num_tenants):
                tenant_occ_sum[t] += len(self.tenant_blocks[t])

        per_tenant_hr = [
            (tenant_hit[t] / tenant_req[t]) if tenant_req[t] > 0 else 1.0
            for t in range(self.num_tenants)
        ]
        per_tenant_occ = [tenant_occ_sum[t] / max(1, len(events)) for t in range(self.num_tenants)]

        return PolicyMetrics(
            policy_name=self.policy,
            total_turns=len(events),
            oom_rejections=oom_rejections,
            overall_prefix_hit_rate=total_prefix_hit / max(1, total_prefix_req),
            interactive_prefix_hit_rate=class_hit["interactive"] / max(1, class_req["interactive"]),
            elastic_prefix_hit_rate=class_hit["elastic"] / max(1, class_req["elastic"]),
            hog_prefix_hit_rate=class_hit["hog"] / max(1, class_req["hog"]),
            jain_fairness_hit_rate=jain_index(per_tenant_hr),
            jain_fairness_occupancy=jain_index(per_tenant_occ),
            avg_ttft_ms=sum(ttfts) / max(1, len(ttfts)),
            p95_ttft_ms=percentile(ttfts, 95.0),
            interactive_p95_ttft_ms=percentile(inter_ttfts, 95.0),
            avg_hbm_utilization=sum(util_samples) / max(1, len(util_samples)),
            re_prefill_blocks=re_prefill_blocks,
        )


def run_benchmark(num_steps: int = 240, capacity_blocks: int = 1024) -> Dict[str, PolicyMetrics]:
    events = generate_deterministic_workload(num_steps=num_steps)
    results: Dict[str, PolicyMetrics] = {}
    for policy in ("global_lru", "unbounded_pin", "static_partition", "fairpin"):
        sim = KVCacheSimulator(policy=policy, capacity_blocks=capacity_blocks, num_tenants=8)
        results[policy] = sim.run(events)
    return results


def format_report(results: Dict[str, PolicyMetrics]) -> str:
    lines = [
        "=== FairPin-MultiTurnKV Multi-Tenant Benchmark (C=1024 blocks, 8 tenants) ===",
        f"{'Policy':<18} {'OOM':>4} {'AllHit':>7} {'IntHit':>7} {'ElHit':>7} "
        f"{'JainHR':>7} {'AvgTTFT':>8} {'IntP95':>8} {'HBMUtil':>8}",
    ]
    for name in ("global_lru", "unbounded_pin", "static_partition", "fairpin"):
        m = results[name]
        lines.append(
            f"{m.policy_name:<18} {m.oom_rejections:>4} "
            f"{m.overall_prefix_hit_rate*100:>6.1f}% "
            f"{m.interactive_prefix_hit_rate*100:>6.1f}% "
            f"{m.elastic_prefix_hit_rate*100:>6.1f}% "
            f"{m.jain_fairness_hit_rate:>7.3f} "
            f"{m.avg_ttft_ms:>7.1f}ms "
            f"{m.interactive_p95_ttft_ms:>7.1f}ms "
            f"{m.avg_hbm_utilization*100:>7.1f}%"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    res = run_benchmark()
    print(format_report(res))
