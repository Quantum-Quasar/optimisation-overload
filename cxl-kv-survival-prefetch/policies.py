"""KV cache tiering, eviction, admission, and prefetch policies.

Implements 5 primary policies plus 3 ablation/graveyard variants:
1. `LRU` — Reactive Least-Recently-Used with unfiltered NVMe write-back.
2. `LFU` — Reactive Least-Frequently-Used with unfiltered NVMe write-back.
3. `Lookahead-CN-Belady` — Heuristic fixed-depth lookahead + cost-normalized
   Belady scoring + TierGate-KV admission (from `kv-tiering-cxl-nvme`).
4. `Oracle-Belady-OPT` — Clairvoyant optimal eviction using exact future `next_use_step`.
5. `SurvPrefetch-CXL` — Novel online Weibull hazard survival estimator +
   bandwidth-aware C2C/CXL prefetch queue + strict 3-stage tail-latency gating.
Ablations / Graveyard probes:
- `SurvPrefetch-Ungated` — Survival prefetch WITHOUT tail-latency / precision gating.
- `SurvPrefetch-Exp` — Same as `SurvPrefetch-CXL` but memoryless exponential hazard (k=1).
- `StaticDepth-Prefetch` — Fixed-depth prefetching ignoring CXL queue slack.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Protocol

from hardware_fabric import FabricProfile
from survival_model import OnlineSurvivalEstimator
from workloads import TraceEvent


@dataclass
class PolicyDecision:
    evict_c2c: int | None = None
    evict_cxl: int | None = None
    admit_nvme: bool = True
    prefetch_candidates: list[tuple[int, str]] = field(default_factory=list)  # (block_id, src_tier)
    gate_throttled: bool = False


class TierPolicy(Protocol):
    name: str

    def on_access(
        self,
        event: TraceEvent,
        c2c: OrderedDict[int, int],
        cxl: OrderedDict[int, int],
        nvme: OrderedDict[int, int],
        hit_tier: str,
        fabric: FabricProfile,
        current_stall_us: float,
    ) -> list[tuple[int, str]]: ...

    def choose_c2c_victim(
        self,
        c2c: OrderedDict[int, int],
        step: int,
        fabric: FabricProfile,
    ) -> int: ...

    def choose_cxl_victim(
        self,
        cxl: OrderedDict[int, int],
        step: int,
        fabric: FabricProfile,
    ) -> int: ...

    def should_admit_nvme(
        self,
        block_id: int,
        step: int,
        fabric: FabricProfile,
    ) -> bool: ...

    def record_prefetch_outcome(self, hit: bool) -> None: ...


class BasePolicy:
    name: str = "Base"

    def __init__(self, name: str) -> None:
        self.name = name
        self.freq: dict[int, int] = {}
        self.last_used: dict[int, int] = {}
        self.next_use: dict[int, int] = {}

    def _track_basic(self, event: TraceEvent) -> None:
        bid = event.block_id
        self.freq[bid] = self.freq.get(bid, 0) + 1
        self.last_used[bid] = event.step
        self.next_use[bid] = event.next_use_step

    def on_access(
        self,
        event: TraceEvent,
        c2c: OrderedDict[int, int],
        cxl: OrderedDict[int, int],
        nvme: OrderedDict[int, int],
        hit_tier: str,
        fabric: FabricProfile,
        current_stall_us: float,
    ) -> list[tuple[int, str]]:
        self._track_basic(event)
        return []

    def choose_c2c_victim(self, c2c: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        return next(iter(c2c))

    def choose_cxl_victim(self, cxl: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        return next(iter(cxl))

    def should_admit_nvme(self, block_id: int, step: int, fabric: FabricProfile) -> bool:
        return True

    def record_prefetch_outcome(self, hit: bool) -> None:
        pass


class LRUPolicy(BasePolicy):
    def __init__(self) -> None:
        super().__init__("LRU")


class LFUPolicy(BasePolicy):
    def __init__(self) -> None:
        super().__init__("LFU")

    def choose_c2c_victim(self, c2c: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        return min(c2c.keys(), key=lambda b: (self.freq.get(b, 0), self.last_used.get(b, 0)))

    def choose_cxl_victim(self, cxl: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        return min(cxl.keys(), key=lambda b: (self.freq.get(b, 0), self.last_used.get(b, 0)))


class OracleBeladyOPTPolicy(BasePolicy):
    """Clairvoyant Belady-OPT eviction with zero-reuse-aware NVMe admission."""

    def __init__(self) -> None:
        super().__init__("Oracle-Belady-OPT")

    def choose_c2c_victim(self, c2c: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        return max(c2c.keys(), key=lambda b: self.next_use.get(b, 10**9))

    def choose_cxl_victim(self, cxl: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        return max(cxl.keys(), key=lambda b: self.next_use.get(b, 10**9))

    def should_admit_nvme(self, block_id: int, step: int, fabric: FabricProfile) -> bool:
        # Clairvoyant admission: only write blocks that will actually be reused
        return self.next_use.get(block_id, 10**9) < 10**9


class LookaheadCNBeladyPolicy(BasePolicy):
    """Heuristic baseline from `kv-tiering-cxl-nvme`: fixed lookahead + CN-Belady + TierGate-KV."""

    def __init__(self, lookahead_depth: int = 2, enable_tiergate: bool = True) -> None:
        super().__init__("Lookahead-CN-Belady")
        self.lookahead_depth = lookahead_depth
        self.enable_tiergate = enable_tiergate
        self.seen_count: dict[int, int] = {}
        self.total_accesses = 0
        self.total_repeats = 0

    def _heuristic_reuse_prob(self, block_id: int, step: int) -> float:
        c = self.seen_count.get(block_id, 0)
        if c == 0:
            return 0.0
        age = max(1, step - self.last_used.get(block_id, step))
        global_rep = self.total_repeats / max(1.0, float(self.total_accesses))
        if c == 1:
            return min(0.55, 0.9 * global_rep) / (1.0 + age / 64.0)
        # Simple recency-frequency heuristic
        return min(0.95, (0.25 + 0.12 * min(c, 5)) * (0.4 + 0.6 * global_rep) / (1.0 + age / 96.0))

    def on_access(
        self,
        event: TraceEvent,
        c2c: OrderedDict[int, int],
        cxl: OrderedDict[int, int],
        nvme: OrderedDict[int, int],
        hit_tier: str,
        fabric: FabricProfile,
        current_stall_us: float,
    ) -> list[tuple[int, str]]:
        self.total_accesses += 1
        if event.block_id in self.seen_count:
            self.total_repeats += 1
        self.seen_count[event.block_id] = self.seen_count.get(event.block_id, 0) + 1
        self._track_basic(event)

        # Sequential lookahead from CXL only for depth blocks
        candidates: list[tuple[int, str]] = []
        depth = min(self.lookahead_depth, fabric.optimal_lookahead_depth("cxl"))
        for d in range(1, depth + 1):
            cand = event.block_id + d
            if cand in cxl and cand not in c2c:
                candidates.append((cand, "cxl"))
        return candidates

    def choose_c2c_victim(self, c2c: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        cost = fabric.fetch_time_us("cxl") - fabric.fetch_time_us("c2c")
        return min(
            c2c.keys(),
            key=lambda b: (self._heuristic_reuse_prob(b, step) * cost, self.last_used.get(b, 0)),
        )

    def choose_cxl_victim(self, cxl: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        cost = fabric.fetch_time_us("nvme") - fabric.fetch_time_us("cxl")
        return min(
            cxl.keys(),
            key=lambda b: (self._heuristic_reuse_prob(b, step) * cost, self.last_used.get(b, 0)),
        )

    def should_admit_nvme(self, block_id: int, step: int, fabric: FabricProfile) -> bool:
        if not self.enable_tiergate:
            return True
        thresh = fabric.nvme_admission_threshold()
        return self._heuristic_reuse_prob(block_id, step) >= thresh


class SurvPrefetchCXLPolicy(BasePolicy):
    """Novel `SurvPrefetch-CXL`: online survival hazard + bandwidth-aware C2C/CXL prefetch
    queue with strict 3-stage tail-latency gating.
    """

    def __init__(
        self,
        name: str = "SurvPrefetch-CXL",
        survival_mode: str = "weibull",
        enable_gating: bool = True,
        enable_tiergate: bool = True,
        adversarial_noise: float = 0.0,
        max_queue_depth: int = 2,
        candidate_window: int = 12,
        precision_warmup: int = 10,
        noise_seed: int = 1234,
    ) -> None:
        super().__init__(name)
        self.estimator = OnlineSurvivalEstimator(
            mode=survival_mode,
            default_scale=48.0,
            default_shape=0.72,
            horizon=48.0,
            adversarial_noise=adversarial_noise,
            noise_seed=noise_seed,
        )
        self.enable_gating = enable_gating
        self.enable_tiergate = enable_tiergate
        self.adversarial_noise = adversarial_noise
        self.max_queue_depth = max_queue_depth
        self.candidate_window = candidate_window
        self.precision_warmup = precision_warmup

        # Rolling empirical precision tracker for Gate 3 (circuit breaker)
        self.recent_outcomes: list[int] = []
        self.window_size = 24
        self.throttled_steps = 0
        self.cooldown_remaining = 0

    def record_prefetch_outcome(self, hit: bool) -> None:
        self.recent_outcomes.append(1 if hit else 0)
        if len(self.recent_outcomes) > self.window_size:
            self.recent_outcomes.pop(0)

    def _empirical_precision(self) -> float:
        return self.estimator.estimate_empirical_precision(
            sum(self.recent_outcomes), len(self.recent_outcomes)
        )

    def _eviction_value(self, block_id: int, step: int, horizon: float) -> float:
        """Survival-weighted reuse utility combining hazard CDF with access density."""
        # For eviction, use clean uncorrupted survival estimate when evaluating resident blocks
        p_surv = self.estimator.conditional_reuse_prob(block_id, step, horizon=horizon)
        cnt = self.freq.get(block_id, 1)
        if self.adversarial_noise > 0.0:
            # Under noisy prefetch predictor, evict conservatively using frequency-damped score
            return 0.5 * p_surv + 0.5 * (cnt / (cnt + 3.0))
        return p_surv * (0.65 + 0.35 * min(1.0, cnt / 5.0))

    def on_access(
        self,
        event: TraceEvent,
        c2c: OrderedDict[int, int],
        cxl: OrderedDict[int, int],
        nvme: OrderedDict[int, int],
        hit_tier: str,
        fabric: FabricProfile,
        current_stall_us: float,
    ) -> list[tuple[int, str]]:
        self._track_basic(event)
        self.estimator.observe(event.block_id, event.step)

        p_star_cxl = fabric.prefetch_break_even_prob("cxl", "c2c")

        # Gate 3: Empirical precision circuit breaker under adversarial noise
        if self.enable_gating:
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
                self.throttled_steps += 1
                if self.cooldown_remaining == 0:
                    # Probe recovery after cooldown
                    self.recent_outcomes.clear()
                return []
            if len(self.recent_outcomes) >= self.precision_warmup:
                emp_p = self._empirical_precision()
                if emp_p < p_star_cxl * 0.90:
                    self.cooldown_remaining = 32
                    self.throttled_steps += 1
                    return []

        # Gate 2: Strict tail-latency slack budget over CXL 3.1 (128 GB/s)
        if self.enable_gating:
            slack_blocks = fabric.slack_prefetch_budget_blocks("cxl", current_stall_us)
            budget = min(self.max_queue_depth, slack_blocks)
            if budget <= 0:
                self.throttled_steps += 1
                return []
        else:
            budget = self.max_queue_depth

        # Score candidate blocks resident in CXL:
        # 1) nearby sequential prefix blocks (id + 1 .. id + 4)
        # 2) most-recently-seen CXL candidates (bounded window for O(1) overhead)
        seen: set[int] = set()
        pool: list[int] = []
        for d in range(1, 5):
            bid = event.block_id + d
            if bid in cxl and bid not in c2c and bid not in seen:
                seen.add(bid)
                pool.append(bid)
        if cxl:
            checked = 0
            for bid in reversed(cxl):
                if bid not in c2c and bid not in seen:
                    seen.add(bid)
                    pool.append(bid)
                    checked += 1
                    if checked >= self.candidate_window:
                        break

        scored: list[tuple[float, int, str]] = []
        for bid in pool:
            p_reuse = self.estimator.conditional_reuse_prob(bid, event.step, horizon=24.0)
            if not self.enable_gating or p_reuse >= p_star_cxl:
                scored.append((p_reuse, bid, "cxl"))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(bid, tier) for _, bid, tier in scored[:budget]]

    def choose_c2c_victim(self, c2c: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        delta_cost = fabric.fetch_time_us("cxl") - fabric.fetch_time_us("c2c")
        return min(
            c2c.keys(),
            key=lambda b: (
                self._eviction_value(b, step, horizon=48.0) * delta_cost,
                self.last_used.get(b, 0),
            ),
        )

    def choose_cxl_victim(self, cxl: OrderedDict[int, int], step: int, fabric: FabricProfile) -> int:
        delta_cost = fabric.fetch_time_us("nvme") - fabric.fetch_time_us("cxl")
        return min(
            cxl.keys(),
            key=lambda b: (
                self._eviction_value(b, step, horizon=128.0) * delta_cost,
                self.last_used.get(b, 0),
            ),
        )

    def should_admit_nvme(self, block_id: int, step: int, fabric: FabricProfile) -> bool:
        if not self.enable_tiergate:
            return True
        p_nvme = fabric.nvme_admission_threshold()
        p_est = self.estimator.conditional_reuse_prob(block_id, step, horizon=96.0)
        return p_est >= p_nvme


class StaticDepthPrefetchPolicy(BasePolicy):
    """Graveyard baseline: aggressive fixed-depth prefetching ignoring CXL queue slack."""

    def __init__(self, depth: int = 8) -> None:
        super().__init__(f"StaticDepth-Prefetch(d={depth})")
        self.depth = depth

    def on_access(
        self,
        event: TraceEvent,
        c2c: OrderedDict[int, int],
        cxl: OrderedDict[int, int],
        nvme: OrderedDict[int, int],
        hit_tier: str,
        fabric: FabricProfile,
        current_stall_us: float,
    ) -> list[tuple[int, str]]:
        self._track_basic(event)
        cands: list[tuple[int, str]] = []
        for d in range(1, self.depth + 1):
            bid = event.block_id + d
            if bid in cxl and bid not in c2c:
                cands.append((bid, "cxl"))
        if len(cands) < self.depth and cxl:
            for bid in reversed(cxl):
                if bid not in c2c and (bid, "cxl") not in cands:
                    cands.append((bid, "cxl"))
                    if len(cands) >= self.depth:
                        break
        return cands
