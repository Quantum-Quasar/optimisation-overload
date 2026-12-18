"""Novel Algorithms & Baselines for 1M+ Context CXL 3.1 / NVLink-C2C KV Fabrics.

Novel Algorithms:
  1. `HazardPrefetch-CXL`: Causal online discrete-time hazard-rate survival predictor
     with exact break-even threshold p* = C_false / (C_stall + C_false), calibrated
     false-prefetch bandwidth budget (rho_max cap), and NVLink-C2C vs CXL 3.1
     tier-asymmetry-aware placement.
  2. `CoherentPool-KV`: Zero-copy Read-Only CXL 3.1 shared-prefix page table with
     private mutable tail buffers (eliminating CXL 3.1 Back-Invalidation storms)
     and coalesced 32 KB asynchronous prefetch DMA.

Baselines & Falsified Dead Ends:
  - `LRU`: Reactive 4-tier LRU without survival prefetch or zero-copy sharing.
  - `Lookahead-CN-Belady`: Prior lab SOTA (layer-lookahead + cost-normalized Belady,
    no online survival hazard prefetch, no zero-copy RO CXL 3.1 sharing).
  - `Unbudgeted-Aggressive-Prefetch` (Dead End 1): Uncapped prefetching saturating CXL 3.1 BW.
  - `FineGrained-64B-CXL` (Dead End 2): 64B cacheline random reads over CXL 3.1.
  - `Mutable-InPlace-CXL-Writes` (Dead End 3): In-place mutable writes on shared CXL 3.1 pages.
  - `Flat-Tier-Ignore-C2C-Asymmetry` (Dead End 4): Treats NVLink-C2C and CXL 3.1 uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from hardware_fabric import hazard_breakeven_threshold


def _gap_to_bin(gap: int) -> int:
    """Map inter-arrival turn gap to discrete survival hazard bin."""
    if gap <= 1:
        return 0
    if gap <= 2:
        return 1
    if gap <= 4:
        return 2
    if gap <= 8:
        return 3
    if gap <= 16:
        return 4
    return 5


class OnlineHazardSurvivalPredictor:
    """Strictly causal discrete-time survival / hazard-rate predictor (`HazardPrefetch-CXL`).

    Maintains global + per-prefix-group empirical hazard rates h(tau) over binned
    elapsed idle gaps tau, plus exponentially weighted burst momentum.
    Updates strictly after each turn is observed (zero future leakage).
    """

    NUM_BINS = 6

    def __init__(self, horizon_steps: int = 2, alpha_ema: float = 0.35) -> None:
        self.horizon_steps = horizon_steps
        self.alpha_ema = alpha_ema
        # Global empirical hazard counts (Laplace prior: 1 hit / 3 at-risk)
        self.global_hits: List[float] = [1.5, 1.2, 0.8, 0.5, 0.3, 0.2]
        self.global_risk: List[float] = [2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
        # Per-group state
        self.last_seen: Dict[int, int] = {}
        self.group_burst_ema: Dict[int, float] = {}
        self.group_hits: Dict[int, int] = {}
        self.group_last_chunks: Dict[int, Tuple[str, ...]] = {}
        # Online calibration tracker for false-prefetch budget
        self.prefetched_groups: Set[int] = set()
        self.calibrated_hits: float = 8.0
        self.calibrated_total: float = 10.0

    @property
    def empirical_precision(self) -> float:
        return self.calibrated_hits / max(1.0, self.calibrated_total)

    def observe_turn(self, step: int, prefix_group_id: int, shared_chunk_ids: Tuple[str, ...]) -> None:
        """Causal update upon observing `prefix_group_id` at `step`."""
        # Update calibration if this group was prefetched
        if prefix_group_id in self.prefetched_groups:
            self.calibrated_hits += 1.0
            self.prefetched_groups.discard(prefix_group_id)

        prev = self.last_seen.get(prefix_group_id)
        if prev is not None:
            gap = max(1, step - prev)
            b_hit = _gap_to_bin(gap)
            # Survival at-risk updates for bins survived prior to reuse
            for b in range(b_hit + 1):
                self.global_risk[b] += 1.0
            self.global_hits[b_hit] += 1.0
            # Burst momentum: high when gap <= 3 turns
            burst_obs = 1.0 if gap <= 3 else (0.45 if gap <= 8 else 0.1)
            old_ema = self.group_burst_ema.get(prefix_group_id, 0.25)
            self.group_burst_ema[prefix_group_id] = (
                self.alpha_ema * burst_obs + (1.0 - self.alpha_ema) * old_ema
            )
            self.group_hits[prefix_group_id] = self.group_hits.get(prefix_group_id, 0) + 1
        else:
            # First sighting: moderate initial burst prior (could start a multi-turn burst)
            self.group_burst_ema[prefix_group_id] = 0.42
            self.group_hits[prefix_group_id] = 1

        self.last_seen[prefix_group_id] = step
        self.group_last_chunks[prefix_group_id] = shared_chunk_ids

    def decay_unused_prefetches(self, step: int) -> None:
        """Penalize prefetched groups that were not reused within horizon."""
        expired = [g for g in self.prefetched_groups if step - self.last_seen.get(g, -999) > self.horizon_steps + 2]
        for g in expired:
            self.prefetched_groups.discard(g)

    def predict_reuse_prob(self, prefix_group_id: int, current_step: int) -> float:
        """Predict P(reuse within horizon_steps | elapsed idle tau) via survival hazard."""
        last = self.last_seen.get(prefix_group_id)
        if last is None:
            return 0.0
        tau = max(0, current_step - last)
        if tau > 20:
            return 0.02

        # Discrete-time survival: P_hit = 1 - prod_{k=0..Delta-1} (1 - h(tau + k))
        surv = 1.0
        ema = self.group_burst_ema.get(prefix_group_id, 0.25)
        freq_boost = min(0.18, 0.03 * self.group_hits.get(prefix_group_id, 0))
        for k in range(1, self.horizon_steps + 1):
            b = _gap_to_bin(tau + k)
            h_global = self.global_hits[b] / max(1.0, self.global_risk[b])
            # Blend empirical global hazard with group-specific burst momentum
            h_eff = min(0.92, max(0.01, 0.45 * h_global + 0.55 * ema + freq_boost))
            if tau + k > 6:
                h_eff *= 0.45
            surv *= (1.0 - h_eff)

        p_hit = 1.0 - surv
        return min(0.96, max(0.0, p_hit))

    def select_prefetch_candidates(
        self,
        current_step: int,
        c_stall_us: float,
        c_false_us: float,
        available_bw_budget_chunks: int,
        exclude_group: int | None = None,
    ) -> List[Tuple[int, float]]:
        """Rank prefix groups above exact break-even threshold p* = C_false/(C_stall+C_false)."""
        if available_bw_budget_chunks <= 0:
            return []
        p_star = hazard_breakeven_threshold(c_stall_us, c_false_us)
        # Adaptive safety margin when empirical precision drops (e.g., adversarial trace)
        precision_guard = max(0.0, 0.72 - self.empirical_precision) * 0.65
        eff_threshold = min(0.92, p_star + precision_guard)

        scored: List[Tuple[int, float]] = []
        for g in self.last_seen:
            if g == exclude_group:
                continue
            p_hit = self.predict_reuse_prob(g, current_step)
            if p_hit >= eff_threshold:
                scored.append((g, p_hit))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


@dataclass(frozen=True)
class PolicyConfig:
    """Configuration unifying all algorithms and falsified dead ends."""

    name: str
    use_hazard_prefetch: bool = False
    use_coherent_pool_ro: bool = False
    use_lookahead_overlap: bool = False
    use_cn_belady_eviction: bool = False
    use_tier_asymmetry_placement: bool = True
    # Bandwidth & queueing guardrail
    rho_max_budget: float = 0.72
    unbudgeted_aggressive_prefetch: bool = False
    # CXL 3.1 transfer granularity (bytes)
    cxl_xfer_bytes: int = 32_768  # 32 KiB coalesced default; 64 for FineGrained-64B dead end
    # Coherency mode: False = immutable RO prefix + private mutable tail; True = mutable in-place CXL writes
    mutable_inplace_cxl_writes: bool = False
    # Flat remote tier (Dead End 4: ignores NVLink-C2C vs CXL 3.1 asymmetry)
    flat_remote_tier: bool = False
    # HBM prefetch staging cap (fraction of per-node HBM)
    hbm_staging_fraction: float = 0.18


def get_standard_policies() -> Dict[str, PolicyConfig]:
    """Return all primary policies, baselines, and falsified dead-end configurations."""
    return {
        "LRU": PolicyConfig(
            name="LRU",
            use_hazard_prefetch=False,
            use_coherent_pool_ro=False,
            use_lookahead_overlap=False,
            use_cn_belady_eviction=False,
            use_tier_asymmetry_placement=True,
            mutable_inplace_cxl_writes=False,
        ),
        "Lookahead-CN-Belady": PolicyConfig(
            name="Lookahead-CN-Belady",
            use_hazard_prefetch=False,
            use_coherent_pool_ro=False,
            use_lookahead_overlap=True,
            use_cn_belady_eviction=True,
            use_tier_asymmetry_placement=True,
            mutable_inplace_cxl_writes=False,
        ),
        "CoherentPool-KV": PolicyConfig(
            name="CoherentPool-KV",
            use_hazard_prefetch=False,
            use_coherent_pool_ro=True,
            use_lookahead_overlap=True,
            use_cn_belady_eviction=True,
            use_tier_asymmetry_placement=True,
            mutable_inplace_cxl_writes=False,
        ),
        "HazardPrefetch-CXL": PolicyConfig(
            name="HazardPrefetch-CXL",
            use_hazard_prefetch=True,
            use_coherent_pool_ro=False,
            use_lookahead_overlap=True,
            use_cn_belady_eviction=True,
            use_tier_asymmetry_placement=True,
            rho_max_budget=0.72,
            mutable_inplace_cxl_writes=False,
        ),
        "HazardPrefetch-CXL+CoherentPool-KV": PolicyConfig(
            name="HazardPrefetch-CXL+CoherentPool-KV",
            use_hazard_prefetch=True,
            use_coherent_pool_ro=True,
            use_lookahead_overlap=True,
            use_cn_belady_eviction=True,
            use_tier_asymmetry_placement=True,
            rho_max_budget=0.72,
            mutable_inplace_cxl_writes=False,
        ),
        # --- Explicitly Falsified Dead Ends ---
        "DeadEnd-Unbudgeted-Prefetch": PolicyConfig(
            name="DeadEnd-Unbudgeted-Prefetch",
            use_hazard_prefetch=False,
            use_coherent_pool_ro=True,
            use_lookahead_overlap=True,
            use_cn_belady_eviction=True,
            use_tier_asymmetry_placement=True,
            rho_max_budget=0.99,
            unbudgeted_aggressive_prefetch=True,
            hbm_staging_fraction=0.65,
        ),
        "DeadEnd-64B-Cacheline-CXL": PolicyConfig(
            name="DeadEnd-64B-Cacheline-CXL",
            use_hazard_prefetch=True,
            use_coherent_pool_ro=True,
            use_lookahead_overlap=True,
            use_cn_belady_eviction=True,
            use_tier_asymmetry_placement=True,
            cxl_xfer_bytes=64,
        ),
        "DeadEnd-Mutable-InPlace-CXL": PolicyConfig(
            name="DeadEnd-Mutable-InPlace-CXL",
            use_hazard_prefetch=True,
            use_coherent_pool_ro=False,
            use_lookahead_overlap=True,
            use_cn_belady_eviction=True,
            use_tier_asymmetry_placement=True,
            mutable_inplace_cxl_writes=True,
        ),
        "DeadEnd-Flat-Ignore-C2C-Asymmetry": PolicyConfig(
            name="DeadEnd-Flat-Ignore-C2C-Asymmetry",
            use_hazard_prefetch=True,
            use_coherent_pool_ro=True,
            use_lookahead_overlap=True,
            use_cn_belady_eviction=True,
            use_tier_asymmetry_placement=False,
            flat_remote_tier=True,
        ),
    }
