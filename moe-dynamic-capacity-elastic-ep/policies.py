"""MoE Expert-Parallel load shedding and live replica migration policies."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from cluster_model import ClusterConfig


@dataclass
class StepOutcome:
    """Per-step accounting returned by a policy."""

    step_idx: int
    routed_primary: int
    routed_shadow: int
    routed_dense_fallback: int
    dropped: int
    max_gpu_routed: int
    max_gpu_fallback: int
    gpu_imbalance: float  # max_gpu_routed / mean_tokens_per_gpu
    active_shadow_slots_max_gpu: int
    migrations_this_step: int
    thrashing_events_this_step: int
    migration_overhead_ms: float
    padded_capacity_factor: float | None = None


class BaseEPPolicy:
    """Abstract base class for MoE EP load-balancing / load-shedding policies."""

    name: str = "base"

    def __init__(self, cfg: ClusterConfig) -> None:
        self.cfg = cfg
        self.primary_gpu = np.array(
            [e // cfg.primary_experts_per_gpu for e in range(cfg.num_experts)],
            dtype=np.int64,
        )

    def reset(self) -> None:
        pass

    def step(self, step_idx: int, expert_loads: np.ndarray) -> StepOutcome:
        raise NotImplementedError


class StaticC1DropPolicy(BaseEPPolicy):
    """Baseline 1: Static C=1.0 hard capacity factor with token dropping."""

    name = "static_c1_drop"

    def __init__(self, cfg: ClusterConfig, capacity_factor: float = 1.0) -> None:
        super().__init__(cfg)
        self.capacity_factor = capacity_factor

    def step(self, step_idx: int, expert_loads: np.ndarray) -> StepOutcome:
        cap = max(1, int(round(self.capacity_factor * self.cfg.mean_tokens_per_expert)))
        routed_per_expert = np.minimum(expert_loads, cap)
        dropped_per_expert = expert_loads - routed_per_expert

        gpu_routed = np.bincount(
            self.primary_gpu, weights=routed_per_expert, minlength=self.cfg.num_gpus
        ).astype(np.int64)

        max_gpu = int(gpu_routed.max())
        return StepOutcome(
            step_idx=step_idx,
            routed_primary=int(routed_per_expert.sum()),
            routed_shadow=0,
            routed_dense_fallback=0,
            dropped=int(dropped_per_expert.sum()),
            max_gpu_routed=max_gpu,
            max_gpu_fallback=0,
            gpu_imbalance=max_gpu / self.cfg.mean_tokens_per_gpu,
            active_shadow_slots_max_gpu=0,
            migrations_this_step=0,
            thrashing_events_this_step=0,
            migration_overhead_ms=0.0,
            padded_capacity_factor=None,
        )


class OverprovC2PadPolicy(BaseEPPolicy):
    """Baseline 2: Over-provisioned C=2.0 statically padded dispatch."""

    name = "overprov_c2_pad"

    def __init__(self, cfg: ClusterConfig, capacity_factor: float = 2.0) -> None:
        super().__init__(cfg)
        self.capacity_factor = capacity_factor

    def step(self, step_idx: int, expert_loads: np.ndarray) -> StepOutcome:
        cap = max(1, int(round(self.capacity_factor * self.cfg.mean_tokens_per_expert)))
        routed_per_expert = np.minimum(expert_loads, cap)
        dropped_per_expert = expert_loads - routed_per_expert

        gpu_routed = np.bincount(
            self.primary_gpu, weights=routed_per_expert, minlength=self.cfg.num_gpus
        ).astype(np.int64)

        max_gpu = int(gpu_routed.max())
        return StepOutcome(
            step_idx=step_idx,
            routed_primary=int(routed_per_expert.sum()),
            routed_shadow=0,
            routed_dense_fallback=0,
            dropped=int(dropped_per_expert.sum()),
            max_gpu_routed=max_gpu,
            max_gpu_fallback=0,
            gpu_imbalance=max_gpu / self.cfg.mean_tokens_per_gpu,
            active_shadow_slots_max_gpu=0,
            migrations_this_step=0,
            thrashing_events_this_step=0,
            migration_overhead_ms=0.0,
            padded_capacity_factor=self.capacity_factor,
        )


class StaticEPLBPolicy(BaseEPPolicy):
    """Baseline 3: Periodic offline EPLB (D'Hondt replica allocation + LPT placement)."""

    name = "static_eplb"

    def __init__(self, cfg: ClusterConfig, rebalance_interval: int = 25) -> None:
        super().__init__(cfg)
        self.rebalance_interval = rebalance_interval
        self.reset()

    def reset(self) -> None:
        self.shadow_gpus: list[list[int]] = [[] for _ in range(self.cfg.num_experts)]
        self.gpu_shadow_count = np.zeros(self.cfg.num_gpus, dtype=np.int64)
        self.window_loads = np.zeros(self.cfg.num_experts, dtype=np.float64)
        self.window_steps = 0

    def _rebalance_offline(self) -> int:
        """D'Hondt greedy replica allocation respecting max_shadow_slots_per_gpu."""
        avg_loads = self.window_loads / max(1, self.window_steps)
        G = self.cfg.num_gpus
        E = self.cfg.num_experts
        S_max = self.cfg.max_shadow_slots_per_gpu

        replicas = np.ones(E, dtype=np.int64)
        total_budget = G * S_max
        for _ in range(total_budget):
            scores = avg_loads / replicas
            best_e = int(np.argmax(scores))
            if scores[best_e] <= self.cfg.mean_tokens_per_expert * 1.05:
                break
            if replicas[best_e] >= G:
                break
            replicas[best_e] += 1

        new_shadows: list[list[int]] = [[] for _ in range(E)]
        gpu_shadow_cnt = np.zeros(G, dtype=np.int64)
        gpu_est_load = np.zeros(G, dtype=np.float64)
        for e in range(E):
            gpu_est_load[self.primary_gpu[e]] += avg_loads[e] / replicas[e]

        order = np.argsort(-avg_loads)
        migrations = 0
        for e in order:
            extra = int(replicas[e]) - 1
            if extra <= 0:
                continue
            per_rep = avg_loads[e] / replicas[e]
            used_gpus = {int(self.primary_gpu[e])}
            for _ in range(extra):
                best_g = -1
                best_load = float("inf")
                for g in range(G):
                    if g in used_gpus or gpu_shadow_cnt[g] >= S_max:
                        continue
                    if gpu_est_load[g] < best_load:
                        best_load = gpu_est_load[g]
                        best_g = g
                if best_g < 0:
                    break
                new_shadows[e].append(best_g)
                used_gpus.add(best_g)
                gpu_shadow_cnt[best_g] += 1
                gpu_est_load[best_g] += per_rep
                migrations += 1

        self.shadow_gpus = new_shadows
        self.gpu_shadow_count = gpu_shadow_cnt
        self.window_loads[:] = 0.0
        self.window_steps = 0
        return migrations

    def step(self, step_idx: int, expert_loads: np.ndarray) -> StepOutcome:
        migrations = 0
        overhead_ms = 0.0
        if step_idx > 0 and step_idx % self.rebalance_interval == 0 and self.window_steps > 0:
            migrations = self._rebalance_offline()
            if migrations > 0:
                overhead_ms = self.cfg.offline_eplb_pause_ms

        self.window_loads += expert_loads
        self.window_steps += 1

        gpu_routed = np.zeros(self.cfg.num_gpus, dtype=np.int64)
        routed_primary = 0
        routed_shadow = 0
        for e in range(self.cfg.num_experts):
            L = int(expert_loads[e])
            shadows = self.shadow_gpus[e]
            r = 1 + len(shadows)
            base = L // r
            rem = L % r
            p_tok = base + (1 if rem > 0 else 0)
            gpu_routed[self.primary_gpu[e]] += p_tok
            routed_primary += p_tok
            for idx, g in enumerate(shadows):
                s_tok = base + (1 if (idx + 1) < rem else 0)
                gpu_routed[g] += s_tok
                routed_shadow += s_tok

        max_gpu = int(gpu_routed.max())
        return StepOutcome(
            step_idx=step_idx,
            routed_primary=routed_primary,
            routed_shadow=routed_shadow,
            routed_dense_fallback=0,
            dropped=0,
            max_gpu_routed=max_gpu,
            max_gpu_fallback=0,
            gpu_imbalance=max_gpu / self.cfg.mean_tokens_per_gpu,
            active_shadow_slots_max_gpu=int(self.gpu_shadow_count.max()),
            migrations_this_step=migrations,
            thrashing_events_this_step=0,
            migration_overhead_ms=overhead_ms,
            padded_capacity_factor=None,
        )


@dataclass
class _PrewarmTask:
    expert_id: int
    target_gpu: int
    remaining_steps: int


class ElasticEPShadowMigPolicy(BaseEPPolicy):
    """Novel ElasticEP-ShadowMig:
    1. Lightweight shadow replica pre-warming over background RDMA within bounded HBM slots.
    2. Hysteresis-gated live slot migration (dual-threshold deadband + dwell + cooldown + break-even gate).
    3. Dynamic token-cap overflow queue to local dense fallback (exact zero-drop conservation).
    """

    name = "elastic_ep_shadowmig"

    def __init__(
        self,
        cfg: ClusterConfig,
        trigger_high: float = 1.35,
        trigger_low: float = 0.85,
        dwell_steps: int = 2,
        cooldown_steps: int = 4,
        dynamic_cap_factor: float = 1.35,
        ema_alpha: float = 0.55,
        max_shadow_slots_per_gpu: int | None = -1,
        prewarm_steps: int | None = None,
        use_amortization_gate: bool = True,
        use_dense_fallback: bool = True,
        max_new_prewarms_per_step: int = 32,
        name_override: str | None = None,
    ) -> None:
        super().__init__(cfg)
        self.trigger_high = trigger_high
        self.trigger_low = trigger_low
        self.dwell_steps = dwell_steps
        self.cooldown_steps = cooldown_steps
        self.dynamic_cap_factor = dynamic_cap_factor
        self.ema_alpha = ema_alpha
        if max_shadow_slots_per_gpu == -1:
            self.max_shadow_slots_per_gpu: int | None = cfg.max_shadow_slots_per_gpu
        else:
            self.max_shadow_slots_per_gpu = max_shadow_slots_per_gpu
        self.prewarm_steps = cfg.prewarm_steps if prewarm_steps is None else prewarm_steps
        self.use_amortization_gate = use_amortization_gate
        self.use_dense_fallback = use_dense_fallback
        self.max_new_prewarms_per_step = max_new_prewarms_per_step
        if name_override is not None:
            self.name = name_override
        self.reset()

    def reset(self) -> None:
        E = self.cfg.num_experts
        G = self.cfg.num_gpus
        self.ema_load = np.full(E, self.cfg.mean_tokens_per_expert, dtype=np.float64)
        self.hot_streak = np.zeros(E, dtype=np.int64)
        self.cooldown = np.zeros(E, dtype=np.int64)
        self.last_change_step = np.full(E, -100, dtype=np.int64)
        self.last_action = np.zeros(E, dtype=np.int64)  # +1 = activate, -1 = evict
        self.shadow_gpus: list[list[int]] = [[] for _ in range(E)]
        self.shadow_activate_step: dict[tuple[int, int], int] = {}
        self.gpu_shadow_experts: list[list[int]] = [[] for _ in range(G)]
        self.prewarm_tasks: list[_PrewarmTask] = []

    def _record_action(self, expert_id: int, action: int, step_idx: int) -> int:
        """Record activate (+1) or evict (-1); count direction reversal within 3 steps as thrashing."""
        thrash = 0
        if self.last_action[expert_id] == -action and (step_idx - self.last_change_step[expert_id]) <= 3:
            thrash = 1
        self.last_action[expert_id] = action
        self.last_change_step[expert_id] = step_idx
        return thrash

    def _evict_cold_shadow_on_gpu(self, gpu_id: int, step_idx: int) -> tuple[bool, int]:
        """Try to evict a cold shadow replica on `gpu_id` respecting hysteresis & dwell."""
        mean_exp = self.cfg.mean_tokens_per_expert
        best_e = -1
        best_score = float("inf")
        for e in self.gpu_shadow_experts[gpu_id]:
            r = 1 + len(self.shadow_gpus[e])
            per_rep = self.ema_load[e] / r
            age = step_idx - self.shadow_activate_step.get((e, gpu_id), -100)
            if per_rep < self.trigger_low * mean_exp and age >= self.dwell_steps:
                if per_rep < best_score:
                    best_score = per_rep
                    best_e = e
        if best_e < 0:
            return False, 0
        thrash = self._record_action(best_e, -1, step_idx)
        self.shadow_gpus[best_e].remove(gpu_id)
        self.gpu_shadow_experts[gpu_id].remove(best_e)
        self.shadow_activate_step.pop((best_e, gpu_id), None)
        self.cooldown[best_e] = self.cooldown_steps
        return True, thrash

    def _select_target_gpu(self, expert_id: int, gpu_est_load: np.ndarray, step_idx: int) -> tuple[int, int]:
        """Select least-loaded GPU eligible for a new shadow replica of `expert_id`."""
        G = self.cfg.num_gpus
        hosted = {int(self.primary_gpu[expert_id]), *self.shadow_gpus[expert_id]}
        for task in self.prewarm_tasks:
            if task.expert_id == expert_id:
                hosted.add(task.target_gpu)

        pending_per_gpu = np.zeros(G, dtype=np.int64)
        for task in self.prewarm_tasks:
            pending_per_gpu[task.target_gpu] += 1

        order = np.argsort(gpu_est_load)
        for g in order:
            g_int = int(g)
            if g_int in hosted:
                continue
            used = len(self.gpu_shadow_experts[g_int]) + int(pending_per_gpu[g_int])
            if self.max_shadow_slots_per_gpu is None or used < self.max_shadow_slots_per_gpu:
                return g_int, 0

        for g in order:
            g_int = int(g)
            if g_int in hosted:
                continue
            evicted, thrash = self._evict_cold_shadow_on_gpu(g_int, step_idx)
            if evicted:
                return g_int, thrash
        return -1, 0

    def step(self, step_idx: int, expert_loads: np.ndarray) -> StepOutcome:
        E = self.cfg.num_experts
        G = self.cfg.num_gpus
        mean_exp = self.cfg.mean_tokens_per_expert

        # 1. Advance background shadow pre-warming tasks
        migrations = 0
        thrashing = 0
        overhead_ms = 0.0
        still_warming: list[_PrewarmTask] = []
        for task in self.prewarm_tasks:
            task.remaining_steps -= 1
            if task.remaining_steps <= 0:
                if task.target_gpu not in self.shadow_gpus[task.expert_id]:
                    self.shadow_gpus[task.expert_id].append(task.target_gpu)
                    self.gpu_shadow_experts[task.target_gpu].append(task.expert_id)
                    self.shadow_activate_step[(task.expert_id, task.target_gpu)] = step_idx
                    thrashing += self._record_action(task.expert_id, +1, step_idx)
                    migrations += 1
                    overhead_ms += self.cfg.shadow_activate_ms / max(1, min(4, migrations))
            else:
                still_warming.append(task)
        self.prewarm_tasks = still_warming

        # 2. Update EMA loads and cooldowns
        self.ema_load = self.ema_alpha * expert_loads + (1.0 - self.ema_alpha) * self.ema_load
        self.cooldown = np.maximum(0, self.cooldown - 1)

        # 3. Hysteresis-gated cold shadow eviction
        for e in range(E):
            if not self.shadow_gpus[e]:
                continue
            r = 1 + len(self.shadow_gpus[e])
            per_rep = self.ema_load[e] / r
            if per_rep < self.trigger_low * mean_exp:
                g_evict = self.shadow_gpus[e][-1]
                age = step_idx - self.shadow_activate_step.get((e, g_evict), -100)
                if age >= max(1, self.dwell_steps):
                    thrashing += self._record_action(e, -1, step_idx)
                    self.shadow_gpus[e].pop()
                    self.gpu_shadow_experts[g_evict].remove(e)
                    self.shadow_activate_step.pop((e, g_evict), None)
                    self.cooldown[e] = self.cooldown_steps

        # 4. Estimate current per-GPU load for target selection
        gpu_est = np.zeros(G, dtype=np.float64)
        for e in range(E):
            r = 1 + len(self.shadow_gpus[e])
            share = self.ema_load[e] / r
            gpu_est[self.primary_gpu[e]] += share
            for g in self.shadow_gpus[e]:
                gpu_est[g] += share

        # 5. Detect sustained hot experts using instantaneous dwell confirmation
        pending_by_expert = np.zeros(E, dtype=np.int64)
        for task in self.prewarm_tasks:
            pending_by_expert[task.expert_id] += 1

        effective_r = np.array(
            [1 + len(self.shadow_gpus[e]) + pending_by_expert[e] for e in range(E)],
            dtype=np.float64,
        )
        per_rep_inst = expert_loads / effective_r
        per_rep_ema = self.ema_load / effective_r

        for e in range(E):
            if per_rep_inst[e] > self.trigger_high * mean_exp:
                self.hot_streak[e] += 1
            else:
                self.hot_streak[e] = 0

        hot_order = np.argsort(-per_rep_ema)
        new_prewarms = 0
        for e in hot_order:
            e_int = int(e)
            if new_prewarms >= self.max_new_prewarms_per_step:
                break
            if per_rep_ema[e_int] <= self.trigger_high * mean_exp:
                break
            if self.hot_streak[e_int] < self.dwell_steps:
                continue
            if self.cooldown[e_int] > 0:
                continue

            target_r = min(G, max(2, int(math.ceil(self.ema_load[e_int] / (self.trigger_high * mean_exp)))))
            cur_r = int(effective_r[e_int])
            need = target_r - cur_r
            if self.max_shadow_slots_per_gpu is not None:
                need = min(need, 2)

            for _ in range(max(0, need)):
                if new_prewarms >= self.max_new_prewarms_per_step:
                    break
                if self.use_amortization_gate:
                    est_saving_ratio = (per_rep_ema[e_int] - self.ema_load[e_int] / (cur_r + 1)) / mean_exp
                    if est_saving_ratio < 0.20:
                        break

                target_g, ev_thrash = self._select_target_gpu(e_int, gpu_est, step_idx)
                thrashing += ev_thrash
                if target_g < 0:
                    break

                if self.prewarm_steps <= 0:
                    self.shadow_gpus[e_int].append(target_g)
                    self.gpu_shadow_experts[target_g].append(e_int)
                    self.shadow_activate_step[(e_int, target_g)] = step_idx
                    thrashing += self._record_action(e_int, +1, step_idx)
                    migrations += 1
                    overhead_ms += self.cfg.sync_migrate_penalty_ms
                else:
                    self.prewarm_tasks.append(
                        _PrewarmTask(expert_id=e_int, target_gpu=target_g, remaining_steps=self.prewarm_steps)
                    )
                cur_r += 1
                gpu_est[target_g] += self.ema_load[e_int] / cur_r
                new_prewarms += 1

        # 6. Route tokens across primary + active shadow replicas with exact ceiling balance
        gpu_primary = np.zeros(G, dtype=np.int64)
        gpu_shadow = np.zeros(G, dtype=np.int64)
        for e in range(E):
            L = int(expert_loads[e])
            shadows = self.shadow_gpus[e]
            r = 1 + len(shadows)
            base = L // r
            rem = L % r
            p_tok = base + (1 if rem > 0 else 0)
            gpu_primary[self.primary_gpu[e]] += p_tok
            for idx, g in enumerate(shadows):
                s_tok = base + (1 if (idx + 1) < rem else 0)
                gpu_shadow[g] += s_tok

        # 7. Dynamic token-cap overflow queue to local dense fallback (exact zero-drop conservation)
        gpu_total = gpu_primary + gpu_shadow
        if self.use_dense_fallback:
            gpu_cap = max(1, int(round(self.dynamic_cap_factor * self.cfg.mean_tokens_per_gpu)))
            gpu_overflow = np.maximum(0, gpu_total - gpu_cap)
            shadow_trim = np.minimum(gpu_shadow, gpu_overflow)
            rem_overflow = gpu_overflow - shadow_trim
            primary_trim = np.minimum(gpu_primary, rem_overflow)

            gpu_shadow_kept = gpu_shadow - shadow_trim
            gpu_primary_kept = gpu_primary - primary_trim
            gpu_routed = gpu_primary_kept + gpu_shadow_kept
            gpu_fallback = shadow_trim + primary_trim
        else:
            gpu_primary_kept = gpu_primary
            gpu_shadow_kept = gpu_shadow
            gpu_routed = gpu_total
            gpu_fallback = np.zeros(G, dtype=np.int64)

        max_gpu_routed = int(gpu_routed.max())
        max_gpu_fallback = int(gpu_fallback.max())
        max_shadow_slots = max((len(s) for s in self.gpu_shadow_experts), default=0)

        return StepOutcome(
            step_idx=step_idx,
            routed_primary=int(gpu_primary_kept.sum()),
            routed_shadow=int(gpu_shadow_kept.sum()),
            routed_dense_fallback=int(gpu_fallback.sum()),
            dropped=0,
            max_gpu_routed=max_gpu_routed,
            max_gpu_fallback=max_gpu_fallback,
            gpu_imbalance=max_gpu_routed / self.cfg.mean_tokens_per_gpu,
            active_shadow_slots_max_gpu=max_shadow_slots,
            migrations_this_step=migrations,
            thrashing_events_this_step=thrashing,
            migration_overhead_ms=overhead_ms,
            padded_capacity_factor=None,
        )


def make_zero_hysteresis_policy(cfg: ClusterConfig) -> ElasticEPShadowMigPolicy:
    """Graveyard Ablation: Zero-hysteresis, zero-cooldown, un-prewarmed migration (thrashes)."""
    return ElasticEPShadowMigPolicy(
        cfg=cfg,
        trigger_high=1.05,
        trigger_low=1.04,
        dwell_steps=1,
        cooldown_steps=0,
        dynamic_cap_factor=1.35,
        ema_alpha=0.95,
        max_shadow_slots_per_gpu=cfg.max_shadow_slots_per_gpu,
        prewarm_steps=0,
        use_amortization_gate=False,
        use_dense_fallback=True,
        max_new_prewarms_per_step=16,
        name_override="zero_hysteresis_mig",
    )


def make_unbounded_replica_policy(cfg: ClusterConfig) -> ElasticEPShadowMigPolicy:
    """Graveyard Ablation: Unbounded shadow replication targeting 1.05x imbalance (HBM OOM)."""
    return ElasticEPShadowMigPolicy(
        cfg=cfg,
        trigger_high=1.05,
        trigger_low=0.10,
        dwell_steps=1,
        cooldown_steps=0,
        dynamic_cap_factor=10.0,
        ema_alpha=0.80,
        max_shadow_slots_per_gpu=None,  # Unbounded HBM!
        prewarm_steps=1,
        use_amortization_gate=False,
        use_dense_fallback=False,
        max_new_prewarms_per_step=256,
        name_override="unbounded_replica_mig",
    )
