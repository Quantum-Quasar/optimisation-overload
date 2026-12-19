#!/usr/bin/env python3
"""Simulator for multi-tenant-mig-slice-binpack.

Online 2D vector bin-packing of NVIDIA MIG slices (1g.10gb, 2g.20gb, 3g.40gb,
4g.40gb, 7g.80gb) with exact 7-slice hardware alignment bitmasks across a 16-GPU
cluster (600 dynamic multi-tenant arrivals & departures). Evaluates two novel
algorithms (Alignment-Aware 2D Best-Fit and Bounded Live-Reconfig Defrag)
against three falsified baselines.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# Exact NVIDIA A100/H100 80GB 7-slice MIG profile specifications:
# profile -> (compute_slices, memory_gb, valid_slot_bitmasks)
MIG_PROFILES: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {
    "1g": (1, 10, (0b0000001, 0b0000010, 0b0000100, 0b0001000, 0b0010000, 0b0100000, 0b1000000)),
    "2g": (2, 20, (0b0000011, 0b0001100, 0b0110000)),  # aligned pairs (0,1), (2,3), (4,5)
    "3g": (3, 40, (0b0000111, 0b1110000)),  # aligned triples (0,1,2), (4,5,6)
    "4g": (4, 40, (0b0001111,)),  # aligned left quad (0,1,2,3)
    "7g": (7, 80, (0b1111111,)),  # full GPU (0..6)
}

GPU_MAX_SLICES = 7
GPU_MAX_MEM_GB = 80


@dataclass(frozen=True)
class MIGClusterConfig:
    num_gpus: int = 16
    num_requests: int = 600
    max_reconfig_moves: int = 2
    seed: int = 42


@dataclass(frozen=True)
class TenantRequest:
    req_id: int
    arrival_t: float
    duration_t: float
    profile: str
    slices: int
    mem_gb: int
    migratable: bool


@dataclass
class ActiveTenant:
    req: TenantRequest
    gpu_id: int
    mask: int


@dataclass(frozen=True)
class MIGMetrics:
    name: str
    total_requests: int
    admitted: int
    rejected: int
    rejection_rate_pct: float
    large_requests: int
    large_rejected: int
    large_rejection_rate_pct: float
    mean_utilization_pct: float
    mean_fragmentation_pct: float  # % of idle slices stranded (cannot host 3g/4g)
    total_migrations: int
    migration_rate_pct: float


def generate_mig_workload(cfg: MIGClusterConfig) -> List[TenantRequest]:
    rng = np.random.default_rng(cfg.seed)
    profiles = ["1g", "2g", "3g", "4g", "7g"]
    reqs: List[TenantRequest] = []
    t_now = 0.0
    for rid in range(cfg.num_requests):
        t_now += float(rng.exponential(scale=1.15))
        phase = (rid // 150) % 4
        if phase == 0:
            probs = [0.46, 0.24, 0.14, 0.10, 0.06]
        elif phase == 1:
            probs = [0.22, 0.20, 0.22, 0.20, 0.16]
        elif phase == 2:
            probs = [0.40, 0.28, 0.14, 0.12, 0.06]
        else:
            probs = [0.18, 0.18, 0.24, 0.22, 0.18]
        prof = str(rng.choice(profiles, p=probs))
        sl, mem, _ = MIG_PROFILES[prof]
        dur = float(rng.uniform(22.0, 58.0))
        migratable = prof in ("1g", "2g")
        reqs.append(
            TenantRequest(
                req_id=rid,
                arrival_t=t_now,
                duration_t=dur,
                profile=prof,
                slices=sl,
                mem_gb=mem,
                migratable=migratable,
            )
        )
    return reqs


def _popcount(x: int) -> int:
    return x.bit_count()


def _gpu_mem_used(tenants: List[ActiveTenant]) -> int:
    return sum(t.req.mem_gb for t in tenants)


def _gpu_mask(tenants: List[ActiveTenant]) -> int:
    m = 0
    for t in tenants:
        m |= t.mask
    return m


def _can_place(tenants: List[ActiveTenant], profile: str, mask: int) -> bool:
    sl, mem, valid_masks = MIG_PROFILES[profile]
    if mask not in valid_masks:
        return False
    if (_gpu_mask(tenants) & mask) != 0:
        return False
    if _gpu_mem_used(tenants) + mem > GPU_MAX_MEM_GB:
        return False
    if _popcount(_gpu_mask(tenants)) + sl > GPU_MAX_SLICES:
        return False
    return True


def _alignment_score(tenants: List[ActiveTenant], profile: str, mask: int) -> Tuple[int, int, int, int]:
    """Lower is better. Consolidates tightly while preserving pristine 7g GPUs and clean 4g quads."""
    cur_mask = _gpu_mask(tenants)
    new_mask = cur_mask | mask
    free_after = GPU_MAX_SLICES - _popcount(new_mask)
    mem_free_after = GPU_MAX_MEM_GB - (_gpu_mem_used(tenants) + MIG_PROFILES[profile][1])

    # 1. Never open a pristine 7g GPU for small slices if any partial GPU fits
    opens_empty_penalty = 1 if (cur_mask == 0 and profile in ("1g", "2g", "3g")) else 0

    # 2. Avoid poisoning a clean 4g left quad (0..3) when placing 1g/2g/3g
    clean_4g_before = (cur_mask & 0b0001111) == 0
    poisons_4g = 1 if (clean_4g_before and profile in ("1g", "2g", "3g") and (mask & 0b0001111) != 0) else 0

    # 3. 2D vector best-fit tightness (consolidates onto most-full GPUs first)
    residual_2d = free_after * 10 + mem_free_after // 10

    # 4. Tie-breaker: prefer hardware orphan slot 6 for 1g, right-aligned (4,5) for 2g, right triple for 3g
    slot_pref = 0
    if profile == "1g":
        slot_pref = 0 if mask == 0b1000000 else (1 if (mask & 0b0110000) != 0 else 2)
    elif profile == "2g":
        slot_pref = 0 if mask == 0b0110000 else 1
    elif profile == "3g":
        slot_pref = 0 if mask == 0b1110000 else 1

    return (opens_empty_penalty, poisons_4g, residual_2d, slot_pref)


def _find_bestfit_placement(
    cluster: List[List[ActiveTenant]],
    profile: str,
    exclude_gpu: int = -1,
) -> Optional[Tuple[int, int]]:
    best_key: Optional[Tuple[int, int, int, int]] = None
    best_choice: Optional[Tuple[int, int]] = None
    _, _, valid_masks = MIG_PROFILES[profile]
    for gid, tenants in enumerate(cluster):
        if gid == exclude_gpu:
            continue
        for mask in valid_masks:
            if _can_place(tenants, profile, mask):
                key = _alignment_score(tenants, profile, mask)
                if best_key is None or key < best_key:
                    best_key = key
                    best_choice = (gid, mask)
    return best_choice


def _try_live_reconfig(
    cluster: List[List[ActiveTenant]],
    profile: str,
    max_moves: int,
) -> Optional[Tuple[int, int, List[Tuple[ActiveTenant, int, int]]]]:
    """Find minimum-move (<= max_moves) surgical migration of 1g/2g tenants to carve an aligned slot."""
    _, mem_req, valid_masks = MIG_PROFILES[profile]
    best_plan = None
    best_cost = max_moves + 1

    for gid, tenants in enumerate(cluster):
        for target_mask in valid_masks:
            blockers = [t for t in tenants if (t.mask & target_mask) != 0]
            if not blockers or len(blockers) > max_moves or len(blockers) >= best_cost:
                continue
            if not all(b.req.migratable for b in blockers):
                continue
            rem_mem = sum(t.req.mem_gb for t in tenants if t not in blockers)
            if rem_mem + mem_req > GPU_MAX_MEM_GB:
                continue

            moves: List[Tuple[ActiveTenant, int, int]] = []
            temp_added: Dict[int, List[ActiveTenant]] = {}
            feasible = True
            for b in blockers:
                chosen = None
                chosen_key = None
                _, _, b_masks = MIG_PROFILES[b.req.profile]
                for ogid in range(len(cluster)):
                    if ogid == gid:
                        continue
                    occ = cluster[ogid] + temp_added.get(ogid, [])
                    for bm in b_masks:
                        if _can_place(occ, b.req.profile, bm):
                            k = _alignment_score(occ, b.req.profile, bm)
                            if chosen_key is None or k < chosen_key:
                                chosen_key = k
                                chosen = (ogid, bm)
                if chosen is None:
                    feasible = False
                    break
                ogid, bm = chosen
                moves.append((b, ogid, bm))
                temp_added.setdefault(ogid, []).append(ActiveTenant(b.req, ogid, bm))

            if feasible:
                best_cost = len(moves)
                best_plan = (gid, target_mask, moves)
                if best_cost == 1:
                    return best_plan
    return best_plan


def _measure_cluster_state(cluster: List[List[ActiveTenant]]) -> Tuple[float, float]:
    """Return (utilization_frac, fragmentation_frac) at current timestamp."""
    total_slices = len(cluster) * GPU_MAX_SLICES
    used_slices = 0
    free_slices = 0
    stranded_free = 0
    for tenants in cluster:
        m = _gpu_mask(tenants)
        u = _popcount(m)
        f = GPU_MAX_SLICES - u
        used_slices += u
        free_slices += f
        # Free slices on a GPU that cannot host a 4g quad (or 7g) count as externally fragmented
        can_4g = (m & 0b0001111) == 0 and _gpu_mem_used(tenants) + 40 <= GPU_MAX_MEM_GB
        if f > 0 and not can_4g:
            stranded_free += f
    util = used_slices / float(total_slices)
    frag = (stranded_free / float(free_slices)) if free_slices > 0 else 0.0
    return util, frag


def run_mig_policy(
    name: str,
    mode: str,
    reqs: List[TenantRequest],
    cfg: MIGClusterConfig,
) -> MIGMetrics:
    """Evaluate one online MIG bin-packing policy.

    Modes:
      - 'align_bestfit': Novel Algo 1 — Hardware alignment-aware 2D vector Best-Fit (0 migrations)
      - 'live_reconfig_defrag': Novel Algo 2 — Algo 1 + bounded-cost (<=2 moves) on-demand live reconfig
      - 'static_partition': Falsified F1 — Fixed pre-partitioned static MIG slots (no dynamic re-slicing)
      - 'naive_spread': Falsified F2 — Default Kubernetes LeastAllocated GPU spread without alignment awareness
      - 'global_repack': Falsified F3 — Stop-the-world full-cluster repack on every departure
    """
    cluster: List[List[ActiveTenant]] = [[] for _ in range(cfg.num_gpus)]
    dep_heap: List[Tuple[float, int, ActiveTenant]] = []

    static_slots: List[Tuple[int, str, int]] = []
    if mode == "static_partition":
        for gid in range(0, 2):
            static_slots.append((gid, "7g", 0b1111111))
        for gid in range(2, 5):
            static_slots.extend([(gid, "4g", 0b0001111), (gid, "3g", 0b1110000)])
        for gid in range(5, 9):
            static_slots.extend([(gid, "3g", 0b0000111), (gid, "2g", 0b0110000), (gid, "1g", 0b1000000)])
        for gid in range(9, 12):
            static_slots.extend(
                [(gid, "2g", 0b0000011), (gid, "2g", 0b0001100), (gid, "2g", 0b0110000), (gid, "1g", 0b1000000)]
            )
        for gid in range(12, 16):
            for bit in range(7):
                static_slots.append((gid, "1g", 1 << bit))

    admitted = 0
    rejected = 0
    large_reqs = 0
    large_rej = 0
    migrations = 0
    util_samples: List[float] = []
    frag_samples: List[float] = []

    for req in reqs:
        departed_any = False
        while dep_heap and dep_heap[0][0] <= req.arrival_t:
            _t_dep, _rid, active = heapq.heappop(dep_heap)
            if active in cluster[active.gpu_id]:
                cluster[active.gpu_id].remove(active)
                departed_any = True

        if mode == "global_repack" and departed_any:
            all_active = [t for g in cluster for t in g]
            all_active.sort(key=lambda t: (-t.req.slices, t.req.req_id))
            new_cluster: List[List[ActiveTenant]] = [[] for _ in range(cfg.num_gpus)]
            for t in all_active:
                pl = _find_bestfit_placement(new_cluster, t.req.profile)
                if pl is not None:
                    ngid, nmask = pl
                    if ngid != t.gpu_id or nmask != t.mask:
                        migrations += 1
                    t.gpu_id = ngid
                    t.mask = nmask
                    new_cluster[ngid].append(t)
                else:
                    new_cluster[t.gpu_id].append(t)
            cluster = new_cluster

        is_large = req.profile in ("3g", "4g", "7g")
        if is_large:
            large_reqs += 1

        placed: Optional[Tuple[int, int]] = None

        if mode == "static_partition":
            for gid, prof, mask in static_slots:
                if prof == req.profile and _can_place(cluster[gid], prof, mask):
                    placed = (gid, mask)
                    break
        elif mode == "naive_spread":
            # Default cluster-scheduler LeastAllocated spread: picks least-utilized GPU, slot 0 first
            _, _, valid_masks = MIG_PROFILES[req.profile]
            gpu_order = sorted(range(cfg.num_gpus), key=lambda g: (_popcount(_gpu_mask(cluster[g])), g))
            for gid in gpu_order:
                for mask in valid_masks:
                    if _can_place(cluster[gid], req.profile, mask):
                        placed = (gid, mask)
                        break
                if placed is not None:
                    break
        elif mode in ("align_bestfit", "global_repack"):
            placed = _find_bestfit_placement(cluster, req.profile)
        elif mode == "live_reconfig_defrag":
            placed = _find_bestfit_placement(cluster, req.profile)
            if placed is None and is_large:
                plan = _try_live_reconfig(cluster, req.profile, cfg.max_reconfig_moves)
                if plan is not None:
                    gid, target_mask, moves = plan
                    for tenant_obj, dest_gid, dest_mask in moves:
                        cluster[tenant_obj.gpu_id].remove(tenant_obj)
                        tenant_obj.gpu_id = dest_gid
                        tenant_obj.mask = dest_mask
                        cluster[dest_gid].append(tenant_obj)
                        migrations += 1
                    placed = (gid, target_mask)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if placed is not None:
            gid, mask = placed
            act = ActiveTenant(req=req, gpu_id=gid, mask=mask)
            cluster[gid].append(act)
            heapq.heappush(dep_heap, (req.arrival_t + req.duration_t, req.req_id, act))
            admitted += 1
        else:
            rejected += 1
            if is_large:
                large_rej += 1

        u, f = _measure_cluster_state(cluster)
        util_samples.append(u)
        frag_samples.append(f)

    rej_pct = 100.0 * rejected / float(len(reqs))
    large_rej_pct = 100.0 * large_rej / float(max(1, large_reqs))
    mig_rate_pct = 100.0 * migrations / float(max(1, admitted))

    return MIGMetrics(
        name=name,
        total_requests=len(reqs),
        admitted=admitted,
        rejected=rejected,
        rejection_rate_pct=rej_pct,
        large_requests=large_reqs,
        large_rejected=large_rej,
        large_rejection_rate_pct=large_rej_pct,
        mean_utilization_pct=100.0 * float(np.mean(util_samples)),
        mean_fragmentation_pct=100.0 * float(np.mean(frag_samples)),
        total_migrations=migrations,
        migration_rate_pct=mig_rate_pct,
    )


def run_full_benchmark(cfg: MIGClusterConfig | None = None) -> Dict[str, MIGMetrics]:
    cfg = cfg or MIGClusterConfig()
    reqs = generate_mig_workload(cfg)
    modes = {
        "algo1": ("Alignment-Aware-2D-BestFit", "align_bestfit"),
        "algo2": ("Live-Reconfig-Defrag-MIG", "live_reconfig_defrag"),
        "f1": ("Static-Uniform-Partition-MIG", "static_partition"),
        "f2": ("Naive-Spread-NoAlign-MIG", "naive_spread"),
        "f3": ("Global-StopTheWorld-Repack", "global_repack"),
    }
    return {k: run_mig_policy(label, mode, reqs, cfg) for k, (label, mode) in modes.items()}


if __name__ == "__main__":
    res = run_full_benchmark()
    for k, m in res.items():
        print(
            f"{k:6s} ({m.name:28s}) | rej={m.rejection_rate_pct:5.2f}% "
            f"large_rej={m.large_rejection_rate_pct:5.2f}% util={m.mean_utilization_pct:5.1f}% "
            f"frag={m.mean_fragmentation_pct:5.1f}% mig={m.total_migrations:4d} ({m.migration_rate_pct:5.1f}%)"
        )
