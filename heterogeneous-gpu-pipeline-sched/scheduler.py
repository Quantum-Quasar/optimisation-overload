"""
Pipeline stage partitioners and schedulers for mixed-generation GPU clusters:
  1. uniform_partition: Uniform layer split (straggler-bound by slowest tier).
  2. homogeneous_fallback: Best single-tier homogeneous subset (wastes other tiers).
  3. greedy_throughput_partition: TFLOPS-proportional split (memory-unaware -> OOM).
  4. hetpipe_dp_partition: Novel exact parametric DP minimizing makespan subject to
     per-tier HBM + inter-stage comm constraints + per-stage selective checkpointing
     + optional optimal contiguous tier-block ordering.
  5. hetpipe_dp_adaptive: Jointly optimizes microbatch split (M, b) + HetPipe-DP.
  6. bruteforce_optimal_partition: Exhaustive reference solver for exact DP parity.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

from hardware import GPUTier, InterconnectConfig, ModelConfig
from simulator import (
    PipelineEvalResult,
    evaluate_pipeline,
    evaluate_stage_latency,
    evaluate_stage_memory,
)

CHECKPOINT_MODES: Tuple[str, ...] = ("none", "selective", "full")


def order_tiers_descending_hbm(tiers: Sequence[GPUTier]) -> List[GPUTier]:
    """
    Place largest-HBM / fastest tiers in early stages (s = 0, ...) and
    smallest-HBM / slowest tiers in late stages (s = P - 1), grouping
    same-generation tiers contiguously to minimize cross-gen IB cuts.
    """
    return sorted(
        tiers,
        key=lambda t: (t.usable_hbm_gb, t.bf16_tflops, t.generation, t.name),
        reverse=True,
    )


def order_tiers_ascending_hbm(tiers: Sequence[GPUTier]) -> List[GPUTier]:
    """
    Reverse HBM ordering: places smallest-HBM tier in early stages (s = 0, ...).
    """
    return sorted(
        tiers,
        key=lambda t: (t.usable_hbm_gb, t.bf16_tflops, t.generation, t.name),
    )


def contiguous_tier_permutations(tiers: Sequence[GPUTier]) -> List[List[GPUTier]]:
    """
    Generate all contiguous tier-block permutations (each GPU tier grouped together
    to minimize cross-generation IB boundary crossings). For <= 3 tiers, there are
    at most 3! = 6 permutations.
    """
    by_tier: Dict[str, List[GPUTier]] = {}
    for t in tiers:
        by_tier.setdefault(t.name, []).append(t)
    names = sorted(by_tier.keys())
    if len(names) > 4:
        return [order_tiers_descending_hbm(tiers), order_tiers_ascending_hbm(tiers)]
    return [
        [t for name in perm for t in by_tier[name]]
        for perm in itertools.permutations(names)
    ]


def uniform_partition(
    tiers: Sequence[GPUTier],
    model: ModelConfig,
    fabric: InterconnectConfig,
    num_microbatches: int,
    microbatch_size: int | None = None,
    checkpoint: str = "none",
    method_name: str = "uniform",
) -> PipelineEvalResult:
    """Split L layers uniformly across all P stages (remainder on early stages)."""
    P = len(tiers)
    L = model.num_layers
    base = L // P
    rem = L % P
    layers = [base + (1 if s < rem else 0) for s in range(P)]
    ckpts = [checkpoint] * P
    return evaluate_pipeline(
        method=method_name,
        tiers=tiers,
        layers_per_stage=layers,
        checkpoints=ckpts,
        model=model,
        fabric=fabric,
        num_microbatches=num_microbatches,
        microbatch_size=microbatch_size,
    )


def homogeneous_fallback(
    tiers: Sequence[GPUTier],
    model: ModelConfig,
    fabric: InterconnectConfig,
    num_microbatches: int,
    microbatch_size: int | None = None,
    allow_checkpoint: bool = True,
) -> PipelineEvalResult:
    """
    Strong homogeneous-only baseline: evaluates every homogeneous single-tier
    subset present in `tiers` (dropping all other GPU generations), picks the
    fastest feasible subset (trying checkpointing if needed to fit HBM).
    """
    by_tier: Dict[str, List[GPUTier]] = {}
    for t in tiers:
        by_tier.setdefault(t.name, []).append(t)

    best: Optional[PipelineEvalResult] = None
    modes = CHECKPOINT_MODES if allow_checkpoint else ("none",)

    for tier_name in sorted(by_tier.keys()):
        sub_tiers = by_tier[tier_name]
        if len(sub_tiers) == 0 or len(sub_tiers) > model.num_layers:
            continue
        for ckpt in modes:
            res = uniform_partition(
                tiers=sub_tiers,
                model=model,
                fabric=fabric,
                num_microbatches=num_microbatches,
                microbatch_size=microbatch_size,
                checkpoint=ckpt,
                method_name=f"homogeneous_only({tier_name})",
            )
            if res.feasible:
                if best is None or res.sim_makespan_ms < best.sim_makespan_ms:
                    best = res
                break

    if best is not None:
        return best

    largest_tier = max(by_tier.values(), key=lambda ts: sum(t.usable_hbm_gb for t in ts))
    return uniform_partition(
        tiers=largest_tier,
        model=model,
        fabric=fabric,
        num_microbatches=num_microbatches,
        microbatch_size=microbatch_size,
        checkpoint="full" if allow_checkpoint else "none",
        method_name=f"homogeneous_only({largest_tier[0].name})",
    )


def greedy_throughput_partition(
    tiers: Sequence[GPUTier],
    model: ModelConfig,
    fabric: InterconnectConfig,
    num_microbatches: int,
    microbatch_size: int | None = None,
    checkpoint: str = "none",
) -> PipelineEvalResult:
    """
    Greedy throughput-proportional partitioning: assigns layers strictly proportional
    to raw GPU BF16 TFLOPS via largest-remainder rounding, ignoring HBM memory
    limits, activation-stage asymmetry, and cross-generation link bottlenecks.
    """
    P = len(tiers)
    L = model.num_layers
    if P > L:
        raise ValueError("Number of stages exceeds number of layers")

    total_tflops = sum(t.bf16_tflops for t in tiers)
    rem_layers = L - P
    raw = [rem_layers * (t.bf16_tflops / total_tflops) for t in tiers]
    floors = [int(math.floor(x)) for x in raw]
    leftover = rem_layers - sum(floors)
    fracs = sorted(
        [(raw[i] - floors[i], i) for i in range(P)],
        key=lambda pair: (-pair[0], pair[1]),
    )
    for k in range(leftover):
        floors[fracs[k][1]] += 1

    layers = [1 + f for f in floors]
    ckpts = [checkpoint] * P
    return evaluate_pipeline(
        method="greedy_throughput",
        tiers=tiers,
        layers_per_stage=layers,
        checkpoints=ckpts,
        model=model,
        fabric=fabric,
        num_microbatches=num_microbatches,
        microbatch_size=microbatch_size,
    )


def _hetpipe_dp_fixed_order(
    ordered_tiers: Sequence[GPUTier],
    model: ModelConfig,
    fabric: InterconnectConfig,
    num_microbatches: int,
    microbatch_size: int,
    allowed_checkpoints: Sequence[str],
    method_name: str,
) -> Optional[PipelineEvalResult]:
    """
    Core exact parametric DP for a fixed stage-to-tier ordering.
    Minimizes exact analytical makespan:
        sum_{s=0}^{P-1} T_s(l_s, c_s) + (M - 1) * max_{0 <= s < P} T_s(l_s, c_s)
    subject to sum l_s = L, l_s >= 1, and M_peak(s, l_s, c_s) <= usable_hbm_gb(tier_s).
    """
    P = len(ordered_tiers)
    L = model.num_layers
    M = num_microbatches
    b = microbatch_size
    if P == 0 or P > L:
        return None

    max_l_per_stage = L - (P - 1)
    stage_options: List[Dict[int, List[Tuple[float, str]]]] = [{} for _ in range(P)]
    candidate_taus_set = set()
    stage_min_lat = [math.inf] * P

    for s in range(P):
        for l in range(1, max_l_per_stage + 1):
            opts: List[Tuple[float, str]] = []
            for ckpt in allowed_checkpoints:
                _, _, _, _, _, oom = evaluate_stage_memory(
                    ordered_tiers[s], model, l, s, P, M, b, ckpt
                )
                if oom:
                    continue
                _, _, _, tot_ms = evaluate_stage_latency(
                    ordered_tiers, model, fabric, l, s, b, ckpt
                )
                opts.append((tot_ms, ckpt))
                candidate_taus_set.add(tot_ms)
                if tot_ms < stage_min_lat[s]:
                    stage_min_lat[s] = tot_ms
            if opts:
                opts.sort(key=lambda x: x[0])
                stage_options[s][l] = opts

    if any(math.isinf(x) for x in stage_min_lat):
        return None

    min_sum_lb = sum(stage_min_lat)
    min_feasible_tau = max(stage_min_lat)
    candidate_taus = sorted(t for t in candidate_taus_set if t >= min_feasible_tau - 1e-12)

    best_obj = math.inf
    best_layers: Optional[List[int]] = None
    best_ckpts: Optional[List[str]] = None

    INF = math.inf
    eps = 1e-12

    for tau in candidate_taus:
        if min_sum_lb + (M - 1) * tau >= best_obj - eps:
            break

        stage_best: List[List[Tuple[int, float, str]]] = [[] for _ in range(P)]
        feasible_tau = True
        for s in range(P):
            items: List[Tuple[int, float, str]] = []
            for l, opts in stage_options[s].items():
                lat0, ckpt0 = opts[0]
                if lat0 <= tau + eps:
                    items.append((l, lat0, ckpt0))
            if not items:
                feasible_tau = False
                break
            stage_best[s] = items

        if not feasible_tau:
            continue

        dp = [[INF] * (L + 1) for _ in range(P + 1)]
        parent: List[List[Optional[Tuple[int, int, str]]]] = [
            [None] * (L + 1) for _ in range(P + 1)
        ]
        dp[0][0] = 0.0

        for s in range(P):
            rem_stages_after = P - 1 - s
            k_min_prev = s
            k_max_prev = L - (P - s)
            row_prev = dp[s]
            row_next = dp[s + 1]
            par_next = parent[s + 1]
            items = stage_best[s]
            for k in range(k_min_prev, k_max_prev + 1):
                base_cost = row_prev[k]
                if base_cost == INF:
                    continue
                max_l_here = L - rem_stages_after - k
                for l, lat, ckpt in items:
                    if l > max_l_here:
                        continue
                    nk = k + l
                    cand = base_cost + lat
                    if cand < row_next[nk] - eps:
                        row_next[nk] = cand
                        par_next[nk] = (k, l, ckpt)

        total_sum = dp[P][L]
        if total_sum == INF:
            continue

        layers_rev: List[int] = []
        ckpts_rev: List[str] = []
        actual_max = 0.0
        cur_k = L
        for s in range(P, 0, -1):
            p_entry = parent[s][cur_k]
            assert p_entry is not None
            prev_k, l_chosen, ckpt_chosen = p_entry
            lat_chosen = stage_options[s - 1][l_chosen][0][0]
            if lat_chosen > actual_max:
                actual_max = lat_chosen
            layers_rev.append(l_chosen)
            ckpts_rev.append(ckpt_chosen)
            cur_k = prev_k

        obj = total_sum + (M - 1) * actual_max
        if obj < best_obj - eps:
            best_obj = obj
            best_layers = list(reversed(layers_rev))
            best_ckpts = list(reversed(ckpts_rev))

    if best_layers is None or best_ckpts is None:
        return None

    return evaluate_pipeline(
        method=method_name,
        tiers=ordered_tiers,
        layers_per_stage=best_layers,
        checkpoints=best_ckpts,
        model=model,
        fabric=fabric,
        num_microbatches=M,
        microbatch_size=b,
    )


def hetpipe_dp_partition(
    tiers: Sequence[GPUTier],
    model: ModelConfig,
    fabric: InterconnectConfig,
    num_microbatches: int,
    microbatch_size: int | None = None,
    allowed_checkpoints: Sequence[str] = CHECKPOINT_MODES,
    tier_order_mode: str = "auto",
    method_name: str = "hetpipe_dp",
) -> Optional[PipelineEvalResult]:
    """
    Exact parametric Dynamic Programming stage partitioner (`HetPipe-DP`).

    `tier_order_mode`:
      - "auto": evaluates all contiguous tier-block permutations (minimizing
        cross-generation IB cuts while jointly optimizing activation asymmetry)
        and picks the globally fastest HBM-feasible schedule.
      - "descending_hbm": fixes descending-HBM tier order (`B200 -> H100 -> A100`).
      - "fixed": preserves exact input `tiers` ordering (used for DP vs brute-force parity).
    """
    b = model.microbatch_size if microbatch_size is None else microbatch_size
    if tier_order_mode == "fixed":
        return _hetpipe_dp_fixed_order(
            tiers, model, fabric, num_microbatches, b, allowed_checkpoints, method_name
        )
    if tier_order_mode == "descending_hbm":
        return _hetpipe_dp_fixed_order(
            order_tiers_descending_hbm(tiers),
            model,
            fabric,
            num_microbatches,
            b,
            allowed_checkpoints,
            method_name,
        )
    if tier_order_mode == "auto":
        best: Optional[PipelineEvalResult] = None
        for perm in contiguous_tier_permutations(tiers):
            res = _hetpipe_dp_fixed_order(
                perm, model, fabric, num_microbatches, b, allowed_checkpoints, method_name
            )
            if res is not None and res.feasible:
                if best is None or (
                    res.sim_makespan_ms < best.sim_makespan_ms - 1e-9
                    or (
                        abs(res.sim_makespan_ms - best.sim_makespan_ms) <= 1e-9
                        and res.analytical_makespan_ms < best.analytical_makespan_ms - 1e-9
                    )
                ):
                    best = res
        return best
    raise ValueError(f"Unknown tier_order_mode: {tier_order_mode}")


def hetpipe_dp_adaptive(
    tiers: Sequence[GPUTier],
    model: ModelConfig,
    fabric: InterconnectConfig,
    global_batch_size: int,
    candidate_microbatch_sizes: Sequence[int] = (1, 2, 4),
    allowed_checkpoints: Sequence[str] = CHECKPOINT_MODES,
    tier_order_mode: str = "auto",
) -> Optional[PipelineEvalResult]:
    """
    Adaptive microbatch scheduler wrapping `HetPipe-DP`:
    For a fixed global batch size `global_batch_size = M * b`, jointly optimizes
    `(M, b)` together with the exact DP stage partitioner to minimize exact
    simulated 1F1B makespan under per-tier HBM constraints.
    """
    best: Optional[PipelineEvalResult] = None
    for b in candidate_microbatch_sizes:
        if b <= 0 or global_batch_size % b != 0:
            continue
        M = global_batch_size // b
        if M < len(tiers):
            continue
        res = hetpipe_dp_partition(
            tiers=tiers,
            model=model,
            fabric=fabric,
            num_microbatches=M,
            microbatch_size=b,
            allowed_checkpoints=allowed_checkpoints,
            tier_order_mode=tier_order_mode,
            method_name="hetpipe_dp_adaptive",
        )
        if res is not None and res.feasible:
            if best is None or res.sim_makespan_ms < best.sim_makespan_ms:
                best = res
    return best


def bruteforce_optimal_partition(
    tiers: Sequence[GPUTier],
    model: ModelConfig,
    fabric: InterconnectConfig,
    num_microbatches: int,
    microbatch_size: int | None = None,
    allowed_checkpoints: Sequence[str] = CHECKPOINT_MODES,
) -> Optional[PipelineEvalResult]:
    """
    Exhaustive brute-force enumerator over ALL HBM-feasible layer partitions and
    checkpoint assignments for a fixed tier ordering. Used to prove exact 0-gap
    optimality parity of `hetpipe_dp_partition` on small/medium instances.
    """
    P = len(tiers)
    L = model.num_layers
    M = num_microbatches
    b = model.microbatch_size if microbatch_size is None else microbatch_size
    if P == 0 or P > L:
        return None

    stage_feas: List[Dict[int, List[Tuple[float, str]]]] = [{} for _ in range(P)]
    max_l = L - (P - 1)
    for s in range(P):
        for l in range(1, max_l + 1):
            opts: List[Tuple[float, str]] = []
            for ckpt in allowed_checkpoints:
                _, _, _, _, _, oom = evaluate_stage_memory(tiers[s], model, l, s, P, M, b, ckpt)
                if not oom:
                    _, _, _, lat = evaluate_stage_latency(tiers, model, fabric, l, s, b, ckpt)
                    opts.append((lat, ckpt))
            if opts:
                stage_feas[s][l] = opts

    best_obj = math.inf
    best_layers: Optional[List[int]] = None
    best_ckpts: Optional[List[str]] = None

    cur_layers = [0] * P
    cur_ckpts = ["none"] * P

    def dfs(s: int, rem_L: int, cur_sum: float, cur_max: float) -> None:
        nonlocal best_obj, best_layers, best_ckpts
        if s == P - 1:
            if rem_L not in stage_feas[s]:
                return
            for lat, ckpt in stage_feas[s][rem_L]:
                tot_sum = cur_sum + lat
                tot_max = max(cur_max, lat)
                obj = tot_sum + (M - 1) * tot_max
                if obj < best_obj - 1e-12:
                    best_obj = obj
                    cur_layers[s] = rem_L
                    cur_ckpts[s] = ckpt
                    best_layers = list(cur_layers)
                    best_ckpts = list(cur_ckpts)
            return

        rem_stages = P - 1 - s
        for l in range(1, rem_L - rem_stages + 1):
            if l not in stage_feas[s]:
                continue
            cur_layers[s] = l
            for lat, ckpt in stage_feas[s][l]:
                cur_ckpts[s] = ckpt
                dfs(s + 1, rem_L - l, cur_sum + lat, max(cur_max, lat))

    dfs(0, L, 0.0, 0.0)

    if best_layers is None or best_ckpts is None:
        return None

    return evaluate_pipeline(
        method="bruteforce_optimal",
        tiers=tiers,
        layers_per_stage=best_layers,
        checkpoints=best_ckpts,
        model=model,
        fabric=fabric,
        num_microbatches=M,
        microbatch_size=b,
    )
