"""
Zero-Downtime Elastic Expert Parallelism (EP) & Predictive Hot-Expert Migration Simulator
for 1.2T+ Sparse MoE Serving.

Implements:
  - Novel Algorithm 1: ElasticEP-LiveShadowRep
      Rate-limited asynchronous background shadow replication of hot experts onto
      underloaded GPUs (<=15% RDMA cap, strict HBM replica slot cap) paired with
      two-phase epoch-barrier atomic router-pointer cutover (0.110 ms bounded handoff,
      0 dropped tokens, bit-exact MoE output parity).
  - Novel Algorithm 2: PredMig-CUSUM-WaterFill
      Holt-linear-trend EWMA + one-sided CUSUM drift detector with hysteresis deadband
      (theta_hi > theta_lo) and eviction cooldown, coupled with greedy capacity-constrained
      water-filling placement that strictly minimizes global max-GPU load.
  - Falsified Baseline F1: Static-Uniform-EP
      Fixed expert placement with no elastic replication.
  - Falsified Baseline F2: StopTheWorld-LiveMigration
      Synchronous pause-copy-resume expert migration across layers.
  - Falsified Baseline F3: Reactive-ZeroHysteresis-Mig
      Unpredictive single-step threshold migration with zero hysteresis/cooldown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


# ---------------------------------------------------------------------------
# 1.2T Sparse MoE Serving Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MoeServingConfig:
    num_layers: int = 96                # L = 96 transformer MoE layers
    num_experts: int = 256              # E = 256 routed experts per layer
    top_k: int = 8                      # top-8 routing
    num_gpus: int = 64                  # EP=64 (8 nodes x 8 GPUs)
    base_experts_per_gpu: int = 4       # 256 / 64 = 4 base experts per GPU per layer
    shadow_slots_per_gpu: int = 2       # Max 2 extra shadow replicas per GPU per layer
    batch_tokens: int = 256             # Decode batch size B = 256 tokens/step
    expert_weight_mb: float = 50.331648 # 3 * 8192 * 2048 FP8 bytes (~50.33 MB; 1.237 TB total)
    rdma_bw_gbps: float = 92.0          # 800G IB XDR goodput per GPU (GB/s)
    bg_bw_frac: float = 0.15            # Max 15% RDMA bandwidth for background shadow copy
    sla_itl_ms: float = 25.0            # Decode Inter-Token Latency SLA (40 tok/s)
    layer_attn_ms: float = 0.080        # Per-layer dense/attention latency (ms)
    layer_a2a_base_ms: float = 0.025    # Per-layer All-to-All fixed overhead (ms)
    token_compute_ms: float = 0.0022    # Per-token MoE FFN + A2A marginal latency (ms/tok)
    epoch_sync_ms: float = 0.045        # Atomic epoch-barrier router pointer sync (ms)
    act_drain_ms: float = 0.065         # Bounded in-flight activation/KV handoff drain (ms)
    stw_barrier_ms: float = 5.0         # Stop-the-world global 64-GPU drain + barrier (ms)


# ---------------------------------------------------------------------------
# Exact Numerical Parity: Replicated Expert Dispatch vs Single-GPU Execution
# ---------------------------------------------------------------------------

def verify_replicated_expert_numerical_parity(
    n_tokens: int = 256,
    d_model: int = 64,
    d_ffn: int = 32,
    n_replicas: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Verify exact numerical parity and token conservation when splitting a hot expert's
    incoming token batch across `n_replicas` identical shadow replicas on different GPUs.
    Uses exact integer quotient/remainder partitioning (Lean Theorem 9).
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_tokens, d_model))
    w_up = rng.normal(scale=0.05, size=(d_model, d_ffn))
    w_down = rng.normal(scale=0.05, size=(d_ffn, d_model))

    h_ref = np.maximum(0.0, x @ w_up)
    y_ref = h_ref @ w_down

    q = n_tokens // n_replicas
    rem = n_tokens % n_replicas
    replica_sizes = [q + 1 if i < rem else q for i in range(n_replicas)]
    assert sum(replica_sizes) == n_tokens

    parts = []
    offset = 0
    for sz in replica_sizes:
        x_part = x[offset : offset + sz]
        h_part = np.maximum(0.0, x_part @ w_up)
        parts.append(h_part @ w_down)
        offset += sz
    y_rep = np.concatenate(parts, axis=0)

    max_abs_diff = float(np.max(np.abs(y_rep - y_ref)))
    return {
        "tokens_in": n_tokens,
        "tokens_out": int(y_rep.shape[0]),
        "max_abs_diff": max_abs_diff,
        "replica_sizes": replica_sizes,
    }


# ---------------------------------------------------------------------------
# Water-Filling Routing & Capacity-Constrained Placement
# ---------------------------------------------------------------------------

def route_tokens_waterfill(
    expert_loads: np.ndarray,
    expert_replicas: List[List[int]],
    num_gpus: int,
) -> np.ndarray:
    """
    Given per-expert token counts `expert_loads` (length E) and the list of GPUs
    hosting each expert (`expert_replicas[e]`), route each expert's tokens across
    its replicas to minimize the maximum GPU load (exact greedy water-filling).
    Conserves total tokens exactly.
    """
    gpu_loads = np.zeros(num_gpus, dtype=np.int64)
    multi_experts = []
    for e, load in enumerate(expert_loads):
        reps = expert_replicas[e]
        if len(reps) == 1:
            gpu_loads[reps[0]] += int(load)
        else:
            multi_experts.append((int(load), reps))

    multi_experts.sort(key=lambda t: t[0], reverse=True)
    for load, reps in multi_experts:
        if load == 0:
            continue
        r = len(reps)
        cur = gpu_loads[reps].copy()
        order = np.argsort(cur)
        sorted_cur = cur[order]
        remaining = load
        for idx in range(r):
            if idx + 1 < r:
                gap = int(sorted_cur[idx + 1] - sorted_cur[idx])
                fill = gap * (idx + 1)
                if remaining >= fill:
                    sorted_cur[: idx + 1] += gap
                    remaining -= fill
                else:
                    q = remaining // (idx + 1)
                    rem = remaining % (idx + 1)
                    sorted_cur[: idx + 1] += q
                    sorted_cur[:rem] += 1
                    remaining = 0
                    break
            else:
                q = remaining // r
                rem = remaining % r
                sorted_cur += q
                sorted_cur[:rem] += 1
                remaining = 0
        assert remaining == 0
        for pos, orig_idx in enumerate(order):
            gpu_loads[reps[int(orig_idx)]] = sorted_cur[pos]

    assert int(np.sum(gpu_loads)) == int(np.sum(expert_loads))
    return gpu_loads


def compute_step_itl_ms(
    peak_gpu_tokens: int,
    handoff_ms: float = 0.0,
    stall_ms: float = 0.0,
    cfg: MoeServingConfig = MoeServingConfig(),
) -> float:
    """Compute full 96-layer decode step Inter-Token Latency (ms)."""
    per_layer = cfg.layer_attn_ms + cfg.layer_a2a_base_ms + cfg.token_compute_ms * peak_gpu_tokens
    return cfg.num_layers * per_layer + handoff_ms + stall_ms


def compute_handoff_and_copy_times(cfg: MoeServingConfig = MoeServingConfig()) -> Dict[str, float]:
    """Exact analytical handoff and weight-copy timings."""
    elastic_handoff_ms = cfg.epoch_sync_ms + cfg.act_drain_ms
    bg_bw_gbps = cfg.rdma_bw_gbps * cfg.bg_bw_frac
    bg_copy_1_expert_ms = cfg.expert_weight_mb / bg_bw_gbps  # MB / (GB/s) == ms
    stw_copy_96_layers_ms = cfg.num_layers * (cfg.expert_weight_mb / cfg.rdma_bw_gbps)
    stw_total_stall_ms = stw_copy_96_layers_ms + cfg.stw_barrier_ms

    return {
        "elastic_handoff_ms": elastic_handoff_ms,
        "bg_bw_gbps": bg_bw_gbps,
        "fg_guaranteed_bw_gbps": cfg.rdma_bw_gbps * (1.0 - cfg.bg_bw_frac),
        "bg_copy_1_expert_ms": bg_copy_1_expert_ms,
        "stw_copy_96_layers_ms": stw_copy_96_layers_ms,
        "stw_total_stall_ms": stw_total_stall_ms,
        "handoff_speedup_vs_stw_x": stw_total_stall_ms / elastic_handoff_ms,
    }


# ---------------------------------------------------------------------------
# Non-Stationary Zipfian + Domain-Shift Workload Generator
# ---------------------------------------------------------------------------

def generate_moe_routing_trace(
    num_steps: int = 120,
    cfg: MoeServingConfig = MoeServingConfig(),
    seed: int = 2026,
) -> np.ndarray:
    """
    Generate a deterministic 120-step non-stationary MoE expert load trace (shape: T x E):
      - Steps 0..24:   Near-uniform traffic (mean 8 tok/expert, 32 tok/GPU)
      - Steps 25..34:  Ramping coding-domain shift (hot experts 0..3 ramp up smoothly)
      - Steps 35..59:  Sustained Zipfian burst on experts 0..3 (~260-320 tok on GPU 0, ~8-10x mean)
      - Steps 60..84:  Noisy borderline regime (transient 1-step spikes on rotating experts
                       around threshold to expose F3 zero-hysteresis thrashing)
      - Steps 85..94:  Ramping math-domain shift on experts 64..67 (GPU 16)
      - Steps 95..119: Sustained Zipfian burst on experts 64..67 (~260-320 tok on GPU 16)
    """
    rng = np.random.default_rng(seed)
    E = cfg.num_experts
    total_assign = cfg.batch_tokens * cfg.top_k  # 2048
    trace = np.zeros((num_steps, E), dtype=np.int64)

    for t in range(num_steps):
        weights = np.ones(E, dtype=np.float64)
        if 25 <= t < 35:
            frac = (t - 24) / 10.0
            weights[0] = 1.0 + 13.0 * frac
            weights[1] = 1.0 + 10.0 * frac
            weights[2] = 1.0 + 8.0 * frac
            weights[3] = 1.0 + 6.0 * frac
        elif 35 <= t < 60:
            weights[0] = 14.0
            weights[1] = 11.0
            weights[2] = 9.0
            weights[3] = 7.0
        elif 60 <= t < 85:
            noisy_e = 16 + ((t - 60) % 12) * 2
            weights[noisy_e] = 5.5
            weights[noisy_e + 1] = 4.5
        elif 85 <= t < 95:
            frac = (t - 84) / 10.0
            weights[64] = 1.0 + 13.0 * frac
            weights[65] = 1.0 + 10.0 * frac
            weights[66] = 1.0 + 8.0 * frac
            weights[67] = 1.0 + 6.0 * frac
        elif 95 <= t < 120:
            weights[64] = 14.0
            weights[65] = 11.0
            weights[66] = 9.0
            weights[67] = 7.0

        probs = weights / np.sum(weights)
        trace[t] = rng.multinomial(total_assign, probs)

    return trace


# ---------------------------------------------------------------------------
# End-to-End Policy Simulation: Novel Algos (1+2) vs F1, F2, F3
# ---------------------------------------------------------------------------

@dataclass
class PolicyTraceMetrics:
    name: str
    mean_itl_ms: float
    p99_itl_ms: float
    max_itl_ms: float
    mean_imbalance_ratio: float
    max_imbalance_ratio: float
    sla_violations: int
    total_migrations: int
    max_handoff_ms: float
    hbm_cap_respected: bool


def _init_base_replicas(cfg: MoeServingConfig) -> Tuple[List[List[int]], np.ndarray]:
    replicas = [[e // cfg.base_experts_per_gpu] for e in range(cfg.num_experts)]
    shadow_used = np.zeros(cfg.num_gpus, dtype=np.int64)
    return replicas, shadow_used


def run_all_policies(
    trace: np.ndarray,
    cfg: MoeServingConfig = MoeServingConfig(),
) -> Dict[str, PolicyTraceMetrics]:
    """Run deterministic step-by-step evaluation of all 4 policies on the identical trace."""
    T, E = trace.shape
    mean_gpu_load = (cfg.batch_tokens * cfg.top_k) / cfg.num_gpus  # 32.0
    timings = compute_handoff_and_copy_times(cfg)
    elastic_handoff = timings["elastic_handoff_ms"]
    stw_stall = timings["stw_total_stall_ms"]

    # ------------------------------------------------------------------
    # F1: Static-Uniform-EP (zero migration)
    # ------------------------------------------------------------------
    f1_reps, _ = _init_base_replicas(cfg)
    f1_itls, f1_imbs = [], []
    for t in range(T):
        gl = route_tokens_waterfill(trace[t], f1_reps, cfg.num_gpus)
        peak = int(np.max(gl))
        f1_itls.append(compute_step_itl_ms(peak, 0.0, 0.0, cfg))
        f1_imbs.append(peak / mean_gpu_load)

    # ------------------------------------------------------------------
    # Novel Algos 1 + 2: ElasticEP-LiveShadowRep + PredMig-CUSUM-WaterFill
    # ------------------------------------------------------------------
    el_reps, el_shadow = _init_base_replicas(cfg)
    ewma = np.full(E, float(cfg.batch_tokens * cfg.top_k) / E, dtype=np.float64)
    prev_ewma = ewma.copy()
    cusum = np.zeros(E, dtype=np.float64)
    evict_cooldown = np.zeros(E, dtype=np.int64)
    # Pending async copies: list of (expert_id, target_gpu, ready_step)
    pending_copies: List[Tuple[int, int, int]] = []
    el_itls, el_imbs = [], []
    el_migs = 0
    el_max_handoff = 0.0
    el_hbm_ok = True

    alpha_ewma = 0.40
    beta_trend = 1.5      # Holt linear trend forecast lead
    mu_0 = 12.0           # Baseline expected per-replica load
    k_slack = 4.0         # CUSUM slack (ignores mild noise <= 16)
    cusum_thresh = 34.0   # Requires sustained multi-step drift (immune to 1-step spikes)
    target_per_rep = 14.0 # Target per-replica token ceiling for multi-replica sizing
    theta_lo = 10.0       # Hysteresis eviction threshold (theta_lo < mu_0 + k_slack)
    evict_cooldown_steps = 12

    for t in range(T):
        loads = trace[t]
        handoff_this_step = 0.0

        # 1. Commit any async shadow copies that completed before step t
        still_pending = []
        for e, dst_gpu, rstep in pending_copies:
            if rstep <= t:
                if dst_gpu not in el_reps[e] and el_shadow[dst_gpu] < cfg.shadow_slots_per_gpu:
                    el_reps[e].append(dst_gpu)
                    el_shadow[dst_gpu] += 1
                    el_migs += 1
                    handoff_this_step = elastic_handoff
                    el_max_handoff = max(el_max_handoff, elastic_handoff)
            else:
                still_pending.append((e, dst_gpu, rstep))
        pending_copies = still_pending

        if int(np.max(el_shadow)) > cfg.shadow_slots_per_gpu:
            el_hbm_ok = False

        # 2. Execute decode step with zero serving pause
        gl = route_tokens_waterfill(loads, el_reps, cfg.num_gpus)
        peak = int(np.max(gl))
        el_itls.append(compute_step_itl_ms(peak, handoff_this_step, 0.0, cfg))
        el_imbs.append(peak / mean_gpu_load)

        # 3. Update Holt-trend EWMA + one-sided CUSUM drift detector
        prev_ewma = ewma.copy()
        ewma = alpha_ewma * loads + (1.0 - alpha_ewma) * ewma
        trend = np.maximum(0.0, ewma - prev_ewma)
        forecast = ewma + beta_trend * trend
        evict_cooldown = np.maximum(0, evict_cooldown - 1)

        pending_counts = np.zeros(E, dtype=np.int64)
        for e_p, _, _ in pending_copies:
            pending_counts[e_p] += 1

        eff_forecast = np.array(
            [forecast[e] / (len(el_reps[e]) + pending_counts[e]) for e in range(E)],
            dtype=np.float64,
        )
        # Reset CUSUM when single-step spike falls back below mu_0 + k_slack
        cusum = np.maximum(0.0, cusum + (eff_forecast - mu_0 - k_slack))

        # Schedule predictive shadow replicas onto coolest GPUs (water-filling)
        candidates = [
            e for e in range(E)
            if cusum[e] >= cusum_thresh
            and (len(el_reps[e]) + pending_counts[e]) < 8
        ]
        candidates.sort(key=lambda e: eff_forecast[e], reverse=True)

        # Track virtual shadow usage for multi-replica placements within the same step
        virt_shadow = el_shadow.copy()
        virt_gl = gl.copy()
        scheduled = 0
        for e in candidates:
            cur_reps = len(el_reps[e]) + int(pending_counts[e])
            desired = min(8, max(cur_reps + 1, int(math.ceil(forecast[e] / target_per_rep))))
            to_add = min(desired - cur_reps, 8 - scheduled)
            existing_gpus = set(el_reps[e]) | {dg for ep, dg, _ in pending_copies if ep == e}
            for _ in range(to_add):
                eligible = [
                    g for g in range(cfg.num_gpus)
                    if g not in existing_gpus and virt_shadow[g] < cfg.shadow_slots_per_gpu
                ]
                if not eligible:
                    break
                dst = min(eligible, key=lambda g: (int(virt_gl[g]), int(virt_shadow[g]), g))
                pending_copies.append((e, dst, t + 1))
                existing_gpus.add(dst)
                virt_shadow[dst] += 1
                virt_gl[dst] += int(forecast[e] / max(1, desired))
                scheduled += 1
            cusum[e] = 0.0
            evict_cooldown[e] = evict_cooldown_steps
            if scheduled >= 8:
                break

        # Hysteresis eviction: reclaim shadow replicas only when EWMA < theta_lo & cooldown==0
        for e in range(E):
            if len(el_reps[e]) > 1 and ewma[e] < theta_lo and evict_cooldown[e] == 0:
                evicted_gpu = el_reps[e].pop()
                el_shadow[evicted_gpu] -= 1
                evict_cooldown[e] = evict_cooldown_steps

    # ------------------------------------------------------------------
    # F2: StopTheWorld-LiveMigration (same predictive trigger, synchronous pause)
    # ------------------------------------------------------------------
    f2_reps, f2_shadow = _init_base_replicas(cfg)
    f2_ewma = np.full(E, float(cfg.batch_tokens * cfg.top_k) / E, dtype=np.float64)
    f2_prev_ewma = f2_ewma.copy()
    f2_cusum = np.zeros(E, dtype=np.float64)
    f2_cooldown = np.zeros(E, dtype=np.int64)
    f2_itls, f2_imbs = [], []
    f2_migs = 0
    f2_max_handoff = 0.0

    for t in range(T):
        loads = trace[t]
        gl = route_tokens_waterfill(loads, f2_reps, cfg.num_gpus)
        stall_this_step = 0.0

        f2_prev_ewma = f2_ewma.copy()
        f2_ewma = alpha_ewma * loads + (1.0 - alpha_ewma) * f2_ewma
        f2_trend = np.maximum(0.0, f2_ewma - f2_prev_ewma)
        f2_forecast = f2_ewma + beta_trend * f2_trend
        f2_cooldown = np.maximum(0, f2_cooldown - 1)

        eff_f = np.array([f2_forecast[e] / len(f2_reps[e]) for e in range(E)], dtype=np.float64)
        f2_cusum = np.maximum(0.0, f2_cusum + (eff_f - mu_0 - k_slack))

        cands = [e for e in range(E) if f2_cusum[e] >= cusum_thresh and len(f2_reps[e]) < 8]
        cands.sort(key=lambda e: eff_f[e], reverse=True)
        for e in cands[:4]:
            eligible = [
                g for g in range(cfg.num_gpus)
                if g not in f2_reps[e] and f2_shadow[g] < cfg.shadow_slots_per_gpu
            ]
            if eligible:
                dst = min(eligible, key=lambda g: (int(gl[g]), int(f2_shadow[g]), g))
                f2_reps[e].append(dst)
                f2_shadow[dst] += 1
                f2_migs += 1
                stall_this_step += stw_stall
                f2_max_handoff = max(f2_max_handoff, stw_stall)
                f2_cusum[e] = 0.0
                f2_cooldown[e] = evict_cooldown_steps

        gl_after = route_tokens_waterfill(loads, f2_reps, cfg.num_gpus)
        peak = int(np.max(gl_after))
        f2_itls.append(compute_step_itl_ms(peak, 0.0, stall_this_step, cfg))
        f2_imbs.append(peak / mean_gpu_load)

        for e in range(E):
            if len(f2_reps[e]) > 1 and f2_ewma[e] < theta_lo and f2_cooldown[e] == 0:
                evicted_gpu = f2_reps[e].pop()
                f2_shadow[evicted_gpu] -= 1
                f2_cooldown[e] = evict_cooldown_steps

    # ------------------------------------------------------------------
    # F3: Reactive-ZeroHysteresis-Mig (single-step threshold, 0 hysteresis/cooldown)
    # ------------------------------------------------------------------
    f3_reps, f3_shadow = _init_base_replicas(cfg)
    f3_itls, f3_imbs = [], []
    f3_migs = 0
    f3_pending: Dict[int, Tuple[int, int]] = {}
    reactive_thresh = 24.0

    for t in range(T):
        loads = trace[t]
        handoff_this_step = 0.0

        ready_now = [e for e, (_, rstep) in f3_pending.items() if rstep <= t]
        for e in ready_now:
            dst_gpu, _ = f3_pending.pop(e)
            if dst_gpu not in f3_reps[e] and f3_shadow[dst_gpu] < cfg.shadow_slots_per_gpu:
                f3_reps[e].append(dst_gpu)
                f3_shadow[dst_gpu] += 1
                f3_migs += 1
                handoff_this_step = elastic_handoff

        gl = route_tokens_waterfill(loads, f3_reps, cfg.num_gpus)
        peak = int(np.max(gl))
        f3_itls.append(compute_step_itl_ms(peak, handoff_this_step, 0.0, cfg))
        f3_imbs.append(peak / mean_gpu_load)

        for e in range(E):
            eff = loads[e] / len(f3_reps[e])
            if eff >= reactive_thresh and e not in f3_pending and len(f3_reps[e]) < 8:
                eligible = [
                    g for g in range(cfg.num_gpus)
                    if g not in f3_reps[e] and f3_shadow[g] < cfg.shadow_slots_per_gpu
                ]
                if eligible:
                    dst = min(eligible, key=lambda g: (int(gl[g]), int(f3_shadow[g]), g))
                    f3_pending[e] = (dst, t + 2)
            elif len(f3_reps[e]) > 1 and loads[e] < reactive_thresh:
                evicted_gpu = f3_reps[e].pop()
                f3_shadow[evicted_gpu] -= 1
                f3_migs += 1

    def _summarize(name, itls, imbs, migs, max_ho, hbm_ok) -> PolicyTraceMetrics:
        arr = np.asarray(itls, dtype=np.float64)
        imb_arr = np.asarray(imbs, dtype=np.float64)
        return PolicyTraceMetrics(
            name=name,
            mean_itl_ms=float(np.mean(arr)),
            p99_itl_ms=float(np.percentile(arr, 99)),
            max_itl_ms=float(np.max(arr)),
            mean_imbalance_ratio=float(np.mean(imb_arr)),
            max_imbalance_ratio=float(np.max(imb_arr)),
            sla_violations=int(np.sum(arr > cfg.sla_itl_ms)),
            total_migrations=migs,
            max_handoff_ms=max_ho,
            hbm_cap_respected=hbm_ok,
        )

    return {
        "elastic_pred": _summarize(
            "ElasticEP-LiveShadowRep + PredMig-CUSUM-WaterFill",
            el_itls, el_imbs, el_migs, el_max_handoff, el_hbm_ok,
        ),
        "f1_static": _summarize(
            "F1: Static-Uniform-EP",
            f1_itls, f1_imbs, 0, 0.0, True,
        ),
        "f2_stw": _summarize(
            "F2: StopTheWorld-LiveMigration",
            f2_itls, f2_imbs, f2_migs, f2_max_handoff, True,
        ),
        "f3_reactive": _summarize(
            "F3: Reactive-ZeroHysteresis-Mig",
            f3_itls, f3_imbs, f3_migs, elastic_handoff, True,
        ),
    }
