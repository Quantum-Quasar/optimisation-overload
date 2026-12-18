"""Deterministic discrete-event simulator for heterogeneous disaggregated PD
LLM serving pools (B200 + H100 + A100 + L40S).

Models:
  - Poisson arrivals across multiple workload classes (Short Chat, Agentic, 64K RAG)
  - Per-replica Prefill queues with roofline compute + attention latency
  - Per-replica NIC egress/ingress serialization queues for cross-tier KV transfers
    (supports both blocking and layer-wise pipelined KV overlap)
  - Continuous-batching Decode with dynamic batch-size & KV-footprint TPOT updates
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from algorithms import BaseRouter, ReplicaState
from hardware_tiers import (
    DEFAULT_MODEL,
    GPU_TIERS,
    ModelSpec,
    WorkloadClass,
    decode_step_latency_ms,
    kv_transfer_latency_ms,
    min_tp_for_model,
    prefill_latency_ms,
    role_tp_for_tier,
)


@dataclass
class SimRequest:
    req_id: int
    workload_name: str
    arrival_ms: float
    prompt_len: int
    output_len: int
    ttft_slo_ms: float
    tpot_slo_ms: float
    p_replica: ReplicaState | None = None
    d_replica: ReplicaState | None = None
    prefill_done_ms: float = 0.0
    kv_done_ms: float = 0.0
    decode_done_ms: float = 0.0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    kv_wait_ms: float = 0.0
    kv_xfer_ms: float = 0.0
    vram_stall_ms: float = 0.0
    slo_met: bool = False


@dataclass(frozen=True)
class SimulationSummary:
    label: str
    num_requests: int
    slo_attainment_pct: float
    ttft_slo_pct: float
    tpot_slo_pct: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    mean_kv_xfer_ms: float
    goodput_tok_s: float
    total_tok_s: float
    active_cost_per_hr: float
    cost_per_1m_goodput_tokens: float
    goodput_per_dollar_s: float
    per_workload_slo_pct: Dict[str, float]


def generate_workload_trace(
    workloads: Sequence[WorkloadClass],
    duration_s: float = 60.0,
    seed: int = 42,
) -> List[SimRequest]:
    """Generate a deterministic multi-class Poisson request trace."""
    rng = np.random.default_rng(seed)
    reqs: List[SimRequest] = []
    req_id = 0
    for w in workloads:
        if w.arrival_rps <= 0:
            continue
        t = 0.0
        while True:
            dt = float(rng.exponential(1.0 / w.arrival_rps))
            t += dt
            if t >= duration_s:
                break
            # Slight deterministic jitter around prompt/output lengths (+/- 10%)
            p_len = max(64, int(round(w.prompt_len * rng.uniform(0.90, 1.10))))
            o_len = max(16, int(round(w.output_len * rng.uniform(0.90, 1.10))))
            reqs.append(
                SimRequest(
                    req_id=req_id,
                    workload_name=w.name,
                    arrival_ms=t * 1000.0,
                    prompt_len=p_len,
                    output_len=o_len,
                    ttft_slo_ms=w.ttft_slo_ms,
                    tpot_slo_ms=w.tpot_slo_ms,
                )
            )
            req_id += 1
    reqs.sort(key=lambda r: (r.arrival_ms, r.req_id))
    for i, r in enumerate(reqs):
        r.req_id = i
    return reqs


def build_replicas(
    prefill_counts: Dict[str, int],
    decode_counts: Dict[str, int],
    model: ModelSpec = DEFAULT_MODEL,
) -> Tuple[List[ReplicaState], List[ReplicaState], float]:
    """Instantiate Prefill and Decode ReplicaState lists and compute hourly cost."""
    p_reps: List[ReplicaState] = []
    d_reps: List[ReplicaState] = []
    rid = 0
    total_cost = 0.0
    for tier_name, count in prefill_counts.items():
        if count <= 0:
            continue
        tp = role_tp_for_tier(GPU_TIERS[tier_name], 'prefill', model)
        for _ in range(count):
            p_reps.append(ReplicaState(replica_id=rid, tier=tier_name, role="prefill", tp=tp))
            rid += 1
            total_cost += GPU_TIERS[tier_name].cost_per_hr * tp
    for tier_name, count in decode_counts.items():
        if count <= 0:
            continue
        tp = role_tp_for_tier(GPU_TIERS[tier_name], 'decode', model)
        for _ in range(count):
            d_reps.append(ReplicaState(replica_id=rid, tier=tier_name, role="decode", tp=tp))
            rid += 1
            total_cost += GPU_TIERS[tier_name].cost_per_hr * tp
    return p_reps, d_reps, total_cost


def run_hetero_pd_simulation(
    label: str,
    prefill_counts: Dict[str, int],
    decode_counts: Dict[str, int],
    router: BaseRouter,
    workloads: Sequence[WorkloadClass],
    model: ModelSpec = DEFAULT_MODEL,
    pipelined_kv: bool = True,
    duration_s: float = 60.0,
    seed: int = 42,
) -> SimulationSummary:
    """Run deterministic discrete-event heterogeneous disaggregated PD simulation."""
    p_reps, d_reps, active_cost_per_hr = build_replicas(prefill_counts, decode_counts, model)
    trace = generate_workload_trace(workloads, duration_s=duration_s, seed=seed)

    # Event heap: (timestamp_ms, event_type_order, seq_no, req)
    # event_type_order: 0 = DECODE_DONE (free resources first), 1 = KV_DONE, 2 = ARRIVAL
    heap: List[Tuple[float, int, int, SimRequest]] = []
    seq_no = 0
    for req in trace:
        heapq.heappush(heap, (req.arrival_ms, 2, seq_no, req))
        seq_no += 1

    # Track per-decode-replica waiting queue when VRAM is temporarily full
    decode_wait_queues: Dict[int, List[SimRequest]] = {d.replica_id: [] for d in d_reps}
    completed: List[SimRequest] = []

    def admit_to_decode(now_ms: float, req: SimRequest, d: ReplicaState) -> None:
        nonlocal seq_no
        d_tier = GPU_TIERS[d.tier]
        req_kv = (req.prompt_len + req.output_len) * model.kv_gb_per_token
        d.active_seqs += 1
        d.active_kv_gb += req_kv
        d.active_ctx_sum += req.prompt_len + req.output_len // 2

        avg_ctx = max(1, int(d.active_ctx_sum / d.active_seqs))
        tpot = decode_step_latency_ms(d_tier, d.tp, d.active_seqs, avg_ctx, model)
        # First decode token completes TTFT
        req.ttft_ms = (now_ms - req.arrival_ms) + tpot
        req.tpot_ms = tpot
        decode_dur = tpot * max(1, req.output_len - 1)
        req.decode_done_ms = now_ms + tpot + decode_dur
        req.slo_met = (req.ttft_ms <= req.ttft_slo_ms) and (req.tpot_ms <= req.tpot_slo_ms)
        heapq.heappush(heap, (req.decode_done_ms, 0, seq_no, req))
        seq_no += 1

    while heap:
        now_ms, ev_type, _s, req = heapq.heappop(heap)
        if ev_type == 2:
            # ARRIVAL: select (Prefill, Decode) pair
            p, d = router.select_pair(
                now_ms,
                req.prompt_len,
                req.output_len,
                req.ttft_slo_ms,
                req.tpot_slo_ms,
                p_reps,
                d_reps,
                model,
            )
            req.p_replica = p
            req.d_replica = d

            # Prefill queueing + compute
            p_start = max(now_ms, p.busy_until_ms)
            p_comp = prefill_latency_ms(GPU_TIERS[p.tier], p.tp, req.prompt_len, model)
            p_end = p_start + p_comp
            p.busy_until_ms = p_end
            req.prefill_done_ms = p_end

            # Cross-tier KV transfer over shared egress/ingress NICs
            kv_raw = kv_transfer_latency_ms(
                req.prompt_len, p.tier, d.tier, model, pipelined=False, prefill_ms=p_comp
            )
            kv_eff = kv_transfer_latency_ms(
                req.prompt_len, p.tier, d.tier, model, pipelined=pipelined_kv, prefill_ms=p_comp
            )
            # Link serialization time uses raw transfer duration divided by parallel TP NICs
            nic_busy_dur = kv_raw / min(p.tp, d.tp)
            if pipelined_kv:
                # Pipelined starts when prefill starts (after first layer)
                link_start = max(p_start + p_comp / model.num_layers, p.link_busy_until_ms, d.link_busy_until_ms)
                link_end = link_start + nic_busy_dur
                kv_done = max(p_end + kv_eff - max(0.0, kv_raw - p_comp), link_end)
                # Ensure kv_done is at least p_end + small tail
                kv_done = max(p_end + kv_raw / model.num_layers, link_end)
                req.kv_wait_ms = max(0.0, link_start - (p_start + p_comp / model.num_layers))
            else:
                # Blocking: waits until prefill completes, then serializes on NIC
                link_start = max(p_end, p.link_busy_until_ms, d.link_busy_until_ms)
                link_end = link_start + nic_busy_dur
                kv_done = link_end
                req.kv_wait_ms = max(0.0, link_start - p_end)

            p.link_busy_until_ms = link_end
            d.link_busy_until_ms = link_end
            req.kv_xfer_ms = kv_done - p_end
            req.kv_done_ms = kv_done
            heapq.heappush(heap, (kv_done, 1, seq_no, req))
            seq_no += 1

        elif ev_type == 1:
            # KV_DONE: admit to decode if VRAM available, else queue on decode replica
            d = req.d_replica
            assert d is not None
            d_tier = GPU_TIERS[d.tier]
            req_kv = (req.prompt_len + req.output_len) * model.kv_gb_per_token
            free_vram = d.tp * d_tier.vram_gb * 0.92 - model.total_weight_gb - d.active_kv_gb
            if free_vram >= req_kv or d.active_seqs == 0:
                admit_to_decode(now_ms, req, d)
            else:
                decode_wait_queues[d.replica_id].append(req)

        elif ev_type == 0:
            # DECODE_DONE: release KV cache & admit queued decode requests
            d = req.d_replica
            assert d is not None
            req_kv = (req.prompt_len + req.output_len) * model.kv_gb_per_token
            d.active_seqs = max(0, d.active_seqs - 1)
            d.active_kv_gb = max(0.0, d.active_kv_gb - req_kv)
            d.active_ctx_sum = max(0, d.active_ctx_sum - (req.prompt_len + req.output_len // 2))
            completed.append(req)

            # Try admitting queued requests on this decode replica
            wq = decode_wait_queues[d.replica_id]
            d_tier = GPU_TIERS[d.tier]
            while wq:
                nxt = wq[0]
                nxt_kv = (nxt.prompt_len + nxt.output_len) * model.kv_gb_per_token
                free_vram = d.tp * d_tier.vram_gb * 0.92 - model.total_weight_gb - d.active_kv_gb
                if free_vram >= nxt_kv or d.active_seqs == 0:
                    wq.pop(0)
                    nxt.vram_stall_ms = now_ms - nxt.kv_done_ms
                    admit_to_decode(now_ms, nxt, d)
                else:
                    break

    n = len(completed)
    if n == 0:
        return SimulationSummary(
            label=label,
            num_requests=0,
            slo_attainment_pct=0.0,
            ttft_slo_pct=0.0,
            tpot_slo_pct=0.0,
            ttft_p50_ms=0.0,
            ttft_p99_ms=0.0,
            tpot_p50_ms=0.0,
            tpot_p99_ms=0.0,
            mean_kv_xfer_ms=0.0,
            goodput_tok_s=0.0,
            total_tok_s=0.0,
            active_cost_per_hr=active_cost_per_hr,
            cost_per_1m_goodput_tokens=float("inf"),
            goodput_per_dollar_s=0.0,
            per_workload_slo_pct={},
        )

    ttfts = np.array([r.ttft_ms for r in completed], dtype=np.float64)
    tpots = np.array([r.tpot_ms for r in completed], dtype=np.float64)
    kv_xfers = np.array([r.kv_xfer_ms for r in completed], dtype=np.float64)

    slo_hits = sum(1 for r in completed if r.slo_met)
    ttft_hits = sum(1 for r in completed if r.ttft_ms <= r.ttft_slo_ms)
    tpot_hits = sum(1 for r in completed if r.tpot_ms <= r.tpot_slo_ms)

    goodput_tokens = sum(r.output_len for r in completed if r.slo_met)
    total_tokens = sum(r.output_len for r in completed)

    goodput_tok_s = goodput_tokens / duration_s
    total_tok_s = total_tokens / duration_s

    if goodput_tok_s > 0:
        cost_per_1m = active_cost_per_hr / (goodput_tok_s * 3600.0 / 1e6)
        gp_per_dollar = goodput_tok_s / active_cost_per_hr
    else:
        cost_per_1m = float("inf")
        gp_per_dollar = 0.0

    per_w: Dict[str, float] = {}
    for w in workloads:
        w_reqs = [r for r in completed if r.workload_name == w.name]
        if w_reqs:
            per_w[w.name] = 100.0 * sum(1 for r in w_reqs if r.slo_met) / len(w_reqs)

    return SimulationSummary(
        label=label,
        num_requests=n,
        slo_attainment_pct=100.0 * slo_hits / n,
        ttft_slo_pct=100.0 * ttft_hits / n,
        tpot_slo_pct=100.0 * tpot_hits / n,
        ttft_p50_ms=float(np.percentile(ttfts, 50)),
        ttft_p99_ms=float(np.percentile(ttfts, 99)),
        tpot_p50_ms=float(np.percentile(tpots, 50)),
        tpot_p99_ms=float(np.percentile(tpots, 99)),
        mean_kv_xfer_ms=float(np.mean(kv_xfers)),
        goodput_tok_s=goodput_tok_s,
        total_tok_s=total_tok_s,
        active_cost_per_hr=active_cost_per_hr,
        cost_per_1m_goodput_tokens=cost_per_1m,
        goodput_per_dollar_s=gp_per_dollar,
        per_workload_slo_pct=per_w,
    )
