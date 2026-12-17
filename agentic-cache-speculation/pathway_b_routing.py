"""Pathway B: Discrete-Event Multi-Replica Simulator for Parrot Prefix Co-Location vs. Load-Imbalance Hot-Spotting.

Simulates M in {4, 8} GPU replicas with continuous-batching decode slots (max_batch=4),
compute-bound serialized prefill, and finite LRU KV prefix caches. Compares:
  1. round_robin:   Cyclic routing (ignores load and prefix cache)
  2. least_loaded:  Routes to replica with minimum estimated queue wait
  3. parrot_strict: Strict prefix-affinity routing (always routes to replica with
                    longest cached prefix match; ties broken by load)
  4. bounded_p2c:   Bounded-imbalance prefix-aware routing (evaluates power-of-two
                    random replicas + least-loaded + best cache-warm replica using
                    predicted TTFT = queue_wait + prefill_time(uncached_tokens),
                    naturally spilling over when wait_warm - wait_cold > prefill(hit))

Quantifies the exact arrival-rate threshold lambda* where strict prefix co-location
hot-spots a replica and degrades p99 TTFT relative to least-loaded and bounded-p2c.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import heapq
from typing import Dict, List, Optional, Tuple
import numpy as np

from models import H100_70B_BF16, HardwareProfile, spillover_wait_threshold


@dataclass
class AgentRequest:
    req_id: int
    dag_id: int
    role: str  # "coding_agent", "map", "reduce"
    prefix_key: str
    shared_prefix_len: int
    unique_suffix_len: int
    decode_tokens: int
    arrival_time: float
    priority: int = 0  # Lower value = higher priority (e.g. -1 for critical-path Reduce)


@dataclass
class RequestResult:
    req_id: int
    dag_id: int
    role: str
    replica_id: int
    arrival_time: float
    start_time: float
    first_token_time: float
    finish_time: float
    hit_tokens: int
    total_prompt_tokens: int

    @property
    def queue_wait(self) -> float:
        return self.start_time - self.arrival_time

    @property
    def ttft(self) -> float:
        return self.first_token_time - self.arrival_time

    @property
    def latency(self) -> float:
        return self.finish_time - self.arrival_time


class ReplicaState:
    """Single GPU replica with finite LRU KV prefix cache and continuous-batching slots.

    Models compute-bound serialized prefill (`prefill_free_at`) paired with
    memory-bound batched decode (`max_batch_size` concurrent decode slots).
    """

    def __init__(self, replica_id: int, hw: HardwareProfile, max_batch_size: int = 4):
        self.replica_id = replica_id
        self.hw = hw
        self.max_batch_size = max_batch_size
        # LRU cache: prefix_key -> cached_token_length
        self.kv_cache: OrderedDict[str, int] = OrderedDict()
        self.kv_used_tokens: int = 0
        # Compute-bound prefill engine free timestamp
        self.prefill_free_at: float = 0.0
        # Min-heap of decode slot completion times (length == max_batch_size)
        self.slot_free_times: List[float] = [0.0] * max_batch_size
        heapq.heapify(self.slot_free_times)
        # Accounting
        self.busy_gpu_sec: float = 0.0
        self.requests_served: int = 0
        self.total_hit_tokens: int = 0
        self.total_prompt_tokens: int = 0
        # Active queue (for priority scheduling in Pathway B / D)
        self.pending_queue: List[Tuple[int, float, int, object]] = []
        self.active_count: int = 0

    def get_hit_tokens(self, prefix_key: str, shared_prefix_len: int) -> int:
        if prefix_key in self.kv_cache:
            return min(self.kv_cache[prefix_key], shared_prefix_len)
        return 0

    def touch_cache(self, prefix_key: str, tokens: int) -> None:
        if tokens <= 0:
            return
        if prefix_key in self.kv_cache:
            old = self.kv_cache[prefix_key]
            new_val = max(old, tokens)
            self.kv_used_tokens += new_val - old
            self.kv_cache[prefix_key] = new_val
            self.kv_cache.move_to_end(prefix_key)
        else:
            self.kv_cache[prefix_key] = tokens
            self.kv_used_tokens += tokens

        while self.kv_used_tokens > self.hw.kv_capacity_tokens and len(self.kv_cache) > 1:
            _, evicted_toks = self.kv_cache.popitem(last=False)
            self.kv_used_tokens -= evicted_toks

    def estimated_queue_wait(self, now: float) -> float:
        """Estimated wait before a newly arriving request can start prefill."""
        earliest_slot = self.slot_free_times[0]
        ready_at = max(self.prefill_free_at, earliest_slot)
        return max(0.0, ready_at - now)

    def schedule_request(
        self,
        now: float,
        prefix_key: str,
        shared_prefix_len: int,
        unique_suffix_len: int,
        decode_tokens: int,
        extra_comp_sec: float = 0.0,
    ) -> Tuple[float, float, float, int, float]:
        """Admit and schedule a request on this replica.

        Returns:
            (start_time, first_token_time, finish_time, hit_tokens, gpu_service_sec)
        """
        earliest_slot = heapq.heappop(self.slot_free_times)
        start_time = max(now, self.prefill_free_at, earliest_slot)

        hit = self.get_hit_tokens(prefix_key, shared_prefix_len)
        total_prompt = shared_prefix_len + unique_suffix_len
        uncached = total_prompt - hit

        prefill_sec = self.hw.prefill_time(uncached, cached_prefix=hit)
        # Count active concurrent decodes at start_time for realistic HBM bandwidth contention
        concurrent_active = sum(1 for t in self.slot_free_times if t > start_time)
        contention_factor = 1.0 + 0.08 * concurrent_active
        decode_sec = self.hw.decode_time(decode_tokens, total_prompt) * contention_factor

        first_token_time = start_time + extra_comp_sec + prefill_sec
        finish_time = first_token_time + decode_sec

        self.prefill_free_at = first_token_time
        heapq.heappush(self.slot_free_times, finish_time)

        # Update KV cache & metrics
        self.touch_cache(prefix_key, total_prompt + decode_tokens)
        # Marginal GPU-seconds: prefill is full-GPU; decode shares GPU across concurrent batch
        marginal_gpu_sec = prefill_sec + decode_sec / (1.0 + concurrent_active)
        self.busy_gpu_sec += marginal_gpu_sec
        self.requests_served += 1
        self.total_hit_tokens += hit
        self.total_prompt_tokens += total_prompt

        return start_time, first_token_time, finish_time, hit, marginal_gpu_sec


def generate_workload(
    num_dags: int,
    arrival_rate: float,
    workload_type: str = "coding_zipf",
    zipf_alpha: float = 1.05,
    num_repos: int = 64,
    seed: int = 42,
) -> Tuple[List[AgentRequest], Dict[int, List[int]], Dict[int, AgentRequest]]:
    """Generate multi-agent coding or Map-Reduce DAG arrivals."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_repos + 1, dtype=float)
    probs = (1.0 / (ranks**zipf_alpha)) if zipf_alpha > 0 else np.ones(num_repos)
    probs /= probs.sum()

    initial_requests: List[AgentRequest] = []
    dag_map_children: Dict[int, List[int]] = {}
    dag_reduce_templates: Dict[int, AgentRequest] = {}

    req_counter = 0
    t = 0.0

    for dag_id in range(num_dags):
        t += rng.exponential(1.0 / arrival_rate)
        repo_idx = int(rng.choice(num_repos, p=probs))
        prefix_key = f"repo_{repo_idx}"

        if workload_type == "coding_zipf":
            # Multi-agent coding DAG: 4 sub-agents sharing 12K repo context
            shared_len = int(rng.integers(10_000, 14_000))
            n_agents = 4
            for k in range(n_agents):
                req_arr = t + k * 0.020
                initial_requests.append(
                    AgentRequest(
                        req_id=req_counter,
                        dag_id=dag_id,
                        role="coding_agent",
                        prefix_key=prefix_key,
                        shared_prefix_len=shared_len,
                        unique_suffix_len=int(rng.integers(512, 1_536)),
                        decode_tokens=int(rng.integers(128, 300)),
                        arrival_time=req_arr,
                        priority=0,
                    )
                )
                req_counter += 1

        elif workload_type == "mapreduce":
            # Map-Reduce DAG: 6 parallel Map calls sharing 12K doc prefix + 1 Reduce barrier
            shared_len = 12_288
            n_maps = 6
            map_ids = []
            for k in range(n_maps):
                initial_requests.append(
                    AgentRequest(
                        req_id=req_counter,
                        dag_id=dag_id,
                        role="map",
                        prefix_key=prefix_key,
                        shared_prefix_len=shared_len,
                        unique_suffix_len=int(rng.integers(512, 1_024)),
                        decode_tokens=int(rng.integers(128, 256)),
                        arrival_time=t + k * 0.005,
                        priority=0,
                    )
                )
                map_ids.append(req_counter)
                req_counter += 1
            dag_map_children[dag_id] = map_ids
            dag_reduce_templates[dag_id] = AgentRequest(
                req_id=req_counter,
                dag_id=dag_id,
                role="reduce",
                prefix_key=prefix_key,
                shared_prefix_len=shared_len,
                unique_suffix_len=2_048,
                decode_tokens=256,
                arrival_time=0.0,
                priority=-1,
            )
            req_counter += 1
        else:
            raise ValueError(f"Unknown workload_type: {workload_type}")

    initial_requests.sort(key=lambda r: r.arrival_time)
    return initial_requests, dag_map_children, dag_reduce_templates


def simulate_cluster(
    num_replicas: int,
    policy: str,
    arrival_rate: float,
    num_dags: int = 160,
    workload_type: str = "coding_zipf",
    zipf_alpha: float = 1.05,
    num_repos: int = 64,
    hw: HardwareProfile = H100_70B_BF16,
    max_batch_size: int = 4,
    imbalance_cap_sec: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Run discrete-event simulation of M GPU replicas under the specified routing policy."""
    rng = np.random.default_rng(seed + 101)
    replicas = [ReplicaState(i, hw, max_batch_size=max_batch_size) for i in range(num_replicas)]
    init_reqs, dag_map_children, dag_reduce_templates = generate_workload(
        num_dags=num_dags,
        arrival_rate=arrival_rate,
        workload_type=workload_type,
        zipf_alpha=zipf_alpha,
        num_repos=num_repos,
        seed=seed,
    )

    # Event heap: (event_time, event_seq, event_type, payload)
    # event_type: 0 = ARRIVAL, 1 = FINISH
    events: List[Tuple[float, int, int, object]] = []
    ev_seq = 0
    for req in init_reqs:
        heapq.heappush(events, (req.arrival_time, ev_seq, 0, req))
        ev_seq += 1

    rr_cursor = 0
    results: List[RequestResult] = []
    dag_remaining_maps: Dict[int, int] = {d: len(ids) for d, ids in dag_map_children.items()}
    dag_start_times: Dict[int, float] = {}
    dag_end_times: Dict[int, float] = {}

    def select_replica(req: AgentRequest, now: float) -> int:
        nonlocal rr_cursor
        if policy == "round_robin":
            chosen = rr_cursor % num_replicas
            rr_cursor += 1
            return chosen

        if policy == "least_loaded":
            return min(range(num_replicas), key=lambda i: (replicas[i].estimated_queue_wait(now), i))

        if policy == "parrot_strict":
            best_hit = max(r.get_hit_tokens(req.prefix_key, req.shared_prefix_len) for r in replicas)
            if best_hit > 0:
                warm = [
                    i
                    for i, r in enumerate(replicas)
                    if r.get_hit_tokens(req.prefix_key, req.shared_prefix_len) == best_hit
                ]
                return min(warm, key=lambda i: (replicas[i].estimated_queue_wait(now), i))
            return min(range(num_replicas), key=lambda i: (replicas[i].estimated_queue_wait(now), i))

        if policy == "bounded_p2c":
            candidates = set(rng.choice(num_replicas, size=min(2, num_replicas), replace=False).tolist())
            least_idx = min(range(num_replicas), key=lambda i: replicas[i].estimated_queue_wait(now))
            candidates.add(least_idx)

            best_warm_idx = max(
                range(num_replicas),
                key=lambda i: (
                    replicas[i].get_hit_tokens(req.prefix_key, req.shared_prefix_len),
                    -replicas[i].estimated_queue_wait(now),
                ),
            )
            candidates.add(best_warm_idx)

            min_wait = replicas[least_idx].estimated_queue_wait(now)

            def predicted_ttft(idx: int) -> float:
                r = replicas[idx]
                w = r.estimated_queue_wait(now)
                hit = r.get_hit_tokens(req.prefix_key, req.shared_prefix_len)
                uncached = (req.shared_prefix_len - hit) + req.unique_suffix_len
                if imbalance_cap_sec is not None and (w - min_wait) > imbalance_cap_sec:
                    return w + hw.prefill_time(uncached, cached_prefix=hit) + 1e3
                return w + hw.prefill_time(uncached, cached_prefix=hit)

            return min(candidates, key=lambda i: (predicted_ttft(i), i))

        raise ValueError(f"Unknown policy: {policy}")

    while events:
        now, _, ev_type, payload = heapq.heappop(events)
        if ev_type == 0:
            req: AgentRequest = payload  # type: ignore[assignment]
            if req.dag_id not in dag_start_times:
                dag_start_times[req.dag_id] = req.arrival_time

            rep_idx = select_replica(req, now)
            rep = replicas[rep_idx]
            start_t, first_tok_t, finish_t, hit, _ = rep.schedule_request(
                now=now,
                prefix_key=req.prefix_key,
                shared_prefix_len=req.shared_prefix_len,
                unique_suffix_len=req.unique_suffix_len,
                decode_tokens=req.decode_tokens,
            )
            res = RequestResult(
                req_id=req.req_id,
                dag_id=req.dag_id,
                role=req.role,
                replica_id=rep_idx,
                arrival_time=req.arrival_time,
                start_time=start_t,
                first_token_time=first_tok_t,
                finish_time=finish_t,
                hit_tokens=hit,
                total_prompt_tokens=req.shared_prefix_len + req.unique_suffix_len,
            )
            heapq.heappush(events, (finish_t, ev_seq, 1, res))
            ev_seq += 1
        else:
            res = payload  # type: ignore[assignment]
            results.append(res)
            dag_end_times[res.dag_id] = max(dag_end_times.get(res.dag_id, 0.0), res.finish_time)

            if res.role == "map" and res.dag_id in dag_remaining_maps:
                dag_remaining_maps[res.dag_id] -= 1
                if dag_remaining_maps[res.dag_id] == 0:
                    red_tpl = dag_reduce_templates[res.dag_id]
                    red_req = AgentRequest(
                        req_id=red_tpl.req_id,
                        dag_id=red_tpl.dag_id,
                        role=red_tpl.role,
                        prefix_key=red_tpl.prefix_key,
                        shared_prefix_len=red_tpl.shared_prefix_len,
                        unique_suffix_len=red_tpl.unique_suffix_len,
                        decode_tokens=red_tpl.decode_tokens,
                        arrival_time=now,
                        priority=red_tpl.priority,
                    )
                    heapq.heappush(events, (now, ev_seq, 0, red_req))
                    ev_seq += 1

    ttfts = np.array([r.ttft for r in results])
    dag_latencies = np.array([dag_end_times[d] - dag_start_times[d] for d in dag_start_times])
    total_gpu_sec = sum(r.busy_gpu_sec for r in replicas)
    total_hits = sum(r.total_hit_tokens for r in replicas)
    total_prompts = sum(r.total_prompt_tokens for r in replicas)
    cache_hit_rate = total_hits / max(1, total_prompts)

    busy_arr = np.array([r.busy_gpu_sec for r in replicas])
    load_imbalance_ratio = float(busy_arr.max() / max(1e-9, busy_arr.mean()))
    makespan = max(r.finish_time for r in results) - min(r.arrival_time for r in results)
    cluster_util = total_gpu_sec / max(1e-9, makespan * num_replicas)

    return {
        "policy": policy,
        "num_replicas": num_replicas,
        "arrival_rate_dag_s": arrival_rate,
        "workload_type": workload_type,
        "p50_ttft_ms": round(float(np.percentile(ttfts, 50) * 1e3), 2),
        "p95_ttft_ms": round(float(np.percentile(ttfts, 95) * 1e3), 2),
        "p99_ttft_ms": round(float(np.percentile(ttfts, 99) * 1e3), 2),
        "p50_dag_sec": round(float(np.percentile(dag_latencies, 50)), 3),
        "p99_dag_sec": round(float(np.percentile(dag_latencies, 99)), 3),
        "cache_hit_rate_pct": round(100.0 * cache_hit_rate, 2),
        "total_gpu_sec": round(float(total_gpu_sec), 2),
        "load_imbalance_max_over_mean": round(load_imbalance_ratio, 3),
        "cluster_utilization": round(float(cluster_util), 3),
        "num_requests": len(results),
    }


def run_pathway_b_experiments() -> Dict[str, object]:
    """Sweep arrival rates across 8-replica coding and 4-replica map-reduce workloads."""
    policies = ["round_robin", "least_loaded", "parrot_strict", "bounded_p2c"]

    # 1. Coding Zipfian workload on 8 replicas (64 repos -> 768K working set > 256K/replica KV, fits in 2M cluster)
    # Sweep DAG arrival rate: 0.25 -> 1.60 DAG/s (1.0 -> 6.4 req/s across 8x4 = 32 decode slots)
    coding_rates = [0.08, 0.16, 0.25, 0.45, 0.70, 1.00, 1.30, 1.55]
    coding_sweep = []
    for lam in coding_rates:
        row = {"arrival_rate_dag_s": lam, "req_per_sec": round(lam * 4, 2)}
        for pol in policies:
            row[pol] = simulate_cluster(
                num_replicas=8,
                policy=pol,
                arrival_rate=lam,
                num_dags=160,
                workload_type="coding_zipf",
                zipf_alpha=1.05,
                num_repos=64,
                seed=42,
            )
        coding_sweep.append(row)

    crossover_vs_least_loaded = None
    crossover_vs_bounded = None
    for row in coding_sweep:
        ps = row["parrot_strict"]["p99_ttft_ms"]
        ll = row["least_loaded"]["p99_ttft_ms"]
        bp = row["bounded_p2c"]["p99_ttft_ms"]
        if crossover_vs_least_loaded is None and ps > ll:
            crossover_vs_least_loaded = {
                "arrival_rate_dag_s": row["arrival_rate_dag_s"],
                "req_per_sec": row["req_per_sec"],
                "parrot_p99_ttft_ms": ps,
                "least_loaded_p99_ttft_ms": ll,
                "bounded_p2c_p99_ttft_ms": bp,
            }
        if crossover_vs_bounded is None and ps > bp * 1.15:
            crossover_vs_bounded = {
                "arrival_rate_dag_s": row["arrival_rate_dag_s"],
                "req_per_sec": row["req_per_sec"],
                "parrot_p99_ttft_ms": ps,
                "bounded_p2c_p99_ttft_ms": bp,
            }

    # 2. Map-Reduce workload on 4 replicas (each DAG = 6 Maps + 1 Reduce = 7 reqs)
    mr_rates = [0.10, 0.20, 0.30, 0.40]
    mapreduce_sweep = []
    for lam in mr_rates:
        row = {"arrival_rate_dag_s": lam, "req_per_sec": round(lam * 7, 2)}
        for pol in policies:
            row[pol] = simulate_cluster(
                num_replicas=4,
                policy=pol,
                arrival_rate=lam,
                num_dags=100,
                workload_type="mapreduce",
                zipf_alpha=1.00,
                num_repos=32,
                seed=77,
            )
        mapreduce_sweep.append(row)

    w_spill_12k_sec = spillover_wait_threshold(hit_tokens=12_000, new_tokens=1_024, hw=H100_70B_BF16)

    return {
        "analytical_spillover_threshold_12k_ms": round(w_spill_12k_sec * 1e3, 1),
        "coding_8rep_sweep": coding_sweep,
        "crossover_parrot_worse_than_least_loaded": crossover_vs_least_loaded,
        "crossover_parrot_worse_than_bounded_p2c": crossover_vs_bounded,
        "mapreduce_4rep_sweep": mapreduce_sweep,
    }


if __name__ == "__main__":
    import json
    res = run_pathway_b_experiments()
    print(json.dumps(res["crossover_parrot_worse_than_least_loaded"], indent=2))
    for row in res["coding_8rep_sweep"]:
        print(
            f"req/s={row['req_per_sec']:4.2f} | "
            f"LL={row['least_loaded']['p99_ttft_ms']:7.1f}ms ({row['least_loaded']['cache_hit_rate_pct']:4.1f}%) | "
            f"Parrot={row['parrot_strict']['p99_ttft_ms']:8.1f}ms ({row['parrot_strict']['cache_hit_rate_pct']:4.1f}%, imb={row['parrot_strict']['load_imbalance_max_over_mean']:.2f}) | "
            f"P2C={row['bounded_p2c']['p99_ttft_ms']:7.1f}ms ({row['bounded_p2c']['cache_hit_rate_pct']:4.1f}%, imb={row['bounded_p2c']['load_imbalance_max_over_mean']:.2f})"
        )
