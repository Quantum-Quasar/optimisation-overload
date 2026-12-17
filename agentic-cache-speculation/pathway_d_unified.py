"""Pathway D: Unified Agentic Serving Controller (Combining Pathways A + B + C).

Discrete-event 8-replica continuous-batching multi-turn, multi-agent simulator
testing how routing (B), context compaction (A), and speculative tool execution (C)
interact end-to-end.

Compares:
  1. baseline:         least_loaded + no_compaction + serial_react
  2. naive_all:        parrot_strict + periodic_compaction(K=4, rho=0.5) + paste_always
                       (Demonstrates negative interference: hot-spotting + KV invalidation + wasted quota!)
  3. unified_optimal:  bounded_p2c + cache_aware_tail_compaction + paste_gated
  4. Ablations:        ablation_no_A, ablation_no_B, ablation_no_C

Measures end-to-end p50/p95/p99 task completion time, p99 TTFT, total GPU-seconds,
KV cache hit rate, and wasted tool quota.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Dict, List, Tuple
import numpy as np

from models import (
    H100_70B_BF16,
    HardwareProfile,
    compaction_breakeven_turns_gpu,
    paste_economic_breakeven_phit,
    paste_latency_breakeven_phit,
)
from pathway_b_routing import ReplicaState
from pathway_c_paste import (
    CODING_TOOLS,
    CODING_TRANSITIONS,
    RESEARCH_TOOLS,
    RESEARCH_TRANSITIONS,
    sample_trajectory,
)


@dataclass
class SessionState:
    session_id: int
    workflow: str  # "coding" or "research"
    prefix_key: str
    trajectory: List[str]
    turn_idx: int
    start_time: float
    current_prefix_len: int
    pending_tool_tokens: int
    prefix_version: int = 0
    total_tool_cost_usd: float = 0.0
    total_tool_calls: int = 0
    wasted_spec_calls: int = 0
    invalidations: int = 0
    prev_tool: str = "START"

    @property
    def cache_key(self) -> str:
        return f"{self.prefix_key}:v{self.prefix_version}"


@dataclass(frozen=True)
class ControllerConfig:
    name: str
    routing: str  # "least_loaded", "parrot_strict", "bounded_p2c"
    compaction: str  # "none", "naive_periodic", "cache_aware"
    tool_exec: str  # "serial_react", "paste_always", "paste_gated"


def simulate_unified(
    config: ControllerConfig,
    num_replicas: int = 8,
    num_sessions: int = 140,
    session_arrival_rate: float = 0.75,  # ~5.5 turns/s across 8x4 = 32 continuous-batching slots
    zipf_alpha: float = 1.05,
    num_shared_repos: int = 48,
    hw: HardwareProfile = H100_70B_BF16,
    max_batch_size: int = 4,
    seed: int = 42,
) -> Dict[str, object]:
    """Run unified end-to-end discrete-event simulation across M continuous-batching GPU replicas."""
    rng = np.random.default_rng(seed)
    replicas = [ReplicaState(i, hw, max_batch_size=max_batch_size) for i in range(num_replicas)]

    markov_top1: Dict[str, Dict[str, Tuple[str, float]]] = {}
    for wf_name, trans in [("coding", CODING_TRANSITIONS), ("research", RESEARCH_TRANSITIONS)]:
        markov_top1[wf_name] = {
            st: max(edges, key=lambda x: x[1]) for st, edges in trans.items()
        }

    ranks = np.arange(1, num_shared_repos + 1, dtype=float)
    repo_probs = 1.0 / (ranks**zipf_alpha)
    repo_probs /= repo_probs.sum()

    # Event heap: (time, seq, ev_type, payload)
    # ev_type: 0 = TURN_ARRIVAL, 1 = LLM_FINISH, 2 = TOOL_FINISH
    events: List[Tuple[float, int, int, object]] = []
    ev_seq = 0

    sessions: Dict[int, SessionState] = {}
    t = 0.0
    for sid in range(num_sessions):
        t += rng.exponential(1.0 / session_arrival_rate)
        wf = "coding" if (sid % 2 == 0) else "research"
        trans = CODING_TRANSITIONS if wf == "coding" else RESEARCH_TRANSITIONS
        traj = sample_trajectory(trans, rng, max_steps=12)
        while len(traj) < 5:
            traj.extend(sample_trajectory(trans, rng, max_steps=6))
        traj = traj[:12]

        repo_id = int(rng.choice(num_shared_repos, p=repo_probs))
        sess = SessionState(
            session_id=sid,
            workflow=wf,
            prefix_key=f"{wf}_repo_{repo_id}",
            trajectory=traj,
            turn_idx=0,
            start_time=t,
            current_prefix_len=10_240,
            pending_tool_tokens=512,
        )
        sessions[sid] = sess
        heapq.heappush(events, (t, ev_seq, 0, sid))
        ev_seq += 1

    all_ttfts: List[float] = []
    session_end_times: Dict[int, float] = {}
    comp_sec_per_tok = 1.5e-5  # LLMLingua-2 encoder

    def choose_replica(sess: SessionState, new_tokens: int, now: float) -> int:
        key = sess.cache_key
        if config.routing == "least_loaded":
            return min(range(num_replicas), key=lambda i: (replicas[i].estimated_queue_wait(now), i))

        if config.routing == "parrot_strict":
            best_hit = max(r.get_hit_tokens(key, sess.current_prefix_len) for r in replicas)
            if best_hit > 0:
                warm = [
                    i for i, r in enumerate(replicas)
                    if r.get_hit_tokens(key, sess.current_prefix_len) == best_hit
                ]
                return min(warm, key=lambda i: (replicas[i].estimated_queue_wait(now), i))
            return min(range(num_replicas), key=lambda i: (replicas[i].estimated_queue_wait(now), i))

        if config.routing == "bounded_p2c":
            candidates = set(rng.choice(num_replicas, size=min(2, num_replicas), replace=False).tolist())
            least_idx = min(range(num_replicas), key=lambda i: replicas[i].estimated_queue_wait(now))
            candidates.add(least_idx)
            best_warm = max(
                range(num_replicas),
                key=lambda i: (
                    replicas[i].get_hit_tokens(key, sess.current_prefix_len),
                    -replicas[i].estimated_queue_wait(now),
                ),
            )
            candidates.add(best_warm)

            def pred_ttft(idx: int) -> float:
                r = replicas[idx]
                w = r.estimated_queue_wait(now)
                hit = r.get_hit_tokens(key, sess.current_prefix_len)
                uncached = (sess.current_prefix_len - hit) + new_tokens
                return w + hw.prefill_time(uncached, cached_prefix=hit)

            return min(candidates, key=lambda i: (pred_ttft(i), i))

        raise ValueError(f"Unknown routing: {config.routing}")

    while events:
        now, _, ev_type, payload = heapq.heappop(events)

        if ev_type == 0:
            sid: int = payload  # type: ignore[assignment]
            sess = sessions[sid]
            remaining_turns = len(sess.trajectory) - sess.turn_idx
            decode_tokens = 224
            new_tokens = sess.pending_tool_tokens
            comp_sec = 0.0

            # Pathway A: Compaction Policy
            if config.compaction == "naive_periodic":
                if sess.turn_idx > 0 and (sess.turn_idx % 4 == 0):
                    comp_sec += sess.current_prefix_len * comp_sec_per_tok
                    sess.current_prefix_len = max(512, int(round(sess.current_prefix_len * 0.5)))
                    sess.prefix_version += 1
                    sess.invalidations += 1
            elif config.compaction == "cache_aware":
                # 1. Tail-only pruning of verbose incoming tool outputs (ZERO prefix invalidation)
                if new_tokens > 600:
                    comp_sec += new_tokens * comp_sec_per_tok
                    new_tokens = max(256, int(round(new_tokens * 0.35)))
                # 2. Only compact full prefix if near HBM capacity cliff OR large prefix with R > R*
                r_star = compaction_breakeven_turns_gpu(
                    rho=0.3,
                    prefix_len=sess.current_prefix_len,
                    decode_tokens=decode_tokens,
                    turn_delta=new_tokens + decode_tokens,
                    hw=hw,
                    compressor_sec_per_tok=comp_sec_per_tok,
                )
                near_cliff = sess.current_prefix_len > int(0.85 * hw.kv_capacity_tokens / 4)
                if sess.turn_idx > 0 and (
                    near_cliff
                    or (sess.current_prefix_len >= 20_480 and sess.invalidations == 0 and remaining_turns > r_star + 2)
                ):
                    comp_sec += sess.current_prefix_len * comp_sec_per_tok
                    sess.current_prefix_len = max(512, int(round(sess.current_prefix_len * 0.3)))
                    sess.prefix_version += 1
                    sess.invalidations += 1

            # Pathway B: Routing Policy
            rep_idx = choose_replica(sess, new_tokens, now)
            rep = replicas[rep_idx]
            start_t, first_tok_t, finish_t, _, _ = rep.schedule_request(
                now=now,
                prefix_key=sess.cache_key,
                shared_prefix_len=sess.current_prefix_len,
                unique_suffix_len=new_tokens,
                decode_tokens=decode_tokens,
                extra_comp_sec=comp_sec,
            )
            all_ttfts.append(first_tok_t - now)
            llm_turn_sec = finish_t - start_t
            new_prefix_len = sess.current_prefix_len + new_tokens + decode_tokens
            heapq.heappush(events, (finish_t, ev_seq, 1, (sid, new_prefix_len, llm_turn_sec)))
            ev_seq += 1

        elif ev_type == 1:
            # LLM_FINISH -> Pathway C Tool Execution Policy
            sid, new_prefix_len, llm_turn_sec = payload  # type: ignore[misc]
            sess = sessions[sid]
            sess.current_prefix_len = new_prefix_len
            tool_name = sess.trajectory[sess.turn_idx]
            tools_map = CODING_TOOLS if sess.workflow == "coding" else RESEARCH_TOOLS
            spec = tools_map[tool_name]
            t_tool = max(0.05, rng.lognormal(np.log(spec.mean_latency_sec), 0.25))

            pred_tool, markov_p = markov_top1[sess.workflow][sess.prev_tool]
            can_spec = (pred_tool != "FINISH") and (pred_tool in tools_map) and tools_map[pred_tool].read_only

            do_spec = False
            if config.tool_exec == "paste_always" and can_spec:
                do_spec = True
            elif config.tool_exec == "paste_gated" and can_spec:
                pred_spec = tools_map[pred_tool]
                p_lat = paste_latency_breakeven_phit(llm_turn_sec, pred_spec.mean_latency_sec, pred_spec.rollback_sec)
                p_econ = paste_economic_breakeven_phit(
                    llm_turn_sec,
                    pred_spec.mean_latency_sec,
                    pred_spec.api_cpu_cost_usd,
                    hw.gpu_cost_per_sec,
                    pred_spec.rollback_sec,
                )
                do_spec = markov_p >= max(p_lat, p_econ)

            if do_spec:
                pred_spec = tools_map[pred_tool]
                if pred_tool == tool_name:
                    tool_wait_after_llm = max(0.0, t_tool - llm_turn_sec)
                    sess.total_tool_cost_usd += spec.api_cpu_cost_usd
                    sess.total_tool_calls += 1
                else:
                    tool_wait_after_llm = pred_spec.rollback_sec + t_tool
                    sess.total_tool_cost_usd += pred_spec.api_cpu_cost_usd + spec.api_cpu_cost_usd
                    sess.total_tool_calls += 2
                    sess.wasted_spec_calls += 1
            else:
                tool_wait_after_llm = t_tool
                sess.total_tool_cost_usd += spec.api_cpu_cost_usd
                sess.total_tool_calls += 1

            sess.prev_tool = tool_name
            heapq.heappush(events, (now + tool_wait_after_llm, ev_seq, 2, sid))
            ev_seq += 1

        else:
            sid = payload  # type: ignore[assignment]
            sess = sessions[sid]
            sess.turn_idx += 1
            if sess.turn_idx >= len(sess.trajectory):
                session_end_times[sid] = now
            else:
                sess.pending_tool_tokens = int(rng.integers(768, 1_536))
                heapq.heappush(events, (now, ev_seq, 0, sid))
                ev_seq += 1

    comp_times = np.array([session_end_times[sid] - sessions[sid].start_time for sid in sessions])
    ttft_arr = np.array(all_ttfts)
    total_gpu_sec = sum(r.busy_gpu_sec for r in replicas)
    total_hits = sum(r.total_hit_tokens for r in replicas)
    total_prompts = sum(r.total_prompt_tokens for r in replicas)
    total_tool_calls = sum(s.total_tool_calls for s in sessions.values())
    wasted_calls = sum(s.wasted_spec_calls for s in sessions.values())
    total_tool_usd = sum(s.total_tool_cost_usd for s in sessions.values())
    total_invalidations = sum(s.invalidations for s in sessions.values())
    busy_arr = np.array([r.busy_gpu_sec for r in replicas])

    return {
        "policy": config.name,
        "p50_task_sec": round(float(np.percentile(comp_times, 50)), 2),
        "p95_task_sec": round(float(np.percentile(comp_times, 95)), 2),
        "p99_task_sec": round(float(np.percentile(comp_times, 99)), 2),
        "p99_ttft_ms": round(float(np.percentile(ttft_arr, 99) * 1e3), 1),
        "total_gpu_sec": round(float(total_gpu_sec), 1),
        "cache_hit_rate_pct": round(100.0 * total_hits / max(1, total_prompts), 2),
        "load_imbalance_max_over_mean": round(float(busy_arr.max() / max(1e-9, busy_arr.mean())), 3),
        "wasted_tool_quota_pct": round(100.0 * wasted_calls / max(1, total_tool_calls), 2),
        "total_tool_cost_usd": round(float(total_tool_usd), 3),
        "prefix_invalidations": total_invalidations,
    }


def run_pathway_d_experiments() -> Dict[str, object]:
    """Run unified controller + naive stack + ablations."""
    configs = [
        ControllerConfig("baseline", "least_loaded", "none", "serial_react"),
        ControllerConfig("naive_all", "parrot_strict", "naive_periodic", "paste_always"),
        ControllerConfig("unified_optimal", "bounded_p2c", "cache_aware", "paste_gated"),
        ControllerConfig("ablation_no_A", "bounded_p2c", "none", "paste_gated"),
        ControllerConfig("ablation_no_B", "least_loaded", "cache_aware", "paste_gated"),
        ControllerConfig("ablation_no_C", "bounded_p2c", "cache_aware", "serial_react"),
    ]
    results = []
    for cfg in configs:
        results.append(simulate_unified(cfg, num_replicas=8, num_sessions=140, session_arrival_rate=0.75, seed=42))

    base = results[0]
    for r in results:
        r["p50_speedup_vs_base"] = round(base["p50_task_sec"] / r["p50_task_sec"], 3)
        r["p99_speedup_vs_base"] = round(base["p99_task_sec"] / r["p99_task_sec"], 3)
        r["gpu_sec_reduction_pct"] = round(
            100.0 * (base["total_gpu_sec"] - r["total_gpu_sec"]) / base["total_gpu_sec"], 2
        )

    return {"unified_comparison": results}


if __name__ == "__main__":
    import json
    print(json.dumps(run_pathway_d_experiments(), indent=2))
