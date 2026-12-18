"""Semantic tool-result caching vs. exact-key TTL caching on Zipfian workloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class CacheSimResult:
    policy: str
    threshold: float
    ttl_s: float
    total_hit_rate: float
    true_positive_hit_rate: float
    false_positive_hit_rate: float
    stale_hit_rate: float
    per_call_error_rate: float
    empirical_dag_error_rate: float
    analytical_dag_error_rate: float
    mean_tool_latency_ms: float
    p99_tool_latency_ms: float
    effective_dag_latency_ms: float


def dag_silent_error_prob(per_call_error_rate: float, num_tools: int) -> float:
    """Exact compounding probability of at least one silent corrupted tool result
    across an M-tool DAG: P_err = 1 - (1 - eps)^M.
    """
    eps = min(max(per_call_error_rate, 0.0), 1.0)
    return 1.0 - ((1.0 - eps) ** num_tools)


def effective_dag_latency_with_rework(mean_dag_ms: float, dag_error_prob: float) -> float:
    """Expected latency to achieve an uncorrupted DAG completion when silent errors
    require full re-execution: T_eff = T_dag / (1 - P_err).
    """
    if dag_error_prob >= 0.999999:
        return float("inf")
    return mean_dag_ms / (1.0 - dag_error_prob)


def exact_cached_latency_ms(lookup_ms: float, hit_rate: float, mean_tool_ms: float) -> float:
    """Exact expected tool latency under a cache with hit rate H:
    E[T] = t_lookup + (1 - H) * E[T_tool].
    """
    return lookup_ms + (1.0 - hit_rate) * mean_tool_ms


def _generate_zipf_embedding_workload(
    n_intents: int = 80,
    n_clusters: int = 16,
    embed_dim: int = 32,
    n_dags: int = 600,
    tools_per_dag: int = 6,
    zipf_s: float = 1.1,
    paraphrase_angular_std: float = 0.24,
    inter_intent_angular_std: float = 0.44,
    n_surface_phrasings: int = 6,
    arrival_rate_rps: float = 4.0,
    state_mutation_rate_per_s: float = 0.00025,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    """Generate a deterministic Zipfian tool-call stream with realistic hypersphere geometry.

    Angular perturbations are scaled by 1/sqrt(embed_dim) so cosine similarities are
    dimension-invariant:
      - Same-intent paraphrases have cosine similarity ~0.92-0.98.
      - Distinct intents in the same semantic cluster (e.g., different entity/date arguments
        for the same tool) have cosine similarity ~0.76-0.88.
    """
    rng = np.random.default_rng(seed)
    inv_sqrt_d = 1.0 / math.sqrt(embed_dim)

    # Cluster centers on unit hypersphere
    centers = rng.normal(size=(n_clusters, embed_dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    # Canonical intent embeddings perturbed around cluster centers
    intent_vecs = np.zeros((n_intents, embed_dim), dtype=float)
    for i in range(n_intents):
        c = centers[i % n_clusters]
        v = c + rng.normal(scale=inter_intent_angular_std * inv_sqrt_d, size=embed_dim)
        intent_vecs[i] = v / np.linalg.norm(v)

    # Zipfian probabilities over canonical intents
    ranks = np.arange(1, n_intents + 1, dtype=float)
    probs = ranks ** (-zipf_s)
    probs /= probs.sum()

    n_calls = n_dags * tools_per_dag
    intent_ids = rng.choice(n_intents, size=n_calls, p=probs)

    # Exact-key variant ID (each intent has multiple surface phrasings; exact cache only matches identical phrasing)
    phrasing_ids = rng.integers(0, n_surface_phrasings, size=n_calls)
    exact_keys = intent_ids * n_surface_phrasings + phrasing_ids

    # Query embeddings = canonical intent + paraphrase angular perturbation
    noise = rng.normal(scale=paraphrase_angular_std * inv_sqrt_d, size=(n_calls, embed_dim))
    query_vecs = intent_vecs[intent_ids] + noise
    query_vecs /= np.linalg.norm(query_vecs, axis=1, keepdims=True)

    # Timestamps (seconds) and per-intent mutation versions (Poisson state mutations)
    dt_s = rng.exponential(scale=1.0 / arrival_rate_rps, size=n_calls)
    timestamps_s = np.cumsum(dt_s)
    total_time_s = float(timestamps_s[-1])

    state_versions = np.zeros(n_calls, dtype=int)
    intent_last_t = np.zeros(n_intents, dtype=float)
    intent_ver = np.zeros(n_intents, dtype=int)
    for idx in range(n_calls):
        iid = int(intent_ids[idx])
        elapsed = timestamps_s[idx] - intent_last_t[iid]
        n_mut = rng.poisson(lam=max(0.0, state_mutation_rate_per_s * elapsed))
        intent_ver[iid] += n_mut
        intent_last_t[iid] = timestamps_s[idx]
        state_versions[idx] = intent_ver[iid]

    # Heavy-tail tool execution latency (Pareto, mean 250ms, alpha=2.2, min=50ms)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n_calls)
    scale = (250.0 - 50.0) * (2.2 - 1.0)
    tool_latencies_ms = 50.0 + scale * ((1.0 - u) ** (-1.0 / 2.2) - 1.0)

    return {
        "intent_ids": intent_ids,
        "exact_keys": exact_keys,
        "query_vecs": query_vecs,
        "timestamps_s": timestamps_s,
        "state_versions": state_versions,
        "tool_latencies_ms": tool_latencies_ms,
        "n_dags": np.array([n_dags]),
        "tools_per_dag": np.array([tools_per_dag]),
        "total_time_s": np.array([total_time_s]),
    }


def simulate_cache_policy(
    workload: Dict[str, np.ndarray],
    policy: str = "semantic",
    threshold: float = 0.92,
    ttl_s: float = 90.0,
    lookup_ms: float = 4.0,
    llm_dag_overhead_ms: float = 400.0,
    max_entries: int = 256,
) -> CacheSimResult:
    """Evaluate a caching policy on a Zipfian multi-step DAG tool-call stream.

    Policies:
      - 'no_cache': Always executes the tool (lookup_ms = 0).
      - 'exact_ttl': Exact-key hash cache with TTL expiration.
      - 'semantic': Cosine-similarity vector cache with threshold `threshold` and TTL `ttl_s`.
    """
    intent_ids = workload["intent_ids"]
    exact_keys = workload["exact_keys"]
    query_vecs = workload["query_vecs"]
    timestamps_s = workload["timestamps_s"]
    state_versions = workload["state_versions"]
    tool_latencies_ms = workload["tool_latencies_ms"]
    n_dags = int(workload["n_dags"][0])
    tools_per_dag = int(workload["tools_per_dag"][0])
    n_calls = len(intent_ids)

    eff_lookup = 0.0 if policy == "no_cache" else lookup_ms

    exact_store: Dict[int, Tuple[int, int, float]] = {}

    sem_vecs = np.zeros((max_entries, query_vecs.shape[1]), dtype=float)
    sem_intents = np.zeros(max_entries, dtype=int)
    sem_vers = np.zeros(max_entries, dtype=int)
    sem_times = np.full(max_entries, -1e9, dtype=float)
    sem_count = 0
    sem_cursor = 0

    tp_hits = 0
    fp_hits = 0
    stale_hits = 0
    latencies = np.zeros(n_calls, dtype=float)
    call_errors = np.zeros(n_calls, dtype=bool)

    for idx in range(n_calls):
        t = float(timestamps_s[idx])
        iid = int(intent_ids[idx])
        ver = int(state_versions[idx])
        ekey = int(exact_keys[idx])
        qvec = query_vecs[idx]
        t_tool = float(tool_latencies_ms[idx])

        hit = False
        hit_intent = -1
        hit_ver = -1

        if policy == "exact_ttl":
            entry = exact_store.get(ekey)
            if entry is not None and (t - entry[2]) <= ttl_s:
                hit = True
                hit_intent, hit_ver, _ = entry
            else:
                exact_store[ekey] = (iid, ver, t)
        elif policy == "semantic":
            if sem_count > 0:
                valid_mask = (t - sem_times[:sem_count]) <= ttl_s
                if np.any(valid_mask):
                    sims = sem_vecs[:sem_count] @ qvec
                    sims = np.where(valid_mask, sims, -2.0)
                    best_i = int(np.argmax(sims))
                    if sims[best_i] >= threshold:
                        hit = True
                        hit_intent = int(sem_intents[best_i])
                        hit_ver = int(sem_vers[best_i])
            if not hit:
                slot = sem_cursor % max_entries
                sem_vecs[slot] = qvec
                sem_intents[slot] = iid
                sem_vers[slot] = ver
                sem_times[slot] = t
                sem_cursor += 1
                sem_count = min(max_entries, sem_count + 1)
        elif policy != "no_cache":
            raise ValueError(f"Unknown cache policy: {policy}")

        if hit:
            latencies[idx] = eff_lookup
            if hit_intent != iid:
                fp_hits += 1
                call_errors[idx] = True
            elif hit_ver != ver:
                stale_hits += 1
                tp_hits += 1
                call_errors[idx] = True
            else:
                tp_hits += 1
        else:
            latencies[idx] = eff_lookup + t_tool

    dag_errors = call_errors.reshape(n_dags, tools_per_dag).any(axis=1)
    dag_tool_sums = latencies.reshape(n_dags, tools_per_dag).sum(axis=1)
    mean_dag_ms = float(np.mean(dag_tool_sums) + llm_dag_overhead_ms)

    tot_hits = tp_hits + fp_hits
    hit_rate = tot_hits / n_calls
    tp_rate = tp_hits / n_calls
    fp_rate = fp_hits / n_calls
    stale_rate = stale_hits / n_calls
    eps = float(np.mean(call_errors))
    emp_dag_err = float(np.mean(dag_errors))
    ana_dag_err = dag_silent_error_prob(eps, tools_per_dag)
    eff_dag_ms = effective_dag_latency_with_rework(mean_dag_ms, emp_dag_err)

    return CacheSimResult(
        policy=policy,
        threshold=threshold,
        ttl_s=ttl_s,
        total_hit_rate=hit_rate,
        true_positive_hit_rate=tp_rate,
        false_positive_hit_rate=fp_rate,
        stale_hit_rate=stale_rate,
        per_call_error_rate=eps,
        empirical_dag_error_rate=emp_dag_err,
        analytical_dag_error_rate=ana_dag_err,
        mean_tool_latency_ms=float(np.mean(latencies)),
        p99_tool_latency_ms=float(np.percentile(latencies, 99)),
        effective_dag_latency_ms=eff_dag_ms,
    )


def sweep_semantic_thresholds(
    thresholds: List[float] = None,
    ttl_s: float = 90.0,
    seed: int = 123,
) -> Dict[str, CacheSimResult]:
    """Run no_cache, exact_ttl, and a cosine-threshold sweep on a shared deterministic workload."""
    if thresholds is None:
        thresholds = [0.78, 0.84, 0.88, 0.92, 0.95]
    wl = _generate_zipf_embedding_workload(seed=seed)
    results: Dict[str, CacheSimResult] = {
        "no_cache": simulate_cache_policy(wl, policy="no_cache", threshold=1.0, ttl_s=ttl_s),
        "exact_ttl": simulate_cache_policy(wl, policy="exact_ttl", threshold=1.0, ttl_s=ttl_s),
    }
    for th in thresholds:
        results[f"semantic_{th:.2f}"] = simulate_cache_policy(
            wl, policy="semantic", threshold=th, ttl_s=ttl_s
        )
    return results
