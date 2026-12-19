#!/usr/bin/env python3
"""Simulator for agent-tool-cache-semantic-memo.

Models a multi-turn coding/research agent fleet (2,400 tool calls) with
deterministic read-only tools, mutable-workspace code-search tools, short-TTL
CI-status tools, and non-idempotent write mutations. Evaluates two novel
semantic-hash + TTL + write-epoch memoization algorithms against three
falsified baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class FleetCacheConfig:
    num_calls: int = 2400
    num_modules: int = 6
    num_intents_per_tool: int = 30
    embed_dim: int = 24
    cache_lookup_ms: float = 1.2
    seed: int = 42


@dataclass(frozen=True)
class ToolCall:
    call_id: int
    timestamp_s: float
    tool: str
    module_id: int
    intent_id: int
    raw_key: str
    canonical_key: str
    embedding: np.ndarray
    is_mutation: bool
    true_result: str
    exec_latency_ms: float
    exec_cost_usd: float


@dataclass(frozen=True)
class CacheMetrics:
    name: str
    total_calls: int
    cache_hits: int
    hit_rate: float
    exact_correct_hits: int
    exact_hit_rate: float
    stale_hits: int
    workspace_stale_hits: int
    semantic_false_positives: int
    side_effect_violations: int
    total_latency_s: float
    total_cost_usd: float
    latency_reduction_pct: float
    cost_reduction_pct: float


TOOL_SPECS = {
    "docs_search": {"ttl": 1800.0, "lat_ms": 180.0, "cost": 0.0040, "mut": False, "workspace": False},
    "ast_grep": {"ttl": 300.0, "lat_ms": 140.0, "cost": 0.0025, "mut": False, "workspace": True},
    "ci_status": {"ttl": 25.0, "lat_ms": 220.0, "cost": 0.0030, "mut": False, "workspace": False},
    "write_file": {"ttl": 0.0, "lat_ms": 90.0, "cost": 0.0010, "mut": True, "workspace": True},
}


def generate_fleet_trace(cfg: FleetCacheConfig) -> List[ToolCall]:
    rng = np.random.default_rng(cfg.seed)
    d = cfg.embed_dim

    prototypes: Dict[Tuple[str, int], np.ndarray] = {}
    for tool in TOOL_SPECS:
        for iid in range(cfg.num_intents_per_tool):
            v = rng.standard_normal(d)
            v /= np.linalg.norm(v) + 1e-12
            prototypes[(tool, iid)] = v

    ranks = np.arange(1, cfg.num_intents_per_tool + 1, dtype=np.float64)
    zipf_p = 1.0 / (ranks ** 1.25)
    zipf_p /= zipf_p.sum()

    mod_ver = [0] * cfg.num_modules
    calls: List[ToolCall] = []
    t_now = 0.0

    tool_names = ["docs_search", "ast_grep", "ci_status", "write_file"]
    tool_probs = [0.46, 0.34, 0.12, 0.08]

    for cid in range(cfg.num_calls):
        t_now += float(rng.uniform(0.3, 1.5))
        tool = str(rng.choice(tool_names, p=tool_probs))
        spec = TOOL_SPECS[tool]
        mod_id = int(rng.integers(0, cfg.num_modules))
        iid = int(rng.choice(cfg.num_intents_per_tool, p=zipf_p))

        if spec["mut"]:
            mod_ver[mod_id] += 1
            true_res = f"wrote:m{mod_id}:v{mod_ver[mod_id]}:c{cid}"
        elif tool == "ast_grep":
            true_res = f"ast:m{mod_id}:i{iid}:v{mod_ver[mod_id]}"
        elif tool == "ci_status":
            ci_epoch = int(t_now // 40.0)
            true_res = f"ci:m{mod_id}:i{iid}:e{ci_epoch}"
        else:
            true_res = f"docs:i{iid}:v0"

        # Syntactic formatting / key-order variation breaks raw string caches ~85% of the time
        variant_tag = int(rng.integers(0, 14)) if rng.random() < 0.85 else 0
        raw_key = f"{tool}|m={mod_id}|i={iid}|fmt={variant_tag}"
        canon_key = f"{tool}|m={mod_id}|i={iid}"

        proto = prototypes[(tool, iid)]
        noise = rng.standard_normal(d)
        noise /= np.linalg.norm(noise) + 1e-12
        is_paraphrase = rng.random() < 0.60 and not spec["mut"]
        if is_paraphrase:
            canon_key = f"{tool}|m={mod_id}|p={cid}"
            emb = 0.97 * proto + 0.14 * noise
        else:
            emb = 0.99 * proto + 0.05 * noise
        emb /= np.linalg.norm(emb) + 1e-12

        calls.append(
            ToolCall(
                call_id=cid,
                timestamp_s=t_now,
                tool=tool,
                module_id=mod_id,
                intent_id=iid,
                raw_key=raw_key,
                canonical_key=canon_key,
                embedding=emb,
                is_mutation=bool(spec["mut"]),
                true_result=true_res,
                exec_latency_ms=float(spec["lat_ms"]),
                exec_cost_usd=float(spec["cost"]),
            )
        )
    return calls


def _simhash_bucket(emb: np.ndarray, hyperplanes: np.ndarray) -> int:
    bits = (hyperplanes @ emb) >= 0.0
    code = 0
    for b in bits:
        code = (code << 1) | int(b)
    return code


def run_cache_policy(
    name: str,
    mode: str,
    calls: List[ToolCall],
    cfg: FleetCacheConfig,
    baseline_lat_s: float,
    baseline_cost_usd: float,
) -> CacheMetrics:
    """Evaluate one agent tool-caching policy.

    Modes:
      - 'canonical_semhash_ttl': Novel Algo 1 — Canonical key + SimHash semantic memo + per-tool TTL + mutation bypass
      - 'epoch_versioned_semmemo': Novel Algo 2 — Algo 1 + write-barrier module epoch invalidation + 1-bit multi-probe
      - 'exact_string_nottl': Falsified F1 — Raw unnormalized string match, no TTL, no write invalidation
      - 'aggressive_unbounded_sem': Falsified F2 — Low cosine threshold (0.38), no TTL, caches mutations
      - 'no_cache': Falsified F3 — Direct execution baseline
    """
    rng = np.random.default_rng(cfg.seed * 19 + 3)
    hyperplanes = rng.standard_normal((5, cfg.embed_dim))

    exact_store: Dict[str, Tuple[str, float, int]] = {}
    sem_store: Dict[Tuple, List[Tuple[np.ndarray, str, float, int]]] = {}
    mod_epoch: Dict[int, int] = {m: 0 for m in range(cfg.num_modules)}

    hits = 0
    exact_correct = 0
    stale_hits = 0
    ws_stale_hits = 0
    sem_fp = 0
    side_effect_viol = 0
    total_lat_ms = 0.0
    total_cost = 0.0

    for c in calls:
        spec = TOOL_SPECS[c.tool]

        if mode == "no_cache":
            total_lat_ms += c.exec_latency_ms
            total_cost += c.exec_cost_usd
            continue

        if mode == "exact_string_nottl":
            if not c.is_mutation and c.raw_key in exact_store:
                res, _ts, cached_iid = exact_store[c.raw_key]
                hits += 1
                total_lat_ms += cfg.cache_lookup_ms
                if res == c.true_result:
                    exact_correct += 1
                elif cached_iid != c.intent_id:
                    sem_fp += 1
                else:
                    stale_hits += 1
                    if spec["workspace"]:
                        ws_stale_hits += 1
            else:
                total_lat_ms += c.exec_latency_ms
                total_cost += c.exec_cost_usd
                if not c.is_mutation:
                    exact_store[c.raw_key] = (c.true_result, c.timestamp_s, c.intent_id)
            continue

        if mode == "aggressive_unbounded_sem":
            part = (c.tool, c.module_id) if spec["workspace"] else (c.tool,)
            bucket = sem_store.get(part, [])
            best_sim = -1.0
            best_entry = None
            for emb, res, ts, iid in bucket:
                sim = float(np.dot(emb, c.embedding))
                if sim > best_sim:
                    best_sim = sim
                    best_entry = (res, ts, iid)
            if best_entry is not None and best_sim >= 0.38:
                res, _ts, cached_iid = best_entry
                hits += 1
                total_lat_ms += cfg.cache_lookup_ms
                if c.is_mutation:
                    side_effect_viol += 1
                elif cached_iid != c.intent_id:
                    sem_fp += 1
                elif res != c.true_result:
                    stale_hits += 1
                    if spec["workspace"]:
                        ws_stale_hits += 1
                else:
                    exact_correct += 1
            else:
                total_lat_ms += c.exec_latency_ms
                total_cost += c.exec_cost_usd
                sem_store.setdefault(part, []).append((c.embedding, c.true_result, c.timestamp_s, c.intent_id))
            continue

        if c.is_mutation:
            total_lat_ms += c.exec_latency_ms
            total_cost += c.exec_cost_usd
            if mode == "epoch_versioned_semmemo":
                mod_epoch[c.module_id] += 1
            continue

        ttl = float(spec["ttl"])
        if mode == "epoch_versioned_semmemo" and c.tool == "ci_status":
            ttl = 10.0

        epoch = mod_epoch[c.module_id] if (mode == "epoch_versioned_semmemo" and spec["workspace"]) else 0
        ckey = f"{c.canonical_key}|ep={epoch}"
        hit_found = False
        if ckey in exact_store:
            res, ts, cached_iid = exact_store[ckey]
            if (c.timestamp_s - ts) <= ttl:
                hit_found = True
                hits += 1
                total_lat_ms += cfg.cache_lookup_ms
                if res == c.true_result:
                    exact_correct += 1
                elif cached_iid != c.intent_id:
                    sem_fp += 1
                else:
                    stale_hits += 1
                    if spec["workspace"]:
                        ws_stale_hits += 1

        if not hit_found:
            sh = _simhash_bucket(c.embedding, hyperplanes)
            part = (c.tool, c.module_id, epoch, sh) if spec["workspace"] else (c.tool, epoch, sh)
            tau = 0.90 if mode == "canonical_semhash_ttl" else 0.91
            probe_parts = [part]
            if mode == "epoch_versioned_semmemo":
                for bit in range(5):
                    sh_n = sh ^ (1 << bit)
                    p_n = (c.tool, c.module_id, epoch, sh_n) if spec["workspace"] else (c.tool, epoch, sh_n)
                    probe_parts.append(p_n)

            best_sim = -1.0
            best_entry = None
            for pp in probe_parts:
                for emb, res, ts, iid in sem_store.get(pp, ()):
                    if (c.timestamp_s - ts) > ttl:
                        continue
                    sim = float(np.dot(emb, c.embedding))
                    if sim > best_sim:
                        best_sim = sim
                        best_entry = (res, ts, iid)

            if best_entry is not None and best_sim >= tau:
                res, _ts, cached_iid = best_entry
                hit_found = True
                hits += 1
                total_lat_ms += cfg.cache_lookup_ms
                if res == c.true_result:
                    exact_correct += 1
                elif cached_iid != c.intent_id:
                    sem_fp += 1
                else:
                    stale_hits += 1
                    if spec["workspace"]:
                        ws_stale_hits += 1

        if not hit_found:
            total_lat_ms += c.exec_latency_ms
            total_cost += c.exec_cost_usd
            exact_store[ckey] = (c.true_result, c.timestamp_s, c.intent_id)
            sh = _simhash_bucket(c.embedding, hyperplanes)
            part = (c.tool, c.module_id, epoch, sh) if spec["workspace"] else (c.tool, epoch, sh)
            sem_store.setdefault(part, []).append((c.embedding, c.true_result, c.timestamp_s, c.intent_id))

    total_lat_s = total_lat_ms / 1000.0
    lat_red = 100.0 * (1.0 - total_lat_s / baseline_lat_s) if baseline_lat_s > 0 else 0.0
    cost_red = 100.0 * (1.0 - total_cost / baseline_cost_usd) if baseline_cost_usd > 0 else 0.0

    return CacheMetrics(
        name=name,
        total_calls=len(calls),
        cache_hits=hits,
        hit_rate=hits / float(len(calls)),
        exact_correct_hits=exact_correct,
        exact_hit_rate=exact_correct / float(len(calls)),
        stale_hits=stale_hits,
        workspace_stale_hits=ws_stale_hits,
        semantic_false_positives=sem_fp,
        side_effect_violations=side_effect_viol,
        total_latency_s=total_lat_s,
        total_cost_usd=total_cost,
        latency_reduction_pct=lat_red,
        cost_reduction_pct=cost_red,
    )


def run_full_benchmark(cfg: FleetCacheConfig | None = None) -> Dict[str, CacheMetrics]:
    cfg = cfg or FleetCacheConfig()
    calls = generate_fleet_trace(cfg)
    base_lat_s = sum(c.exec_latency_ms for c in calls) / 1000.0
    base_cost = sum(c.exec_cost_usd for c in calls)

    modes = {
        "algo1": ("Canonical-SemHash-TTL-Cache", "canonical_semhash_ttl"),
        "algo2": ("Epoch-Versioned-SemMemo", "epoch_versioned_semmemo"),
        "f1": ("Exact-String-NoTTL-Cache", "exact_string_nottl"),
        "f2": ("Aggressive-Unbounded-SemCache", "aggressive_unbounded_sem"),
        "f3": ("No-Cache-Direct-Fleet", "no_cache"),
    }
    return {
        k: run_cache_policy(label, mode, calls, cfg, base_lat_s, base_cost)
        for k, (label, mode) in modes.items()
    }


if __name__ == "__main__":
    res = run_full_benchmark()
    for k, m in res.items():
        print(
            f"{k:6s} ({m.name:29s}) | hit={m.hit_rate*100:5.1f}% exact={m.exact_hit_rate*100:5.1f}% "
            f"lat_red={m.latency_reduction_pct:5.1f}% cost_red={m.cost_reduction_pct:5.1f}% "
            f"stale={m.stale_hits:3d} (ws={m.workspace_stale_hits:3d}) "
            f"fp={m.semantic_false_positives:3d} mut_viol={m.side_effect_violations:3d}"
        )
