"""
SGLang RadixAttention Compressed Prefix Trie & Longest-Prefix-First Scheduler
=============================================================================

Extracted from https://github.com/sgl-project/sglang
(python/sglang/srt/mem_cache/radix_cache.py, commit e555245).

Implements:
  1. Compressed Radix Trie KV Cache (`RadixCache`):
     - `match_prefix(tokens)`: longest-prefix match with automatic `_split_node`
       on partial edge matches.
     - `insert(tokens, kv_ids)`: compressed path insertion with `_split_node`
       and per-node LRU `last_access_time` updates.
     - `inc_lock_ref(node)` / `dec_lock_ref(node)`: path-to-root reference counting
       guaranteeing in-flight KV prefixes are never evicted (`protected_size` vs
       `evictable_size`).
     - `evict(num_tokens)`: min-heap LRU leaf eviction over unlocked leaves
       (`len(children) == 0 and lock_ref == 0`) with cascading parent promotion.
  2. Batch Scheduling Policies:
     - `NoCache-FCFS`: baseline recomputing full prefill every request.
     - `Radix-FCFS`: RadixAttention prefix cache with naive arrival-order FCFS.
     - `Radix-LPF`: RadixAttention prefix cache + Longest-Prefix-First (LPF)
       tree-affinity scheduling (groups requests sharing deep prefixes before
       tight KV capacity triggers LRU eviction).

Benchmarks exact eliminated prefill attention FLOPs (quadratic O(L^2) + linear
KV projection FLOPs) across 3 realistic workloads:
  - Multi-Turn Agentic Conversations (shared repo/system prompt + growing turns)
  - Few-Shot Classification / Tool-Use Batches (shared few-shot exemplars)
  - Tree-of-Thought (ToT) Agentic Branching (shared root -> branches -> leaves)
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


class TreeNode:
    """Compressed radix trie node mirroring sglang's radix_cache.TreeNode."""

    _next_id = 0

    def __init__(self, key: Tuple[int, ...] = (), kv_indices: Tuple[int, ...] = ()) -> None:
        self.id = TreeNode._next_id
        TreeNode._next_id += 1
        self.key: Tuple[int, ...] = key
        self.value: Tuple[int, ...] = kv_indices
        self.children: Dict[int, TreeNode] = {}
        self.parent: Optional[TreeNode] = None
        self.lock_ref: int = 0
        self.last_access_time: int = 0
        self.hit_count: int = 0

    def __lt__(self, other: TreeNode) -> bool:
        if self.last_access_time != other.last_access_time:
            return self.last_access_time < other.last_access_time
        return self.id < other.id


def _common_prefix_len(a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class RadixCache:
    """
    Compressed Radix Trie KV Cache extracted from SGLang's RadixAttention.
    Maintains exact `evictable_size` + `protected_size` = `total_cached_tokens <= capacity`.
    """

    def __init__(self, capacity_tokens: int) -> None:
        self.capacity = capacity_tokens
        self.root = TreeNode(key=(), kv_indices=())
        self.root.lock_ref = 1  # root is never evictable
        self.evictable_size: int = 0
        self.protected_size: int = 0
        self.tick: int = 0
        self._next_kv_slot: int = 0
        self.total_evicted_tokens: int = 0
        self.total_splits: int = 0

    @property
    def total_size(self) -> int:
        return self.evictable_size + self.protected_size

    def _alloc_kv(self, n: int) -> Tuple[int, ...]:
        start = self._next_kv_slot
        self._next_kv_slot += n
        return tuple(range(start, start + n))

    def _split_node(self, child: TreeNode, split_len: int) -> TreeNode:
        """Split `child` at `split_len` into `new_node -> child` preserving key & lock_ref."""
        assert 0 < split_len < len(child.key)
        assert child.parent is not None
        self.total_splits += 1

        new_node = TreeNode(
            key=child.key[:split_len],
            kv_indices=child.value[:split_len],
        )
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.last_access_time = child.last_access_time
        new_node.hit_count = child.hit_count

        child.key = child.key[split_len:]
        child.value = child.value[split_len:]
        child.parent = new_node

        new_node.children[child.key[0]] = child
        new_node.parent.children[new_node.key[0]] = new_node
        return new_node

    def match_prefix_len_readonly(self, tokens: Tuple[int, ...]) -> Tuple[int, TreeNode]:
        """Read-only longest-prefix match length (used by LPF scheduler without mutating tree)."""
        node = self.root
        matched = 0
        rem = tokens
        while rem and rem[0] in node.children:
            child = node.children[rem[0]]
            plen = _common_prefix_len(child.key, rem)
            matched += plen
            if plen < len(child.key):
                return matched, child
            node = child
            rem = rem[plen:]
        return matched, node

    def match_prefix(self, tokens: Tuple[int, ...]) -> Tuple[Tuple[int, ...], TreeNode]:
        """Longest-prefix match; splits partial edges and refreshes LRU timestamps."""
        self.tick += 1
        node = self.root
        node.last_access_time = self.tick
        matched_kv: List[int] = []
        rem = tokens

        while rem and rem[0] in node.children:
            child = node.children[rem[0]]
            child.last_access_time = self.tick
            plen = _common_prefix_len(child.key, rem)
            if plen < len(child.key):
                new_node = self._split_node(child, plen)
                new_node.last_access_time = self.tick
                matched_kv.extend(new_node.value)
                node = new_node
                break
            matched_kv.extend(child.value)
            node = child
            rem = rem[plen:]

        return tuple(matched_kv), node

    def inc_lock_ref(self, node: TreeNode) -> None:
        """Lock all nodes from `node` up to root so active prefixes cannot be evicted."""
        cur = node
        while cur is not self.root:
            if cur.lock_ref == 0:
                self.evictable_size -= len(cur.key)
                self.protected_size += len(cur.key)
            cur.lock_ref += 1
            assert cur.parent is not None
            cur = cur.parent

    def dec_lock_ref(self, node: TreeNode) -> None:
        """Release one lock reference along the path to root."""
        cur = node
        while cur is not self.root:
            assert cur.lock_ref > 0, "dec_lock_ref underflow"
            if cur.lock_ref == 1:
                self.evictable_size += len(cur.key)
                self.protected_size -= len(cur.key)
            cur.lock_ref -= 1
            assert cur.parent is not None
            cur = cur.parent

    def _collect_evictable_leaves(self) -> List[TreeNode]:
        leaves: List[TreeNode] = []
        stack = [self.root]
        while stack:
            cur = stack.pop()
            if cur is not self.root and len(cur.children) == 0 and cur.lock_ref == 0:
                leaves.append(cur)
            else:
                for ch in cur.children.values():
                    stack.append(ch)
        return leaves

    def evict(self, num_tokens: int) -> int:
        """LRU min-heap eviction over unlocked leaves with cascading parent promotion."""
        if num_tokens <= 0:
            return 0
        heap: List[Tuple[int, TreeNode]] = [
            (leaf.last_access_time, leaf) for leaf in self._collect_evictable_leaves()
        ]
        heapq.heapify(heap)

        evicted = 0
        while evicted < num_tokens and heap:
            _, x = heapq.heappop(heap)
            assert x.lock_ref == 0, "Safety violation: attempted to evict locked node!"
            assert len(x.children) == 0, "Safety violation: attempted to evict internal node!"
            assert x.parent is not None

            del x.parent.children[x.key[0]]
            seg_len = len(x.key)
            self.evictable_size -= seg_len
            evicted += seg_len
            self.total_evicted_tokens += seg_len

            parent = x.parent
            if parent is not self.root and len(parent.children) == 0 and parent.lock_ref == 0:
                heapq.heappush(heap, (parent.last_access_time, parent))

        return evicted

    def insert(self, tokens: Tuple[int, ...]) -> Tuple[int, TreeNode]:
        """
        Insert `tokens` into the compressed radix trie, evicting LRU leaves if needed
        to stay strictly within `self.capacity`. Returns `(prefix_hit_len, leaf_node)`.
        """
        self.tick += 1
        node = self.root
        node.last_access_time = self.tick
        rem = tokens
        prefix_hit = 0

        while rem and rem[0] in node.children:
            child = node.children[rem[0]]
            child.last_access_time = self.tick
            plen = _common_prefix_len(child.key, rem)
            prefix_hit += plen
            if plen < len(child.key):
                node = self._split_node(child, plen)
                node.last_access_time = self.tick
                rem = rem[plen:]
                break
            node = child
            node.hit_count += 1
            rem = rem[plen:]

        if rem:
            needed = (self.total_size + len(rem)) - self.capacity
            if needed > 0:
                # Temporarily lock `node` (our insertion point!) so eviction cannot delete it!
                self.inc_lock_ref(node)
                self.evict(needed)
                self.dec_lock_ref(node)

            if self.total_size + len(rem) <= self.capacity:
                new_node = TreeNode(key=rem, kv_indices=self._alloc_kv(len(rem)))
                new_node.parent = node
                new_node.last_access_time = self.tick
                node.children[rem[0]] = new_node
                self.evictable_size += len(rem)
                node = new_node

        assert self.total_size <= self.capacity, "RadixCache exceeded capacity!"
        return prefix_hit, node


@dataclass(frozen=True)
class Request:
    req_id: int
    group_id: int
    tokens: Tuple[int, ...]


@dataclass(frozen=True)
class WorkloadResult:
    workload_name: str
    policy: str
    num_requests: int
    total_prompt_tokens: int
    cached_hit_tokens: int
    computed_prefill_tokens: int
    prefix_hit_rate: float
    naive_prefill_gflops: float
    actual_prefill_gflops: float
    prefill_flop_reduction: float
    evicted_tokens: int
    edge_splits: int


def prefill_attention_and_proj_flops(
    total_len: int,
    prefix_hit_len: int,
    d_model: int = 4096,
    num_layers: int = 32,
) -> float:
    """
    Exact prefill FLOPs for a Transformer with `num_layers` and hidden size `d_model`:
      - Linear projections (QKV + O + SwiGLU FFN ≈ 12 * d_model^2 FLOPs/token/layer)
        computed only for the `suffix_len = total_len - prefix_hit_len` uncached tokens.
      - Causal attention QK^T + PV (4 * d_model FLOPs per causal token pair per layer):
        unshared = total_len^2 / 2 pairs; with prefix hit P, only
        (total_len^2 - prefix_hit_len^2) / 2 pairs are computed!
    """
    suffix_len = total_len - prefix_hit_len
    proj_flops = num_layers * 12.0 * (d_model ** 2) * suffix_len
    attn_pairs = 0.5 * (total_len * total_len - prefix_hit_len * prefix_hit_len)
    attn_flops = num_layers * 4.0 * d_model * attn_pairs
    return proj_flops + attn_flops


def build_workloads() -> Dict[str, Tuple[int, List[Request]]]:
    """
    Build 3 deterministic realistic workloads (returned as `(kv_capacity, requests)`):
      1. `multi_turn_agent`: 6 concurrent coding-agent sessions, 6 turns each
         (1024-tok shared repo context + 96 new tokens/turn), interleaved arrival.
      2. `few_shot_batch`: 4 distinct 1536-tok few-shot prompt templates, 10 queries
         each (96-tok query suffix), interleaved arrival under tight KV cache
         (where FCFS thrashes between templates while LPF clusters by template!).
      3. `tree_of_thought`: 3 root tasks (1024-tok root) -> 4 reasoning branches
         each (256-tok branch) -> 4 leaf verifications (128-tok leaf) = 48 paths,
         interleaved arrival under tight KV cache.
    """
    workloads: Dict[str, Tuple[int, List[Request]]] = {}

    # 1. Multi-Turn Agentic Sessions (tight capacity = 6000 tokens -> fits ~3-4 sessions)
    mt_reqs: List[Request] = []
    rid = 0
    for turn in range(6):
        for sess in range(6):
            base = tuple(100000 + sess * 2000 + i for i in range(1024))
            hist = tuple(200000 + sess * 1000 + t * 96 + i for t in range(turn + 1) for i in range(96))
            mt_reqs.append(Request(req_id=rid, group_id=sess, tokens=base + hist))
            rid += 1
    workloads["multi_turn_agent"] = (6200, mt_reqs)

    # 2. Few-Shot Prompting Batch (4 templates * 1536 = 6144 tok, tight capacity = 3800 tok!)
    # Interleaved FCFS evicts template 0 before its next query arrives; LPF drains one template at a time!
    fs_reqs: List[Request] = []
    rid = 0
    for q in range(10):
        for tmpl in range(4):
            prefix = tuple(300000 + tmpl * 2000 + i for i in range(1536))
            suffix = tuple(400000 + tmpl * 2000 + q * 96 + i for i in range(96))
            fs_reqs.append(Request(req_id=rid, group_id=tmpl, tokens=prefix + suffix))
            rid += 1
    workloads["few_shot_batch"] = (3800, fs_reqs)

    # 3. Tree-of-Thought Agentic Branching (3 roots * (1024 + 4*256 + 16*128) = 12288 tok, cap = 5000 tok)
    tot_reqs: List[Request] = []
    rid = 0
    for leaf in range(4):
        for branch in range(4):
            for root_id in range(3):
                r_toks = tuple(500000 + root_id * 2000 + i for i in range(1024))
                b_toks = tuple(600000 + root_id * 2000 + branch * 300 + i for i in range(256))
                l_toks = tuple(700000 + root_id * 2000 + branch * 300 + leaf * 150 + i for i in range(128))
                tot_reqs.append(Request(req_id=rid, group_id=root_id, tokens=r_toks + b_toks + l_toks))
                rid += 1
    workloads["tree_of_thought"] = (5000, tot_reqs)

    return workloads


def run_policy(
    workload_name: str,
    capacity: int,
    requests: List[Request],
    policy: str,
) -> WorkloadResult:
    """Execute a workload under `NoCache-FCFS`, `Radix-FCFS`, or `Radix-LPF`."""
    cache = RadixCache(capacity_tokens=capacity)
    total_prompt = 0
    total_hit = 0
    naive_flops = 0.0
    actual_flops = 0.0

    # Schedule in realistic waiting-queue windows (window = all pending requests for LPF batching)
    pending = list(requests)

    while pending:
        if policy == "NoCache-FCFS":
            req = pending.pop(0)
            L = len(req.tokens)
            total_prompt += L
            naive_flops += prefill_attention_and_proj_flops(L, 0)
            actual_flops += prefill_attention_and_proj_flops(L, 0)
            continue

        if policy == "Radix-FCFS":
            req = pending.pop(0)
        elif policy == "Radix-LPF":
            # Longest-Prefix-First (SGLang LPF): pick waiting request with longest
            # matched prefix in the RadixCache (tie-break by arrival req_id).
            best_idx = 0
            best_key = (-1, 0)
            for idx, cand in enumerate(pending):
                mlen, _ = cache.match_prefix_len_readonly(cand.tokens)
                key = (mlen, -cand.req_id)
                if key > best_key:
                    best_key = key
                    best_idx = idx
            req = pending.pop(best_idx)
        else:
            raise ValueError(f"Unknown policy: {policy}")

        # 1. Match prefix & lock matched node while prefill/decode runs
        matched_kv, matched_node = cache.match_prefix(req.tokens)
        hit_len = len(matched_kv)
        cache.inc_lock_ref(matched_node)

        L = len(req.tokens)
        total_prompt += L
        total_hit += hit_len
        naive_flops += prefill_attention_and_proj_flops(L, 0)
        actual_flops += prefill_attention_and_proj_flops(L, hit_len)

        # 2. Release lock and insert full sequence into RadixCache
        cache.dec_lock_ref(matched_node)
        cache.insert(req.tokens)

    return WorkloadResult(
        workload_name=workload_name,
        policy=policy,
        num_requests=len(requests),
        total_prompt_tokens=total_prompt,
        cached_hit_tokens=total_hit,
        computed_prefill_tokens=total_prompt - total_hit,
        prefix_hit_rate=total_hit / max(1, total_prompt),
        naive_prefill_gflops=naive_flops / 1e9,
        actual_prefill_gflops=actual_flops / 1e9,
        prefill_flop_reduction=naive_flops / max(1.0, actual_flops),
        evicted_tokens=cache.total_evicted_tokens,
        edge_splits=cache.total_splits,
    )


def run_all_benchmarks() -> List[WorkloadResult]:
    results: List[WorkloadResult] = []
    for name, (cap, reqs) in build_workloads().items():
        for policy in ("NoCache-FCFS", "Radix-FCFS", "Radix-LPF"):
            results.append(run_policy(name, cap, reqs, policy))
    return results


def format_report(results: List[WorkloadResult]) -> str:
    lines = [
        "=== SGLang RadixAttention Compressed Prefix Trie Benchmark ===",
        f"{'Workload':<18} {'Policy':<13} {'HitRate':>8} {'PrefillTok':>11} "
        f"{'ActualGF':>10} {'FLOPRed':>8} {'Evicted':>8} {'Splits':>6}",
    ]
    for r in results:
        lines.append(
            f"{r.workload_name:<18} {r.policy:<13} {r.prefix_hit_rate*100:>7.1f}% "
            f"{r.computed_prefill_tokens:>11,} {r.actual_prefill_gflops:>10.1f} "
            f"{r.prefill_flop_reduction:>7.2f}x {r.evicted_tokens:>8,} {r.edge_splits:>6}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report(run_all_benchmarks()))
