"""Zero-copy prefix-radix KV cache implementations with exact token-prefix parity.

Implements four comparable prefix-caching engines sharing a common physical KV page pool:
1. `NoPrefixCache`         : Full recompute baseline (h = 0, zero cache memory).
2. `FlatHashPrefixCache`   : Coarse-block flat hash table (misses partial/unaligned prefixes).
3. `GlobalLockRadixCache`  : Single global-mutex Radix Tree + global LRU eviction.
4. `TenantGuardRadixKV`    : Novel sharded lock-free prefix radix tree + tenant-fair
                             min-quota pinning + copy-on-write (CoW) page splitting.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from roofline_model import page_internal_fragmentation


def causal_kv_digest(tokens: Tuple[int, ...]) -> int:
    """Deterministic 64-bit causal KV state fingerprint for exact zero-copy parity."""
    h = hashlib.blake2b(digest_size=8)
    # Pack token IDs deterministically
    for tok in tokens:
        h.update(int(tok).to_bytes(4, byteorder="little", signed=False))
    return int.from_bytes(h.digest(), byteorder="little", signed=False)


@dataclass
class KVPage:
    """One physical fixed-size KV cache page in HBM."""

    page_id: int
    page_size: int
    tokens: Tuple[int, ...]
    prefix_digest: int
    tenant_id: int
    last_access: int
    ref_count: int = 1

    @property
    def wasted_slots(self) -> int:
        return self.page_size - len(self.tokens)


@dataclass
class CacheLookupResult:
    """Outcome of a single request lookup + insertion."""

    tenant_id: int
    prompt_len: int
    matched_tokens: int
    matched_pages: int
    new_pages_allocated: int
    cow_splits: int
    evicted_pages: int
    victim_evictions: int  # Pages evicted from a DIFFERENT tenant whose usage was <= min_quota
    shard_id: int
    is_write: bool
    parity_ok: bool
    zero_copy_reused_pages: int
    wasted_slots_snapshot: int
    used_pages_snapshot: int


class KVPagePool:
    """Fixed-capacity physical KV page allocator with zero-copy refcounting."""

    def __init__(self, max_pages: int, page_size: int) -> None:
        self.max_pages = max_pages
        self.page_size = page_size
        self._next_id = 1
        self.pages: Dict[int, KVPage] = {}
        self.tenant_page_counts: Dict[int, int] = {}

    @property
    def used_pages(self) -> int:
        return len(self.pages)

    @property
    def free_pages(self) -> int:
        return self.max_pages - len(self.pages)

    @property
    def total_wasted_slots(self) -> int:
        return sum(p.wasted_slots for p in self.pages.values())

    @property
    def total_valid_tokens(self) -> int:
        return sum(len(p.tokens) for p in self.pages.values())

    @property
    def total_allocated_slots(self) -> int:
        return len(self.pages) * self.page_size

    def allocate_pages_for_tokens(
        self,
        tokens: Tuple[int, ...],
        prefix_before: Tuple[int, ...],
        tenant_id: int,
        step: int,
    ) -> List[int]:
        """Allocate physical KV pages for `tokens` (each up to `page_size` tokens)."""
        n_pages = math.ceil(len(tokens) / self.page_size)
        if n_pages > self.free_pages:
            raise MemoryError(f"KVPagePool exhausted: need {n_pages}, free {self.free_pages}")
        ids: List[int] = []
        running_prefix = prefix_before
        for i in range(0, len(tokens), self.page_size):
            chunk = tokens[i : i + self.page_size]
            running_prefix = running_prefix + chunk
            pid = self._next_id
            self._next_id += 1
            self.pages[pid] = KVPage(
                page_id=pid,
                page_size=self.page_size,
                tokens=chunk,
                prefix_digest=causal_kv_digest(running_prefix),
                tenant_id=tenant_id,
                last_access=step,
                ref_count=1,
            )
            self.tenant_page_counts[tenant_id] = self.tenant_page_counts.get(tenant_id, 0) + 1
            ids.append(pid)
        return ids

    def free_page_ids(self, page_ids: List[int]) -> int:
        """Release physical pages back to the pool."""
        freed = 0
        for pid in page_ids:
            page = self.pages.pop(pid, None)
            if page is not None:
                self.tenant_page_counts[page.tenant_id] = max(
                    0, self.tenant_page_counts.get(page.tenant_id, 0) - 1
                )
                freed += 1
        return freed

    def reconstruct_and_verify(
        self, page_ids: List[int], expected_prefix: Tuple[int, ...]
    ) -> bool:
        """Verify exact zero-copy token-prefix and causal KV digest parity."""
        if not expected_prefix:
            return len(page_ids) == 0
        chunks: List[int] = []
        last_digest = 0
        for pid in page_ids:
            page = self.pages.get(pid)
            if page is None:
                return False
            chunks.extend(page.tokens)
            last_digest = page.prefix_digest
        if tuple(chunks) != expected_prefix:
            return False
        return last_digest == causal_kv_digest(expected_prefix)


class NoPrefixCache:
    """Baseline 1: No prefix caching (full prefill recompute on every request)."""

    name = "no_cache"

    def __init__(self, max_tokens: int, page_size: int) -> None:
        self.page_size = page_size
        self.max_pages = max(1, max_tokens // page_size)

    def lookup_and_insert(
        self, tenant_id: int, tokens: Tuple[int, ...], step: int
    ) -> CacheLookupResult:
        n_pages = math.ceil(len(tokens) / self.page_size)
        waste = page_internal_fragmentation(len(tokens), self.page_size)
        return CacheLookupResult(
            tenant_id=tenant_id,
            prompt_len=len(tokens),
            matched_tokens=0,
            matched_pages=0,
            new_pages_allocated=n_pages,
            cow_splits=0,
            evicted_pages=0,
            victim_evictions=0,
            shard_id=0,
            is_write=False,
            parity_ok=True,
            zero_copy_reused_pages=0,
            wasted_slots_snapshot=waste,
            used_pages_snapshot=n_pages,
        )

    def fragmentation_ratio(self) -> float:
        return 0.0


class FlatHashPrefixCache:
    """Baseline 3: Flat coarse-block hash prefix cache (e.g., fixed-chunk APC hash).

    Hashes chained coarse blocks of size `flat_block_size` (default 256 tokens, or
    `max(page_size, 256)`). Matches only exact full-block prefixes; misses all
    partial-prefix overlaps inside a coarse block or across unaligned splits.
    """

    name = "flat_hash"

    def __init__(
        self,
        max_tokens: int,
        page_size: int,
        flat_block_size: int = 256,
    ) -> None:
        self.page_size = page_size
        self.flat_block_size = max(page_size, flat_block_size)
        self.max_pages = max(1, max_tokens // page_size)
        self.pool = KVPagePool(self.max_pages, page_size)
        # Map block_hash -> (page_ids, tenant_id, last_access, full_prefix_len)
        self.blocks: Dict[int, Tuple[List[int], int, int, Tuple[int, ...]]] = {}

    def _evict_lru_blocks(self, needed_pages: int) -> Tuple[int, int]:
        evicted = 0
        victim = 0
        while self.pool.free_pages < needed_pages and self.blocks:
            # Evict globally oldest block
            oldest_key = min(self.blocks.keys(), key=lambda k: self.blocks[k][2])
            pids, _, _, _ = self.blocks.pop(oldest_key)
            freed = self.pool.free_page_ids(pids)
            evicted += freed
            victim += freed
        return evicted, victim

    def lookup_and_insert(
        self, tenant_id: int, tokens: Tuple[int, ...], step: int
    ) -> CacheLookupResult:
        # Match only full coarse blocks of size flat_block_size
        matched_tokens = 0
        matched_page_ids: List[int] = []
        n_full_blocks = len(tokens) // self.flat_block_size

        for b in range(n_full_blocks):
            end = (b + 1) * self.flat_block_size
            prefix = tokens[:end]
            key = causal_kv_digest(prefix)
            entry = self.blocks.get(key)
            if entry is not None:
                pids, owner, _, stored_prefix = entry
                if stored_prefix == prefix:
                    matched_tokens = end
                    matched_page_ids.extend(pids)
                    self.blocks[key] = (pids, owner, step, stored_prefix)
                    for pid in pids:
                        if pid in self.pool.pages:
                            self.pool.pages[pid].last_access = step
                    continue
            break

        parity_ok = self.pool.reconstruct_and_verify(
            matched_page_ids, tokens[:matched_tokens]
        )

        # Insert remaining full coarse blocks into flat hash cache
        evicted_total = 0
        victim_total = 0
        new_pages = 0
        start_block = matched_tokens // self.flat_block_size
        for b in range(start_block, n_full_blocks):
            s_idx = b * self.flat_block_size
            e_idx = (b + 1) * self.flat_block_size
            chunk = tokens[s_idx:e_idx]
            prefix = tokens[:e_idx]
            key = causal_kv_digest(prefix)
            if key in self.blocks:
                continue
            pages_needed = math.ceil(len(chunk) / self.page_size)
            if pages_needed > self.pool.max_pages:
                break
            if self.pool.free_pages < pages_needed:
                ev, vic = self._evict_lru_blocks(pages_needed)
                evicted_total += ev
                victim_total += vic
            if self.pool.free_pages >= pages_needed:
                pids = self.pool.allocate_pages_for_tokens(
                    chunk, tokens[:s_idx], tenant_id, step
                )
                self.blocks[key] = (pids, tenant_id, step, prefix)
                new_pages += len(pids)

        return CacheLookupResult(
            tenant_id=tenant_id,
            prompt_len=len(tokens),
            matched_tokens=matched_tokens,
            matched_pages=len(matched_page_ids),
            new_pages_allocated=new_pages,
            cow_splits=0,
            evicted_pages=evicted_total,
            victim_evictions=victim_total,
            shard_id=0,
            is_write=(new_pages > 0),
            parity_ok=parity_ok,
            zero_copy_reused_pages=len(matched_page_ids),
            wasted_slots_snapshot=self.pool.total_wasted_slots,
            used_pages_snapshot=self.pool.used_pages,
        )

    def fragmentation_ratio(self) -> float:
        alloc = self.pool.total_allocated_slots
        if alloc == 0:
            return 0.0
        return self.pool.total_wasted_slots / alloc


@dataclass
class RadixNode:
    """Node in a zero-copy prefix radix tree."""

    node_id: int
    tokens: Tuple[int, ...] = ()
    page_ids: List[int] = field(default_factory=list)
    tenant_id: int = -1
    last_access: int = 0
    parent: Optional["RadixNode"] = None
    children: Dict[int, "RadixNode"] = field(default_factory=dict)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def full_prefix_tokens(self) -> Tuple[int, ...]:
        parts: List[Tuple[int, ...]] = []
        cur: Optional[RadixNode] = self
        while cur is not None and cur.parent is not None:
            parts.append(cur.tokens)
            cur = cur.parent
        parts.reverse()
        out: List[int] = []
        for p in parts:
            out.extend(p)
        return tuple(out)


def _common_prefix_len(a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class _RadixTreeEngine:
    """Shared radix tree core supporting global-LRU or tenant-min-quota eviction."""

    def __init__(
        self,
        max_tokens: int,
        page_size: int,
        num_shards: int,
        tenant_min_quotas_pages: Optional[Dict[int, int]] = None,
        cow_split: bool = True,
    ) -> None:
        self.page_size = page_size
        self.max_pages = max(1, max_tokens // page_size)
        self.num_shards = max(1, num_shards)
        self.pool = KVPagePool(self.max_pages, page_size)
        self.tenant_min_quotas = tenant_min_quotas_pages or {}
        self.cow_split = cow_split
        self._next_node_id = 1
        self.roots: List[RadixNode] = [
            RadixNode(node_id=self._alloc_node_id()) for _ in range(self.num_shards)
        ]

    def _alloc_node_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def _shard_for(self, tenant_id: int) -> int:
        if self.num_shards == 1:
            return 0
        return tenant_id % self.num_shards

    def _collect_leaves(self) -> List[RadixNode]:
        leaves: List[RadixNode] = []
        stack: List[RadixNode] = []
        for root in self.roots:
            stack.extend(root.children.values())
        while stack:
            node = stack.pop()
            if node.is_leaf:
                leaves.append(node)
            else:
                stack.extend(node.children.values())
        return leaves

    def _evict_pages(
        self,
        needed_pages: int,
        requesting_tenant: int,
        protected_nodes: set[int],
    ) -> Tuple[int, int]:
        """Evict leaf nodes until `self.pool.free_pages >= needed_pages`.

        Returns `(evicted_pages, victim_evictions)` where `victim_evictions` counts
        pages evicted from a DIFFERENT tenant whose usage was <= its min-quota.
        """
        evicted_total = 0
        victim_total = 0

        while self.pool.free_pages < needed_pages:
            leaves = [n for n in self._collect_leaves() if n.node_id not in protected_nodes]
            if not leaves:
                break

            victim_node: Optional[RadixNode] = None
            if self.tenant_min_quotas:
                # TenantGuard-RadixKV eviction:
                # 1) Prefer leaves belonging to tenants strictly OVER their min-quota,
                #    choosing the most over-quota tenant first, then LRU leaf.
                over_quota_leaves = [
                    n
                    for n in leaves
                    if self.pool.tenant_page_counts.get(n.tenant_id, 0)
                    > self.tenant_min_quotas.get(n.tenant_id, 0)
                ]
                if over_quota_leaves:
                    victim_node = min(
                        over_quota_leaves,
                        key=lambda n: (
                            -(
                                self.pool.tenant_page_counts.get(n.tenant_id, 0)
                                - self.tenant_min_quotas.get(n.tenant_id, 0)
                            ),
                            n.last_access,
                        ),
                    )
                else:
                    # 2) Self-evict requesting tenant's own oldest leaf if available
                    own_leaves = [n for n in leaves if n.tenant_id == requesting_tenant]
                    if own_leaves:
                        victim_node = min(own_leaves, key=lambda n: n.last_access)
                    else:
                        # Cannot evict without violating another tenant's min-quota
                        break
            else:
                # Global LRU eviction across all tenants
                victim_node = min(leaves, key=lambda n: n.last_access)

            assert victim_node is not None and victim_node.parent is not None
            owner = victim_node.tenant_id
            owner_before = self.pool.tenant_page_counts.get(owner, 0)
            freed = self.pool.free_page_ids(victim_node.page_ids)
            victim_node.parent.children.pop(victim_node.tokens[0], None)
            victim_node.parent = None
            evicted_total += freed

            if owner != requesting_tenant:
                # Track whether a compliant tenant lost pages below its min-quota threshold
                if not self.tenant_min_quotas or owner_before <= self.tenant_min_quotas.get(
                    owner, 0
                ):
                    victim_total += freed

        return evicted_total, victim_total

    def lookup_and_insert(
        self, tenant_id: int, tokens: Tuple[int, ...], step: int
    ) -> CacheLookupResult:
        shard_id = self._shard_for(tenant_id)
        cur = self.roots[shard_id]
        pos = 0
        matched_page_ids: List[int] = []
        path_nodes: set[int] = {cur.node_id}
        cow_splits = 0
        evicted_total = 0
        victim_total = 0
        new_pages_total = 0

        # Step 1: Traverse radix tree for longest zero-copy prefix match
        while pos < len(tokens):
            first_tok = tokens[pos]
            child = cur.children.get(first_tok)
            if child is None:
                break
            common = _common_prefix_len(child.tokens, tokens[pos:])
            if common == len(child.tokens):
                # Full edge match: zero-copy reuse of all physical pages on this edge
                child.last_access = step
                for pid in child.page_ids:
                    if pid in self.pool.pages:
                        self.pool.pages[pid].last_access = step
                matched_page_ids.extend(child.page_ids)
                path_nodes.add(child.node_id)
                cur = child
                pos += common
            else:
                # Partial edge match at offset `common` (0 < common < len(child.tokens))
                if not self.cow_split:
                    break
                # Copy-on-Write (CoW) radix node split:
                # Split `child` into `split_parent` (tokens[:common]) and
                # `child` (tokens[common:]), updating physical pages cleanly.
                prefix_before_child = tokens[:pos]
                shared_tokens = child.tokens[:common]
                old_tail_tokens = child.tokens[common:]

                pages_needed_split = (
                    math.ceil(len(shared_tokens) / self.page_size)
                    + math.ceil(len(old_tail_tokens) / self.page_size)
                )
                # Account for freeing old child pages right before allocating split pages
                net_extra = max(0, pages_needed_split - len(child.page_ids))
                if self.pool.free_pages < net_extra:
                    ev, vic = self._evict_pages(net_extra, tenant_id, path_nodes | {child.node_id})
                    evicted_total += ev
                    victim_total += vic

                if self.pool.free_pages + len(child.page_ids) >= pages_needed_split:
                    old_owner = child.tenant_id
                    old_access = child.last_access
                    self.pool.free_page_ids(child.page_ids)

                    shared_pids = self.pool.allocate_pages_for_tokens(
                        shared_tokens, prefix_before_child, old_owner, step
                    )
                    tail_pids = self.pool.allocate_pages_for_tokens(
                        old_tail_tokens,
                        prefix_before_child + shared_tokens,
                        old_owner,
                        old_access,
                    )

                    split_node = RadixNode(
                        node_id=self._alloc_node_id(),
                        tokens=shared_tokens,
                        page_ids=shared_pids,
                        tenant_id=old_owner,
                        last_access=step,
                        parent=cur,
                        children={old_tail_tokens[0]: child},
                    )
                    child.tokens = old_tail_tokens
                    child.page_ids = tail_pids
                    child.parent = split_node
                    cur.children[shared_tokens[0]] = split_node

                    matched_page_ids.extend(shared_pids)
                    path_nodes.add(split_node.node_id)
                    cur = split_node
                    pos += common
                    cow_splits += 1
                break

        matched_tokens = pos
        parity_ok = self.pool.reconstruct_and_verify(
            matched_page_ids, tokens[:matched_tokens]
        )

        # Step 2: Insert unmatched suffix if any
        if pos < len(tokens):
            suffix = tokens[pos:]
            pages_needed = math.ceil(len(suffix) / self.page_size)
            if pages_needed <= self.pool.max_pages:
                if self.pool.free_pages < pages_needed:
                    ev, vic = self._evict_pages(pages_needed, tenant_id, path_nodes)
                    evicted_total += ev
                    victim_total += vic

                if self.pool.free_pages >= pages_needed:
                    new_pids = self.pool.allocate_pages_for_tokens(
                        suffix, tokens[:pos], tenant_id, step
                    )
                    new_node = RadixNode(
                        node_id=self._alloc_node_id(),
                        tokens=suffix,
                        page_ids=new_pids,
                        tenant_id=tenant_id,
                        last_access=step,
                        parent=cur,
                    )
                    cur.children[suffix[0]] = new_node
                    new_pages_total += len(new_pids)

        return CacheLookupResult(
            tenant_id=tenant_id,
            prompt_len=len(tokens),
            matched_tokens=matched_tokens,
            matched_pages=len(matched_page_ids),
            new_pages_allocated=new_pages_total,
            cow_splits=cow_splits,
            evicted_pages=evicted_total,
            victim_evictions=victim_total,
            shard_id=shard_id,
            is_write=(new_pages_total > 0 or cow_splits > 0 or evicted_total > 0),
            parity_ok=parity_ok,
            zero_copy_reused_pages=len(matched_page_ids),
            wasted_slots_snapshot=self.pool.total_wasted_slots,
            used_pages_snapshot=self.pool.used_pages,
        )

    def fragmentation_ratio(self) -> float:
        alloc = self.pool.total_allocated_slots
        if alloc == 0:
            return 0.0
        return self.pool.total_wasted_slots / alloc


class GlobalLockRadixCache(_RadixTreeEngine):
    """Baseline 2: Single global-mutex Radix Tree + global LRU eviction."""

    name = "global_lock_radix_lru"

    def __init__(self, max_tokens: int, page_size: int) -> None:
        super().__init__(
            max_tokens=max_tokens,
            page_size=page_size,
            num_shards=1,
            tenant_min_quotas_pages=None,
            cow_split=True,
        )


class TenantGuardRadixKV(_RadixTreeEngine):
    """Novel `TenantGuard-RadixKV`: Sharded lock-free prefix radix tree +
    tenant-fair min-quota pinning + copy-on-write (CoW) page splitting.
    """

    name = "tenant_guard_radix_kv"

    def __init__(
        self,
        max_tokens: int,
        page_size: int,
        num_tenants: int = 8,
        num_shards: int = 16,
        min_quota_tokens_per_tenant: int = 512,
    ) -> None:
        max_pages = max(1, max_tokens // page_size)
        per_tenant_pages = max(1, math.ceil(min_quota_tokens_per_tenant / page_size))
        # Ensure sum of min-quotas never exceeds total pool capacity (Lean Theorem 3)
        if per_tenant_pages * num_tenants > max_pages:
            per_tenant_pages = max(1, max_pages // max(1, num_tenants))
        quotas = {t: per_tenant_pages for t in range(num_tenants)}
        super().__init__(
            max_tokens=max_tokens,
            page_size=page_size,
            num_shards=num_shards,
            tenant_min_quotas_pages=quotas,
            cow_split=True,
        )
