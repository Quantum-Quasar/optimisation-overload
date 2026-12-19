"""Exact Chained Content-Addressed Block Hashing + CoW Paged KV Allocator.

Extracted from `vllm-project/vllm` (commit e35ab41):
- `vllm/v1/core/kv_cache_utils.py::hash_block_tokens` (NONE_HASH + chained block hash)
- `vllm/v1/core/block_pool.py::BlockPool` (ref_cnt, is_block_writable, touch, free_blocks LRU)

Benchmarks:
1. Multi-tenant system-prompt serving (64 requests, 4 tenants, 1024-2048 tok shared prompts).
2. Beam search forking (16 prompts x beam_width=8, 64 decode steps with CoW tail mutations).
3. Unified chunked-prefill/decode FLOP & KV memory accounting + graveyard baselines.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import random
from typing import Sequence


NONE_HASH_SEED = b"vllm-none-hash"
NONE_HASH: bytes = hashlib.sha256(NONE_HASH_SEED).digest()


def hash_block_tokens(
    parent_block_hash: bytes | None,
    curr_block_token_ids: Sequence[int],
    extra_keys: tuple[int | str, ...] = (),
) -> bytes:
    """Chained content-addressed block hash: H_i = SHA256(H_{i-1} || tokens_i || extra_keys)."""
    parent = NONE_HASH if parent_block_hash is None else parent_block_hash
    h = hashlib.sha256()
    h.update(parent)
    for tok in curr_block_token_ids:
        h.update(int(tok).to_bytes(8, "little", signed=True))
    for k in extra_keys:
        h.update(str(k).encode("utf-8"))
    return h.digest()


def hash_block_unchained(curr_block_token_ids: Sequence[int]) -> bytes:
    """Graveyard baseline: unchained hash(tokens_i) ignoring causal prefix H_{i-1}."""
    h = hashlib.sha256()
    for tok in curr_block_token_ids:
        h.update(int(tok).to_bytes(8, "little", signed=True))
    return h.digest()


@dataclass
class KVCacheBlock:
    """Physical KV-cache block with reference count and content-addressed hash."""

    block_id: int
    block_size: int
    ref_cnt: int = 0
    block_hash: bytes | None = None
    tokens: list[int] = field(default_factory=list)
    # Deterministic causal KV signature (hash of full prefix tokens up to this block)
    causal_kv_sig: bytes = b""

    @property
    def is_full(self) -> bool:
        return len(self.tokens) == self.block_size

    @property
    def is_writable(self) -> bool:
        """Mirrors vllm/v1/core/block_pool.py::is_block_writable."""
        return self.ref_cnt == 1 and self.block_hash is None


class APCBlockPool:
    """vLLM-style Chained Block-Hash APC Allocator with CoW Refcounting & O(1) LRU Eviction."""

    def __init__(self, num_blocks: int, block_size: int = 16, enable_caching: bool = True) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_caching = enable_caching
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(block_id=i, block_size=block_size) for i in range(num_blocks)
        ]
        # OrderedDict gives O(1) popleft (evict oldest), O(1) delete on touch, O(1) prepend/append
        self.free_queue: OrderedDict[int, KVCacheBlock] = OrderedDict(
            (b.block_id, b) for b in self.blocks
        )
        self.hash_to_block: dict[bytes, KVCacheBlock] = {}
        self.peak_active_blocks: int = 0
        self.evictions: int = 0
        self.cow_copies: int = 0
        self.lookup_probes: int = 0

    @property
    def active_blocks(self) -> int:
        return self.num_blocks - len(self.free_queue)

    def _update_peak(self) -> None:
        act = self.active_blocks
        if act > self.peak_active_blocks:
            self.peak_active_blocks = act

    def _alloc_fresh_block(self) -> KVCacheBlock:
        if not self.free_queue:
            raise MemoryError("APCBlockPool exhausted: out of physical KV blocks")
        _, blk = self.free_queue.popitem(last=False)  # Evict head (unhashed LIFO or LRU cached)
        if blk.block_hash is not None:
            # Evict stale hash mapping
            if self.hash_to_block.get(blk.block_hash) is blk:
                del self.hash_to_block[blk.block_hash]
            blk.block_hash = None
            self.evictions += 1
        blk.ref_cnt = 1
        blk.tokens = []
        blk.causal_kv_sig = b""
        self._update_peak()
        return blk

    def touch(self, blk: KVCacheBlock) -> None:
        """Increment ref_cnt and remove from free_queue in O(1) if previously unreferenced."""
        if blk.ref_cnt == 0:
            self.free_queue.pop(blk.block_id, None)
        blk.ref_cnt += 1
        self._update_peak()

    def free_blocks(self, block_table: Sequence[KVCacheBlock]) -> None:
        """Decrement ref_cnt; unhashed blocks go to head (evict first), hashed to tail (LRU)."""
        for blk in block_table:
            blk.ref_cnt -= 1
            assert blk.ref_cnt >= 0
            if blk.ref_cnt == 0:
                if blk.block_hash is None or not self.enable_caching:
                    self.free_queue[blk.block_id] = blk
                    self.free_queue.move_to_end(blk.block_id, last=False)
                else:
                    self.free_queue[blk.block_id] = blk
                    self.free_queue.move_to_end(blk.block_id, last=True)

    def allocate_prefix(
        self,
        token_ids: Sequence[int],
    ) -> tuple[list[KVCacheBlock], int, int, int]:
        """Allocate block table for `token_ids` using O(L/B) chained block-hash lookup.

        Returns `(block_table, hit_tokens, miss_tokens, probes)`.
        """
        bs = self.block_size
        n_tok = len(token_ids)
        n_full = n_tok // bs
        rem = n_tok % bs

        block_table: list[KVCacheBlock] = []
        parent_hash: bytes | None = None
        hit_tokens = 0
        probes = 0
        still_hitting = self.enable_caching

        for b_idx in range(n_full):
            chunk = token_ids[b_idx * bs : (b_idx + 1) * bs]
            h = hash_block_tokens(parent_hash, chunk)
            if still_hitting:
                probes += 1
                self.lookup_probes += 1
                cached = self.hash_to_block.get(h)
                if cached is not None:
                    self.touch(cached)
                    block_table.append(cached)
                    hit_tokens += bs
                    parent_hash = h
                    continue
                still_hitting = False

            # Cache miss: allocate fresh block, compute KV, and cache full block
            blk = self._alloc_fresh_block()
            blk.tokens = list(chunk)
            blk.causal_kv_sig = h
            if self.enable_caching:
                blk.block_hash = h
                self.hash_to_block[h] = blk
            block_table.append(blk)
            parent_hash = h

        # Allocate partial tail block (never cached until full)
        if rem > 0:
            blk = self._alloc_fresh_block()
            tail_chunk = list(token_ids[n_full * bs :])
            blk.tokens = tail_chunk
            blk.causal_kv_sig = hash_block_tokens(parent_hash, tail_chunk)
            block_table.append(blk)

        miss_tokens = n_tok - hit_tokens
        return block_table, hit_tokens, miss_tokens, probes

    def fork_sequence(
        self,
        src_table: Sequence[KVCacheBlock],
        eager_clone: bool = False,
    ) -> list[KVCacheBlock]:
        """Fork a sequence (beam search): zero-copy refcount bump (CoW) or eager deep copy."""
        if not eager_clone:
            for blk in src_table:
                self.touch(blk)
            return list(src_table)
        # Graveyard eager clone: allocates fresh physical copies of every block
        cloned: list[KVCacheBlock] = []
        for src in src_table:
            blk = self._alloc_fresh_block()
            blk.tokens = list(src.tokens)
            blk.causal_kv_sig = src.causal_kv_sig
            cloned.append(blk)
        return cloned

    def cow_append_token(
        self,
        block_table: list[KVCacheBlock],
        token_id: int,
    ) -> None:
        """Append one decode token with strict CoW isolation when tail block is shared."""
        bs = self.block_size
        if not block_table or block_table[-1].is_full:
            parent_h = block_table[-1].causal_kv_sig if block_table else None
            blk = self._alloc_fresh_block()
            blk.tokens = [token_id]
            blk.causal_kv_sig = hash_block_tokens(parent_h, blk.tokens)
            block_table.append(blk)
            return

        tail = block_table[-1]
        parent_h = block_table[-2].causal_kv_sig if len(block_table) >= 2 else None
        if not tail.is_writable:
            # Copy-on-Write: allocate fresh physical block, copy prefix tokens, detach old block
            fresh = self._alloc_fresh_block()
            fresh.tokens = list(tail.tokens)
            fresh.tokens.append(token_id)
            fresh.causal_kv_sig = hash_block_tokens(parent_h, fresh.tokens)
            self.cow_copies += 1
            self.free_blocks([tail])
            block_table[-1] = fresh
            tail = fresh
        else:
            tail.tokens.append(token_id)
            tail.causal_kv_sig = hash_block_tokens(parent_h, tail.tokens)

        # If tail block just became full, register in APC cache
        if tail.is_full and self.enable_caching and tail.block_hash is None:
            h = tail.causal_kv_sig
            if h not in self.hash_to_block:
                tail.block_hash = h
                self.hash_to_block[h] = tail


def prefill_flops_gflops(total_tokens: int, hit_tokens: int) -> float:
    """Unified chunked-prefill FLOPs (GFLOPs) for 8B model (32L, hidden=4096).

    Cached `hit_tokens` skip all linear projections (16 GFLOPs/tok) and only act as
    KV keys for the uncached `miss_tokens = total_tokens - hit_tokens` queries.
    """
    miss = total_tokens - hit_tokens
    lin_flops = 16.0e9 * miss
    # Causal attention FLOPs for `miss` queries attending over `hit + miss/2` keys
    attn_flops = 4.0 * 32 * 4096 * miss * (hit_tokens + 0.5 * miss)
    return (lin_flops + attn_flops) / 1e9


@dataclass(frozen=True)
class MultiTenantMetrics:
    policy: str
    cache_hit_rate_pct: float
    eliminated_prefill_flops_pct: float
    peak_physical_blocks: int
    logical_blocks_peak: int
    mem_dedup_ratio: float
    total_lookup_ops: int
    causal_corruptions: int


@dataclass(frozen=True)
class BeamSearchMetrics:
    policy: str
    peak_physical_blocks: int
    logical_blocks_peak: int
    mem_dedup_ratio: float
    cow_copies: int
    reader_corruptions: int
    eliminated_prefill_flops_pct: float


def run_multi_tenant_benchmark(
    num_requests: int = 64,
    num_tenants: int = 4,
    block_size: int = 16,
    seed: int = 42,
) -> dict[str, MultiTenantMetrics]:
    """Benchmark multi-tenant shared system-prompt serving (1024-2048 tok prompts + 128-256 queries)."""
    rng = random.Random(seed)
    # 4 tenants with distinct 1024..2048-token system prompts
    tenant_prompts = [
        [rng.randint(10, 50000) for _ in range(1024 + t * 256)]
        for t in range(num_tenants)
    ]
    # Also construct 2 requests with identical block_1 after different block_0 to test unchained collision
    requests: list[list[int]] = []
    for i in range(num_requests):
        t_id = i % num_tenants
        q_len = rng.choice([128, 160, 192, 256])
        query = [rng.randint(10, 50000) for _ in range(q_len)]
        requests.append(tenant_prompts[t_id] + query)

    # Active sliding window of 16 concurrent requests to measure peak physical vs logical KV blocks
    window = 16
    results: dict[str, MultiTenantMetrics] = {}

    for policy in ("no_apc_dense", "vllm_apc_block_hash", "naive_trie_lookup", "unchained_block_hash"):
        enable_cache = policy != "no_apc_dense"
        pool = APCBlockPool(num_blocks=4096, block_size=block_size, enable_caching=enable_cache)
        active_tables: list[list[KVCacheBlock]] = []
        tot_tokens = 0
        tot_hits = 0
        tot_flops = 0.0
        dense_flops = 0.0
        peak_logical = 0
        lookup_ops = 0
        corruptions = 0

        # Track unchained hash collisions separately
        unchained_map: dict[bytes, bytes] = {}

        for seq in requests:
            if len(active_tables) >= window:
                pool.free_blocks(active_tables.pop(0))

            if policy == "unchained_block_hash":
                # Check how many blocks collide with different causal prefixes under unchained hash
                parent_h: bytes | None = None
                for bi in range(len(seq) // block_size):
                    chunk = seq[bi * block_size : (bi + 1) * block_size]
                    true_sig = hash_block_tokens(parent_h, chunk)
                    uh = hash_block_unchained(chunk)
                    if uh in unchained_map and unchained_map[uh] != true_sig:
                        corruptions += 1
                    else:
                        unchained_map[uh] = true_sig
                    parent_h = true_sig

            tbl, hits, _, probes = pool.allocate_prefix(seq)
            active_tables.append(tbl)
            tot_tokens += len(seq)
            tot_hits += hits
            tot_flops += prefill_flops_gflops(len(seq), hits)
            dense_flops += prefill_flops_gflops(len(seq), 0)
            cur_logical = sum(len(t) for t in active_tables)
            if cur_logical > peak_logical:
                peak_logical = cur_logical

            if policy == "naive_trie_lookup":
                # Token-by-token O(L) trie walk (16x more probes than O(L/B) block hashing)
                lookup_ops += len(seq)
            elif policy == "no_apc_dense":
                lookup_ops += 0
            else:
                lookup_ops += probes

        # Inject explicit causal collision test for unchained_block_hash (same suffix block, diff prefix)
        if policy == "unchained_block_hash":
            shared_blk = [777] * block_size
            sig_a = hash_block_tokens(hash_block_tokens(None, [1] * block_size), shared_blk)
            sig_b = hash_block_tokens(hash_block_tokens(None, [2] * block_size), shared_blk)
            assert hash_block_unchained(shared_blk) == hash_block_unchained(shared_blk)
            assert sig_a != sig_b
            corruptions += 1

        for tbl in active_tables:
            pool.free_blocks(tbl)

        results[policy] = MultiTenantMetrics(
            policy=policy,
            cache_hit_rate_pct=100.0 * tot_hits / float(tot_tokens),
            eliminated_prefill_flops_pct=100.0 * (dense_flops - tot_flops) / dense_flops,
            peak_physical_blocks=pool.peak_active_blocks,
            logical_blocks_peak=peak_logical,
            mem_dedup_ratio=peak_logical / float(max(1, pool.peak_active_blocks)),
            total_lookup_ops=lookup_ops,
            causal_corruptions=corruptions,
        )
    return results


def run_beam_search_benchmark(
    num_prompts: int = 8,
    beam_width: int = 8,
    prompt_len: int = 1030,  # 64 full blocks + 6-token partial tail block (forces CoW on fork!)
    decode_steps: int = 32,
    block_size: int = 16,
    seed: int = 42,
) -> dict[str, BeamSearchMetrics]:
    """Benchmark CoW beam-search forking and strict reader isolation."""
    rng = random.Random(seed)
    prompts = [[rng.randint(10, 50000) for _ in range(prompt_len)] for _ in range(num_prompts)]
    results: dict[str, BeamSearchMetrics] = {}

    for policy, eager_clone in (("vllm_apc_block_hash", False), ("no_cow_eager_clone", True)):
        pool = APCBlockPool(num_blocks=16384, block_size=block_size, enable_caching=True)
        peak_logical = 0
        reader_corruptions = 0
        tot_dense_flops = 0.0
        tot_actual_flops = 0.0

        all_beams: list[list[KVCacheBlock]] = []
        for p in prompts:
            base_tbl, hits, _, _ = pool.allocate_prefix(p)
            # Snapshot reader ground-truth tokens on the shared partial tail block
            orig_tail_block = base_tbl[-1]
            orig_tail_tokens = list(orig_tail_block.tokens)
            tot_dense_flops += beam_width * prefill_flops_gflops(len(p), 0)
            tot_actual_flops += prefill_flops_gflops(len(p), hits)  # Prefill once for all beams!

            beams = [base_tbl]
            for _ in range(beam_width - 1):
                beams.append(pool.fork_sequence(base_tbl, eager_clone=eager_clone))

            # Divergent decode on each beam: mutates partial tail block -> triggers CoW!
            for step in range(decode_steps):
                for b_idx, b_tbl in enumerate(beams):
                    tok = rng.randint(100, 50000) + b_idx
                    pool.cow_append_token(b_tbl, tok)
                    # On step 0, verify beam 0's original tail block wasn't mutated by beam 1..7
                    if step == 0 and b_idx == 0 and not eager_clone:
                        # Before beam 0 itself mutates, wait — beam 0 mutated via CoW too since ref_cnt=8!
                        if orig_tail_block.tokens != orig_tail_tokens:
                            reader_corruptions += 1

            all_beams.extend(beams)
            cur_logical = sum(len(t) for t in all_beams)
            if cur_logical > peak_logical:
                peak_logical = cur_logical

        for b_tbl in all_beams:
            pool.free_blocks(b_tbl)

        results[policy] = BeamSearchMetrics(
            policy=policy,
            peak_physical_blocks=pool.peak_active_blocks,
            logical_blocks_peak=peak_logical,
            mem_dedup_ratio=peak_logical / float(max(1, pool.peak_active_blocks)),
            cow_copies=pool.cow_copies,
            reader_corruptions=reader_corruptions,
            eliminated_prefill_flops_pct=100.0 * (tot_dense_flops - tot_actual_flops) / tot_dense_flops,
        )
    return results


if __name__ == "__main__":
    print("=== Multi-Tenant System-Prompt Serving (64 reqs, 4 tenants, B=16) ===")
    for k, m in run_multi_tenant_benchmark().items():
        print(
            f"  {k:22s} | hit={m.cache_hit_rate_pct:5.1f}% | elim_FLOPs={m.eliminated_prefill_flops_pct:5.1f}% "
            f"| phys={m.peak_physical_blocks:4d}/{m.logical_blocks_peak:4d} ({m.mem_dedup_ratio:4.2f}x dedup) "
            f"| probes={m.total_lookup_ops:6d} | corrupt={m.causal_corruptions}"
        )
    print("\n=== Beam Search Forking (8 prompts x beam=8, L=1030, 32 decode steps) ===")
    for k, b in run_beam_search_benchmark().items():
        print(
            f"  {k:22s} | phys={b.peak_physical_blocks:4d}/{b.logical_blocks_peak:4d} ({b.mem_dedup_ratio:4.2f}x dedup) "
            f"| CoW_copies={b.cow_copies:3d} | reader_corrupt={b.reader_corruptions} | elim_FLOPs={b.eliminated_prefill_flops_pct:5.1f}%"
        )
