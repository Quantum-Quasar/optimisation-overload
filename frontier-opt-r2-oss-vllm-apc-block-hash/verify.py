"""Full verification suite for frontier-opt-r2-oss-vllm-apc-block-hash.

Verifies:
1. Pure Lean 4 Init proofs (`proofs.lean` compiles with 0 errors, 0 Mathlib, 0 sorry, 0 custom axioms).
2. Multi-tenant system-prompt APC benchmark: cache hit rate, eliminated prefill FLOPs,
   memory deduplication ratio, O(L/B) lookup probe reduction vs O(L) trie, and zero causal corruptions.
3. Beam-search CoW forking benchmark: >=6x KV memory deduplication, exact CoW copy count,
   zero reader corruptions, and 87.5% eliminated prefill FLOPs.
4. O(1) LRU eviction order: unhashed blocks evicted before hashed cached blocks; oldest cached
   block evicted first under pressure.
5. Graveyard baseline failure witnesses (unchained hash collision, eager clone blowup, trie probes).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    APCBlockPool,
    hash_block_tokens,
    hash_block_unchained,
    run_beam_search_benchmark,
    run_multi_tenant_benchmark,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    src = lean_file.read_text(encoding="utf-8")
    code_only = _strip_lean_comments(src)

    if re.search(r"^\s*import\s+Mathlib", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not import Mathlib")
    if re.search(r"\bsorry\b", code_only):
        raise AssertionError("proofs.lean must not contain sorry")
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not declare custom axioms")

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, re.MULTILINE)
    if len(theorems) < 8:
        raise AssertionError(f"Expected >=8 theorems in proofs.lean, found {len(theorems)}")

    res = subprocess.run(
        [LEAN_BIN, str(lean_file)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean 4 verification failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def verify_multi_tenant() -> dict:
    res = run_multi_tenant_benchmark()
    apc = res["vllm_apc_block_hash"]
    dense = res["no_apc_dense"]
    trie = res["naive_trie_lookup"]
    unchained = res["unchained_block_hash"]

    assert apc.cache_hit_rate_pct > 80.0, f"Low hit rate: {apc.cache_hit_rate_pct}"
    assert apc.eliminated_prefill_flops_pct > 80.0, f"Low FLOP elimination: {apc.eliminated_prefill_flops_pct}"
    assert apc.mem_dedup_ratio > 2.5, f"Low dedup ratio: {apc.mem_dedup_ratio}"
    assert apc.causal_corruptions == 0, "Chained hash must have 0 causal corruptions"
    assert dense.cache_hit_rate_pct == 0.0
    assert dense.mem_dedup_ratio == 1.0
    assert trie.total_lookup_ops > 15 * apc.total_lookup_ops, "Trie lookup must be >15x probes"
    assert unchained.causal_corruptions >= 1, "Unchained hash must trigger causal collision"
    return res


def verify_beam_search() -> dict:
    res = run_beam_search_benchmark()
    apc = res["vllm_apc_block_hash"]
    eager = res["no_cow_eager_clone"]

    assert apc.mem_dedup_ratio > 6.0, f"Expected >6x beam dedup, got {apc.mem_dedup_ratio}"
    assert apc.reader_corruptions == 0, "CoW must preserve reader blocks untouched"
    assert apc.cow_copies == 56, f"Expected 56 CoW copies (8 prompts * 7 forked beams), got {apc.cow_copies}"
    assert apc.eliminated_prefill_flops_pct == 87.5, f"Expected 87.5% FLOPs saved, got {apc.eliminated_prefill_flops_pct}"
    assert eager.mem_dedup_ratio == 1.0
    assert eager.peak_physical_blocks == 4288
    return res


def verify_lru_and_cow_invariants() -> None:
    # 1. Chained hash distinguishes identical block_1 under different block_0 prefixes
    b0_a = [1] * 16
    b0_b = [2] * 16
    b1 = [42] * 16
    h_a = hash_block_tokens(hash_block_tokens(None, b0_a), b1)
    h_b = hash_block_tokens(hash_block_tokens(None, b0_b), b1)
    assert h_a != h_b, "Chained hash must separate distinct causal prefixes"
    assert hash_block_unchained(b1) == hash_block_unchained(b1)

    # 2. LRU eviction: unhashed block evicted before hashed block; oldest cached evicted first
    pool = APCBlockPool(num_blocks=3, block_size=4, enable_caching=True)
    t1, _, _, _ = pool.allocate_prefix([1, 2, 3, 4])  # hashed block A
    t2, _, _, _ = pool.allocate_prefix([5, 6, 7, 8])  # hashed block B
    t3, _, _, _ = pool.allocate_prefix([9, 10])       # unhashed partial block C
    pool.free_blocks(t1)  # tail: [A]
    pool.free_blocks(t2)  # tail: [A, B]
    pool.free_blocks(t3)  # head: [C, A, B]

    # Next allocation must reuse unhashed C (0 evictions)
    t4, _, _, _ = pool.allocate_prefix([11, 12])
    assert pool.evictions == 0, "Unhashed block should be reused before evicting cached blocks"
    assert t4[0].block_id == t3[0].block_id

    # Next allocation must evict oldest cached block A (evictions == 1)
    t5, _, _, _ = pool.allocate_prefix([13, 14])
    assert pool.evictions == 1
    assert t5[0].block_id == t1[0].block_id
    # Block B must still be a cache hit
    t6, hits, _, _ = pool.allocate_prefix([5, 6, 7, 8])
    assert hits == 4 and t6[0].block_id == t2[0].block_id


def main() -> int:
    n_theorems = verify_lean_proofs()
    mt = verify_multi_tenant()
    bm = verify_beam_search()
    verify_lru_and_cow_invariants()

    apc_mt = mt["vllm_apc_block_hash"]
    trie_mt = mt["naive_trie_lookup"]
    apc_bm = bm["vllm_apc_block_hash"]

    print(
        f"PASS: Lean 4 ({n_theorems} theorems, 0 sorry, 0 Mathlib) | "
        f"Multi-tenant: hit={apc_mt.cache_hit_rate_pct:.1f}%, "
        f"elim_FLOPs={apc_mt.eliminated_prefill_flops_pct:.1f}%, "
        f"dedup={apc_mt.mem_dedup_ratio:.2f}x, "
        f"probes={apc_mt.total_lookup_ops} vs trie={trie_mt.total_lookup_ops} "
        f"({trie_mt.total_lookup_ops / apc_mt.total_lookup_ops:.1f}x fewer) | "
        f"Beam CoW: dedup={apc_bm.mem_dedup_ratio:.2f}x, "
        f"CoW_copies={apc_bm.cow_copies}, reader_corrupt={apc_bm.reader_corruptions}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
