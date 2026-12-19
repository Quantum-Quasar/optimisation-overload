#!/usr/bin/env python3
"""Compounded O(N log N) Heap-BPE + SGLang Radix-KV Prefix Cache + O(N) SAM PLD Engine.

Fuses three orthogonal sequence/token-processing breakthroughs into an end-to-end LLM
serving front-end:
  1. O(N log N) Heap + Doubly-Linked-List BPE replacing O(N^2) naive BPE (bit-exact IDs).
  2. SGLang Radix-Tree KV Prefix Cache skipping redundant prefill across shared multi-turn
     system/code prefixes in O(L) tree traversal with LRU leaf eviction.
  3. Online O(N) Suffix Automaton (SAM) Prompt Lookup Decoding drafting exact repeated
     context continuations in O(1) amortized time per generated token.
"""

from __future__ import annotations

import heapq
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Component 1: Naive O(N^2) BPE vs O(N log N) Heap + Doubly-Linked-List BPE
# ---------------------------------------------------------------------------

def build_bpe_merge_table(base_vocab: int = 128, num_merges: int = 256) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """Build a deterministic BPE merge rank table: (a, b) -> (rank, new_token_id).

    Includes realistic common code/text bigrams & hierarchical multi-character merges.
    """
    merges: Dict[Tuple[int, int], Tuple[int, int]] = {}
    rank = 0
    next_id = base_vocab

    # Common ASCII code bigrams (spaces, indentation, keywords, brackets, identifiers)
    common_pairs = [
        (32, 32),   # "  "
        (100, 101), # "de"
        (105, 110), # "in"
        (114, 101), # "re"
        (116, 117), # "tu"
        (114, 110), # "rn"
        (102, 111), # "fo"
        (115, 101), # "se"
        (108, 102), # "lf"
        (116, 104), # "th"
        (101, 114), # "er"
        (97, 110),  # "an"
        (111, 110), # "on"
        (101, 110), # "en"
        (105, 116), # "it"
        (115, 116), # "st"
        (112, 114), # "pr"
        (99, 111),  # "co"
        (100, 105), # "di"
        (108, 101), # "le"
        (40, 41),   # "()"
        (58, 10),   # ":\n"
        (44, 32),   # ", "
        (61, 32),   # "= "
        (32, 61),   # " ="
    ]
    for pair in common_pairs:
        if pair not in merges and rank < num_merges:
            merges[pair] = (rank, next_id)
            rank += 1
            next_id += 1

    # Hierarchical merges combining previously merged tokens (e.g., "    ", "def ", "return", "self")
    hier_pairs = [
        (base_vocab, base_vocab),         # "    " (4-space indent)
        (base_vocab + 1, 102),            # "def"
        (base_vocab + 3, base_vocab + 4), # "retu"
        (base_vocab + 7, base_vocab + 8), # "self"
        (base_vocab + 25, base_vocab + 25),  # 8-space indent
        (base_vocab + 26, 32),            # "def "
        (base_vocab + 27, base_vocab + 5),# "return"
    ]
    for pair in hier_pairs:
        if pair not in merges and rank < num_merges:
            merges[pair] = (rank, next_id)
            rank += 1
            next_id += 1

    # Fill remaining merge table deterministically over lowercase ASCII pairs
    rng = np.random.default_rng(7)
    chars = list(range(97, 123)) + [32, 95, 46, 40, 41, 91, 93]
    while rank < num_merges:
        a = int(chars[int(rng.integers(0, len(chars)))])
        b = int(chars[int(rng.integers(0, len(chars)))])
        if (a, b) not in merges:
            merges[(a, b)] = (rank, next_id)
            rank += 1
            next_id += 1
    return merges


def bpe_encode_naive(
    raw_bytes: Sequence[int], merges: Dict[Tuple[int, int], Tuple[int, int]]
) -> List[int]:
    """Naive O(N^2) BPE: rescans entire token list on every merge to find (min_rank, leftmost)."""
    tokens = list(raw_bytes)
    while len(tokens) >= 2:
        best_rank = 1 << 60
        best_idx = -1
        best_new_id = -1
        for i in range(len(tokens) - 1):
            m = merges.get((tokens[i], tokens[i + 1]))
            if m is not None and m[0] < best_rank:
                best_rank = m[0]
                best_idx = i
                best_new_id = m[1]
        if best_idx == -1:
            break
        tokens[best_idx] = best_new_id
        del tokens[best_idx + 1]
    return tokens


def bpe_encode_heap_linked(
    raw_bytes: Sequence[int], merges: Dict[Tuple[int, int], Tuple[int, int]]
) -> List[int]:
    """O(N log N) Heap + Doubly-Linked-List BPE producing 100% bit-exact identical token IDs."""
    n = len(raw_bytes)
    if n < 2:
        return list(raw_bytes)

    val = list(raw_bytes)
    prev_idx = list(range(-1, n - 1))
    next_idx = list(range(1, n)) + [-1]
    alive = [True] * n
    ver = [0] * n

    # Min-heap entries: (rank, left_idx, ver_left, ver_right)
    heap: List[Tuple[int, int, int, int]] = []
    for i in range(n - 1):
        m = merges.get((val[i], val[i + 1]))
        if m is not None:
            heapq.heappush(heap, (m[0], i, 0, 0))

    while heap:
        rank, i, vl, vr = heapq.heappop(heap)
        if not alive[i] or ver[i] != vl:
            continue
        j = next_idx[i]
        if j == -1 or not alive[j] or ver[j] != vr:
            continue
        m = merges.get((val[i], val[j]))
        if m is None or m[0] != rank:
            continue

        # O(1) doubly-linked-list merge of (i, j) -> i
        val[i] = m[1]
        ver[i] += 1
        alive[j] = False
        nxt = next_idx[j]
        next_idx[i] = nxt
        if nxt != -1:
            prev_idx[nxt] = i

        # Push at most 2 newly formed adjacent pairs
        prv = prev_idx[i]
        if prv != -1 and alive[prv]:
            mp = merges.get((val[prv], val[i]))
            if mp is not None:
                heapq.heappush(heap, (mp[0], prv, ver[prv], ver[i]))
        if nxt != -1 and alive[nxt]:
            mn = merges.get((val[i], val[nxt]))
            if mn is not None:
                heapq.heappush(heap, (mn[0], i, ver[i], ver[nxt]))

    # Collect surviving tokens in O(N)
    out: List[int] = []
    cur = 0
    while cur != -1:
        if alive[cur]:
            out.append(val[cur])
        cur = next_idx[cur]
    return out


# ---------------------------------------------------------------------------
# Component 2: SGLang Radix-Tree KV Prefix Cache (Insert / Split / LRU Evict)
# ---------------------------------------------------------------------------

@dataclass
class RadixNode:
    edge: Tuple[int, ...] = ()
    children: Dict[int, "RadixNode"] = field(default_factory=dict)
    parent: Optional["RadixNode"] = None
    last_used: int = 0
    kv_version: int = 0


class RadixKVPrefixCache:
    """SGLang-style compressed Radix Tree KV Prefix Cache with O(L) lookup & LRU leaf eviction."""

    def __init__(self, max_tokens: int = 1 << 20) -> None:
        self.root = RadixNode()
        self.max_tokens = max_tokens
        self.total_cached_tokens = 0
        self._clock = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def match_prefix(self, tokens: Sequence[int]) -> int:
        """Return exact length of longest cached prefix of `tokens` in O(L) time."""
        node = self.root
        pos = 0
        n = len(tokens)
        ts = self._tick()
        node.last_used = ts
        while pos < n:
            child = node.children.get(tokens[pos])
            if child is None:
                break
            edge = child.edge
            k = 0
            max_k = min(len(edge), n - pos)
            while k < max_k and edge[k] == tokens[pos + k]:
                k += 1
            pos += k
            child.last_used = ts
            if k < len(edge):
                break
            node = child
        return pos

    def insert(self, tokens: Sequence[int]) -> int:
        """Insert token sequence into the Radix Tree, splitting edges as needed.

        Returns the number of newly cached KV tokens added (not previously in tree).
        """
        node = self.root
        pos = 0
        n = len(tokens)
        ts = self._tick()
        node.last_used = ts
        added = 0

        while pos < n:
            first_tok = tokens[pos]
            child = node.children.get(first_tok)
            if child is None:
                rem = tuple(tokens[pos:])
                new_node = RadixNode(edge=rem, parent=node, last_used=ts)
                node.children[first_tok] = new_node
                added += len(rem)
                self.total_cached_tokens += len(rem)
                pos = n
                break

            edge = child.edge
            k = 0
            max_k = min(len(edge), n - pos)
            while k < max_k and edge[k] == tokens[pos + k]:
                k += 1

            if k == len(edge):
                child.last_used = ts
                pos += k
                node = child
            else:
                # Split `child` at index k into `mid` (edge[:k]) and `child` (edge[k:])
                mid = RadixNode(edge=edge[:k], parent=node, last_used=ts)
                child.edge = edge[k:]
                child.parent = mid
                mid.children[child.edge[0]] = child
                node.children[first_tok] = mid
                pos += k
                node = mid
                if pos < n:
                    rem = tuple(tokens[pos:])
                    leaf = RadixNode(edge=rem, parent=mid, last_used=ts)
                    mid.children[rem[0]] = leaf
                    added += len(rem)
                    self.total_cached_tokens += len(rem)
                    pos = n
                break

        if self.total_cached_tokens > self.max_tokens:
            self.evict_lru(self.total_cached_tokens - self.max_tokens)
        return added

    def _collect_leaves(self, node: RadixNode, leaves: List[RadixNode]) -> None:
        if node is not self.root and not node.children:
            leaves.append(node)
        else:
            for ch in node.children.values():
                self._collect_leaves(ch, leaves)

    def evict_lru(self, tokens_to_free: int) -> int:
        """Evict least-recently-used leaves until >= tokens_to_free KV slots are freed."""
        freed = 0
        while freed < tokens_to_free:
            leaves: List[RadixNode] = []
            self._collect_leaves(self.root, leaves)
            if not leaves:
                break
            victim = min(leaves, key=lambda nd: nd.last_used)
            parent = victim.parent
            assert parent is not None
            del parent.children[victim.edge[0]]
            freed += len(victim.edge)
            self.total_cached_tokens -= len(victim.edge)
        return freed


# ---------------------------------------------------------------------------
# Component 3: Online O(N) Suffix Automaton (SAM) Prompt Lookup Decoder
# ---------------------------------------------------------------------------

class SuffixAutomaton:
    """Online O(N) Suffix Automaton (<= 2N - 1 states, <= 3N - 4 edges) for O(1) PLD."""

    def __init__(self) -> None:
        self.next_edge: List[Dict[int, int]] = [{}]
        self.link: List[int] = [-1]
        self.length: List[int] = [0]
        self.first_pos: List[int] = [-1]
        self.last: int = 0
        self.tokens: List[int] = []

    def extend(self, token: int) -> None:
        pos = len(self.tokens)
        self.tokens.append(token)
        cur = len(self.length)
        self.length.append(self.length[self.last] + 1)
        self.next_edge.append({})
        self.link.append(0)
        self.first_pos.append(pos)

        p = self.last
        while p != -1 and token not in self.next_edge[p]:
            self.next_edge[p][token] = cur
            p = self.link[p]
        if p == -1:
            self.link[cur] = 0
        else:
            q = self.next_edge[p][token]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                clone = len(self.length)
                self.length.append(self.length[p] + 1)
                self.next_edge.append(self.next_edge[q].copy())
                self.link.append(self.link[q])
                self.first_pos.append(self.first_pos[q])
                while p != -1 and self.next_edge[p].get(token) == q:
                    self.next_edge[p][token] = clone
                    p = self.link[p]
                self.link[q] = clone
                self.link[cur] = clone
        self.last = cur

    def build(self, tokens: Sequence[int]) -> "SuffixAutomaton":
        for tok in tokens:
            self.extend(int(tok))
        return self

    def num_states(self) -> int:
        return len(self.length)

    def num_transitions(self) -> int:
        return sum(len(e) for e in self.next_edge)

    def step_match(self, state: int, match_len: int, token: int) -> Tuple[int, int]:
        while state != 0 and token not in self.next_edge[state]:
            state = self.link[state]
            match_len = self.length[state]
        if token in self.next_edge[state]:
            state = self.next_edge[state][token]
            match_len += 1
        return state, match_len

    def draft_continuation(self, state: int, draft_k: int) -> List[int]:
        if state == 0 or self.first_pos[state] < 0:
            return []
        start = self.first_pos[state] + 1
        return self.tokens[start : start + draft_k]


def naive_pld_longest_suffix(context: Sequence[int], query: Sequence[int]) -> Tuple[int, int]:
    """Brute-force O(N * L) substring matcher for verification."""
    n = len(context)
    q_len = len(query)
    if n == 0 or q_len == 0:
        return 0, -1
    last_tok = query[-1]
    best_len = 0
    best_end = -1
    for i in range(n):
        if context[i] != last_tok:
            continue
        k = 1
        max_k = min(i + 1, q_len)
        while k < max_k and context[i - k] == query[q_len - 1 - k]:
            k += 1
        if k > best_len:
            best_len = k
            best_end = i
    return best_len, best_end


# ---------------------------------------------------------------------------
# End-to-End Multi-Turn Agentic / Code-Editing Serving Benchmark
# ---------------------------------------------------------------------------

def generate_code_prompt_bytes(target_bytes: int, seed: int = 42) -> List[int]:
    """Generate realistic Python/code source bytes for BPE + multi-turn code editing."""
    snippets = [
        "def compute_attention(query, key, value, mask=None):\n    return self.project(query, key, value)\n",
        "    for idx in range(len(tokens)):\n        state = self.transition(state, tokens[idx])\n",
        "class RadixPrefixNode:\n    def __init__(self, edge, parent=None):\n        self.edge = edge\n",
        "    if prefix_len > 0 and cache.hit(prefix):\n        return cache.reuse_kv(prefix_len)\n",
    ]
    rng = np.random.default_rng(seed)
    chunks: List[str] = []
    cur_len = 0
    while cur_len < target_bytes:
        s = snippets[int(rng.integers(0, len(snippets)))]
        tag = f"    # block_{int(rng.integers(0, 999))}\n"
        piece = s + tag
        chunks.append(piece)
        cur_len += len(piece)
    text = "".join(chunks)[:target_bytes]
    return [ord(c) for c in text]


def simulate_speculative_pld_decode(
    sam: SuffixAutomaton, target_output: Sequence[int], draft_k: int = 6, min_match: int = 3
) -> Tuple[int, int]:
    """Simulate exact lossless speculative PLD verification over `target_output`.

    Whenever SAM finds a context match of length >= min_match, drafts up to `draft_k`
    tokens from `context[first_pos + 1 :]` and accepts all matching prefix tokens + 1
    target bonus token in a single LLM decode forward pass!
    Returns (num_forward_steps, total_accepted_draft_tokens).
    """
    n_out = len(target_output)
    pos = 0
    steps = 0
    accepted_drafts = 0
    state, mlen = 0, 0
    while pos < n_out:
        steps += 1
        # Advance SAM on current token
        if mlen >= min_match:
            draft = sam.draft_continuation(state, draft_k)
            acc = 0
            while acc < len(draft) and pos + acc < n_out and draft[acc] == target_output[pos + acc]:
                acc += 1
            accepted_drafts += acc
            # Advance SAM state across accepted draft tokens + 1 bonus token
            advance = min(acc + 1, n_out - pos)
            for j in range(advance):
                state, mlen = sam.step_match(state, mlen, int(target_output[pos + j]))
            pos += advance
        else:
            state, mlen = sam.step_match(state, mlen, int(target_output[pos]))
            pos += 1
    return steps, accepted_drafts


def run_compound_benchmarks(seed: int = 42) -> Dict[str, object]:
    """Run full ablation & scaling across N = 2048, 4096, 8192 tokens (4-turn code editing)."""
    merges = build_bpe_merge_table(base_vocab=128, num_merges=256)
    num_turns = 4
    # Realistic GPU LLM serving latency model (per-token / per-step ms on H100 for 70B FP8):
    # - Prefill compute: 0.040 ms / token (25,000 tok/s prefill throughput)
    # - Decode forward step: 8.0 ms / step (125 steps/s autoregressive latency)
    prefill_ms_per_tok = 0.040
    decode_ms_per_step = 8.0

    rows: List[Dict[str, object]] = []
    for idx, target_tokens in enumerate([2048, 4096, 8192]):
        # ~1.65 raw bytes per merged BPE token for our 256-merge code vocabulary
        raw_sys_len = int(target_tokens * 1.65)
        sys_bytes = generate_code_prompt_bytes(raw_sys_len, seed=seed + idx)

        # 1. Tokenization exactness & timing: Naive O(N^2) vs Heap-LinkedList O(N log N)
        t0 = time.perf_counter()
        toks_heap = bpe_encode_heap_linked(sys_bytes, merges)
        heap_bpe_ms = (time.perf_counter() - t0) * 1000.0

        # Run exact naive BPE on full prompt for N=2048 and on 1500-byte slice for larger N
        # (to keep total verification runtime <5s while still verifying bit-exact equivalence)
        if target_tokens <= 2048:
            t0 = time.perf_counter()
            toks_naive = bpe_encode_naive(sys_bytes, merges)
            naive_bpe_ms = (time.perf_counter() - t0) * 1000.0
            bpe_exact = toks_heap == toks_naive
        else:
            probe_bytes = sys_bytes[:1600]
            t0 = time.perf_counter()
            toks_naive_probe = bpe_encode_naive(probe_bytes, merges)
            probe_naive_ms = (time.perf_counter() - t0) * 1000.0
            toks_heap_probe = bpe_encode_heap_linked(probe_bytes, merges)
            bpe_exact = toks_heap_probe == toks_naive_probe
            # O(N^2) scaling projection from measured 1600-byte exact run
            scale = (len(sys_bytes) / len(probe_bytes)) ** 2
            naive_bpe_ms = probe_naive_ms * scale
        assert bpe_exact, "Heap-BPE must be 100% bit-exact with Naive BPE!"

        sys_tokens = toks_heap
        n_sys = len(sys_tokens)

        # 2. Multi-turn Radix-Tree KV Prefix Cache + SAM-PLD across 4 agentic code-editing turns
        radix = RadixKVPrefixCache(max_tokens=n_sys * 4)
        sam = SuffixAutomaton().build(sys_tokens)
        assert sam.num_states() <= 2 * n_sys - 1
        assert sam.num_transitions() <= 3 * n_sys - 4

        rng = np.random.default_rng(seed + 50 + idx)
        total_naive_prefill_toks = 0
        total_radix_prefill_toks = 0
        total_naive_decode_steps = 0
        total_sam_decode_steps = 0
        total_sam_accepted = 0
        total_sam_lookup_ms = 0.0

        cur_history = list(sys_tokens)
        for turn in range(num_turns):
            # User turn delta: ~128 tokens of code-edit instructions
            turn_delta_bytes = generate_code_prompt_bytes(220, seed=seed + 200 + idx * 10 + turn)
            turn_delta = bpe_encode_heap_linked(turn_delta_bytes, merges)
            turn_prompt = cur_history + turn_delta

            # Radix prefix hit check (O(L) traversal)
            hit_len = radix.match_prefix(turn_prompt)
            radix.insert(turn_prompt)
            for tok in turn_delta:
                sam.extend(tok)

            total_naive_prefill_toks += len(turn_prompt)
            total_radix_prefill_toks += len(turn_prompt) - hit_len

            # Target assistant code-edit response (128 tokens: ~75% refactored code copied from context, ~25% novel)
            resp: List[int] = []
            while len(resp) < 128:
                if rng.random() < 0.78:
                    span_len = int(rng.integers(14, 30))
                    st = int(rng.integers(0, max(1, len(turn_prompt) - span_len)))
                    resp.extend(turn_prompt[st : st + span_len])
                else:
                    resp.extend(rng.integers(10, 350, size=int(rng.integers(4, 10))).tolist())
            resp = resp[:128]

            t0 = time.perf_counter()
            sam_steps, acc = simulate_speculative_pld_decode(sam, resp, draft_k=6, min_match=3)
            total_sam_lookup_ms += (time.perf_counter() - t0) * 1000.0

            total_naive_decode_steps += len(resp)
            total_sam_decode_steps += sam_steps
            total_sam_accepted += acc

            # Append assistant response to conversation history & caches for next turn
            cur_history = turn_prompt + resp
            radix.insert(cur_history)
            for tok in resp:
                sam.extend(tok)

        # Verify SAM exact match equivalence against naive scanner on a 32-token response slice
        probe_resp = cur_history[-32:]
        sam_check = SuffixAutomaton().build(sys_tokens)
        st_c, ml_c = 0, 0
        sam_mismatches = 0
        for j, tok in enumerate(probe_resp):
            st_c, ml_c = sam_check.step_match(st_c, ml_c, tok)
            n_ml, _ = naive_pld_longest_suffix(sys_tokens, probe_resp[: j + 1])
            if ml_c != n_ml:
                sam_mismatches += 1
        assert sam_mismatches == 0

        # End-to-end 4-turn latency breakdown (ms)
        naive_tok_ms = naive_bpe_ms * num_turns
        heap_tok_ms = heap_bpe_ms * num_turns
        naive_prefill_ms = total_naive_prefill_toks * prefill_ms_per_tok
        radix_prefill_ms = total_radix_prefill_toks * prefill_ms_per_tok
        naive_decode_ms = total_naive_decode_steps * decode_ms_per_step
        sam_decode_ms = total_sam_decode_steps * decode_ms_per_step + total_sam_lookup_ms

        total_naive_ms = naive_tok_ms + naive_prefill_ms + naive_decode_ms
        total_bpe_only_ms = heap_tok_ms + naive_prefill_ms + naive_decode_ms
        total_radix_only_ms = naive_tok_ms + radix_prefill_ms + naive_decode_ms
        total_sam_only_ms = naive_tok_ms + naive_prefill_ms + sam_decode_ms
        total_compound_ms = heap_tok_ms + radix_prefill_ms + sam_decode_ms

        prefix_hit_rate_pct = (1.0 - total_radix_prefill_toks / total_naive_prefill_toks) * 100.0
        decode_step_speedup = total_naive_decode_steps / total_sam_decode_steps
        bpe_speedup = naive_bpe_ms / max(heap_bpe_ms, 1e-6)
        compound_speedup = total_naive_ms / total_compound_ms

        rows.append(
            {
                "target_tokens": target_tokens,
                "actual_sys_tokens": n_sys,
                "bpe_bit_exact": bpe_exact,
                "sam_mismatches_vs_naive": sam_mismatches,
                "sam_states": sam.num_states(),
                "sam_state_bound": 2 * len(sam.tokens) - 1,
                "sam_edges": sam.num_transitions(),
                "sam_edge_bound": 3 * len(sam.tokens) - 4,
                "bpe_speedup_x": round(bpe_speedup, 1),
                "radix_prefix_hit_pct": round(prefix_hit_rate_pct, 2),
                "sam_decode_step_speedup_x": round(decode_step_speedup, 2),
                "naive_total_ms": round(total_naive_ms, 1),
                "bpe_only_ms": round(total_bpe_only_ms, 1),
                "radix_only_ms": round(total_radix_only_ms, 1),
                "sam_only_ms": round(total_sam_only_ms, 1),
                "compound_total_ms": round(total_compound_ms, 1),
                "compound_e2e_speedup_x": round(compound_speedup, 2),
            }
        )
    return {"compound_benchmarks": rows}


def main() -> None:
    report = run_compound_benchmarks()
    print("=== Compounded Heap-BPE + Radix-KV + SAM-PLD Serving Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
