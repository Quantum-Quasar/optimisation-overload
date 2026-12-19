"""
SGLang Compressed-FSM Jump-Forward Structured Decoding Simulator
(inspired by `sgl-project/sglang` compressed finite-state machine decoding).

Implements:
  1. Real JSON-Schema / Regex DFA Compiler (`SchemaDFA`) supporting:
       - Deterministic boilerplate literals (`{"name": "`, `", "age": `, `}`)
       - Variable-length string & integer fields (`[a-z0-9_]+`, `[0-9]+`)
       - Branching enum & boolean fields (`"admin"|"user"|"guest"`, `true|false`)
       - Optional fields (branching between `, "note": "` and `}`)
       - Nested JSON objects (`tool_call`)
  2. Singular-Edge Path Compressor (`compress_dfa`):
       - Collapses maximal chains of states with `len(transitions[s]) == 1` into single
         jump strings `(jumped_span, target_state)` executed with ZERO LLM forward passes.
  3. BPE Multi-Character Tokenizer & Retokenization Handler:
       - Demonstrates exact canonical token sequence preservation via retokenize-and-prefill
         vs raw character-concatenation BPE boundary drift.
  4. Deterministic Autoregressive Mock LLM comparing:
       (a) Naive Token-by-Token Constrained Masking (1 LLM forward pass per char/token)
       (b) SGLang Jump-Forward Compressed-FSM Decoding (0 LLM forward passes on singular spans,
           fast batched prefill of jumped tokens)
     across 3 realistic nested JSON schemas (`user_profile`, `tool_call`, `invoice_record`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


# ============================================================================
# 1. JSON-Schema DFA Compiler & Singular-Edge Path Compressor
# ============================================================================


@dataclass
class SchemaDFA:
    """Character-level Deterministic Finite Automaton for structured JSON schemas."""

    name: str
    start_state: int
    accept_states: Set[int]
    transitions: Dict[int, Dict[str, int]]  # state -> {char: next_state}

    def is_singular(self, state: int) -> bool:
        """True iff `state` has strictly 1 valid outgoing char and is not accepting."""
        return (state not in self.accept_states) and (len(self.transitions.get(state, {})) == 1)

    def validate_string(self, text: str) -> bool:
        s = self.start_state
        for ch in text:
            nxt = self.transitions.get(s, {}).get(ch)
            if nxt is None:
                return False
            s = nxt
        return s in self.accept_states


class DFABuilder:
    """Composable builder for JSON-schema DFAs (literals, enums, regexes, optionals)."""

    def __init__(self) -> None:
        self._next_id = 1
        self.transitions: Dict[int, Dict[str, int]] = {0: {}}

    def new_state(self) -> int:
        sid = self._next_id
        self._next_id += 1
        self.transitions[sid] = {}
        return sid

    def add_edge(self, src: int, ch: str, dst: int) -> None:
        assert len(ch) == 1
        if ch in self.transitions[src]:
            assert self.transitions[src][ch] == dst, f"Non-deterministic edge on {src!r}, {ch!r}"
        self.transitions[src][ch] = dst

    def add_literal(self, src: int, literal: str) -> int:
        cur = src
        for ch in literal:
            nxt = self.new_state()
            self.add_edge(cur, ch, nxt)
            cur = nxt
        return cur

    def add_enum(self, src: int, options: Sequence[str]) -> int:
        """Compile a prefix-tree (trie) for disjoint string options converging to one end state."""
        end = self.new_state()
        for opt in options:
            assert len(opt) >= 1
            cur = src
            for i, ch in enumerate(opt):
                is_last = i == len(opt) - 1
                if is_last:
                    self.add_edge(cur, ch, end)
                else:
                    if ch in self.transitions[cur]:
                        cur = self.transitions[cur][ch]
                    else:
                        nxt = self.new_state()
                        self.add_edge(cur, ch, nxt)
                        cur = nxt
        return end

    def add_bounded_charset(
        self, src: int, alphabet: str, min_len: int, max_len: int, terminator: str
    ) -> int:
        """
        Match `alphabet{min_len, max_len}` followed by a 1-char `terminator` (e.g., `"` or `,`).
        Every state before `min_len` only accepts `alphabet`; states in `[min_len, max_len)` accept
        `alphabet` OR `terminator`; state `max_len` only accepts `terminator` (singular!).
        """
        assert len(terminator) == 1 and terminator not in alphabet
        end = self.new_state()
        cur = src
        for step in range(max_len):
            nxt = self.new_state()
            for ch in alphabet:
                self.add_edge(cur, ch, nxt)
            if step >= min_len:
                self.add_edge(cur, terminator, end)
            cur = nxt
        # At max_len, only terminator is valid (singular edge!)
        self.add_edge(cur, terminator, end)
        return end


def build_user_profile_dfa() -> SchemaDFA:
    """
    Schema:
      {"id": <digits 3..5>, "username": "<alnum 4..8>", "role": "admin"|"user"|"guest",
       "verified": true|false, "tier": "pro"|"free"(, "org": "<alnum 3..6>")?}
    """
    b = DFABuilder()
    s = b.add_literal(0, '{"id": ')
    s = b.add_enum(s, list("123456789"))
    s = b.add_bounded_charset(s, "0123456789", 2, 4, ",")
    s = b.add_literal(s, ' "username": "')
    s = b.add_bounded_charset(s, "abcdefghijklmnopqrstuvwxyz0123456789_", 4, 8, '"')
    s = b.add_literal(s, ', "role": "')
    s = b.add_enum(s, ["admin", "user", "guest"])
    s = b.add_literal(s, '", "verified": ')
    s = b.add_enum(s, ["true", "false"])
    s = b.add_literal(s, ', "tier": "')
    s = b.add_enum(s, ["pro", "free"])
    s = b.add_literal(s, '"')
    # Optional field: branch on `,` vs `}`
    end = b.new_state()
    b.add_edge(s, "}", end)
    opt = b.new_state()
    b.add_edge(s, ",", opt)
    opt = b.add_literal(opt, ' "org": "')
    opt = b.add_bounded_charset(opt, "abcdefghijklmnopqrstuvwxyz", 3, 6, '"')
    b.add_edge(opt, "}", end)
    return SchemaDFA(
        name="user_profile",
        start_state=0,
        accept_states={end},
        transitions=b.transitions,
    )


def build_tool_call_dfa() -> SchemaDFA:
    """
    Nested JSON schema:
      {"type": "function", "function": {"name": "get_weather"|"search_docs",
       "arguments": {"location": "<alpha 4..8>", "units": "celsius"|"fahrenheit",
       "include_forecast": true|false}}}
    """
    b = DFABuilder()
    s = b.add_literal(0, '{"type": "function", "function": {"name": "')
    s = b.add_enum(s, ["get_weather", "search_docs"])
    s = b.add_literal(s, '", "arguments": {"location": "')
    s = b.add_bounded_charset(s, "abcdefghijklmnopqrstuvwxyz", 4, 8, '"')
    s = b.add_literal(s, ', "units": "')
    s = b.add_enum(s, ["celsius", "fahrenheit"])
    s = b.add_literal(s, '", "include_forecast": ')
    s = b.add_enum(s, ["true", "false"])
    s = b.add_literal(s, "}}}")
    return SchemaDFA(
        name="tool_call",
        start_state=0,
        accept_states={s},
        transitions=b.transitions,
    )


def build_invoice_record_dfa() -> SchemaDFA:
    """
    Schema:
      {"invoice_id": "INV-<digits 4..6>", "customer": "<alpha 4..7>",
       "currency": "USD"|"EUR", "amount_cents": <digits 3..5>,
       "status": "paid"|"pending"|"overdue", "tax_exempt": true|false}
    """
    b = DFABuilder()
    s = b.add_literal(0, '{"invoice_id": "INV-')
    s = b.add_bounded_charset(s, "0123456789", 4, 6, '"')
    s = b.add_literal(s, ', "customer": "')
    s = b.add_bounded_charset(s, "abcdefghijklmnopqrstuvwxyz", 4, 7, '"')
    s = b.add_literal(s, ', "currency": "')
    s = b.add_enum(s, ["USD", "EUR"])
    s = b.add_literal(s, '", "amount_cents": ')
    s = b.add_enum(s, list("123456789"))
    s = b.add_bounded_charset(s, "0123456789", 2, 4, ",")
    s = b.add_literal(s, ' "status": "')
    s = b.add_enum(s, ["paid", "pending", "overdue"])
    s = b.add_literal(s, '", "tax_exempt": ')
    s = b.add_enum(s, ["true", "false"])
    s = b.add_literal(s, "}")
    return SchemaDFA(
        name="invoice_record",
        start_state=0,
        accept_states={s},
        transitions=b.transitions,
    )


def compress_dfa(dfa: SchemaDFA) -> Dict[int, Tuple[str, int]]:
    """
    SGLang Compressed-FSM singular-edge path compressor:
    For every singular state `s`, follow unique outgoing edges until reaching a
    branching state (`len(edges) > 1`) or accepting state, returning
    `jump_table[s] = (jumped_string, target_state)`.
    """
    jump_table: Dict[int, Tuple[str, int]] = {}
    for s in dfa.transitions:
        if not dfa.is_singular(s):
            continue
        chars: List[str] = []
        cur = s
        visited: Set[int] = set()
        while dfa.is_singular(cur) and cur not in visited:
            visited.add(cur)
            ch, nxt = next(iter(dfa.transitions[cur].items()))
            chars.append(ch)
            cur = nxt
        if chars:
            jump_table[s] = ("".join(chars), cur)
    return jump_table


# ============================================================================
# 2. BPE Multi-Character Tokenizer & Retokenization Handler
# ============================================================================


JSON_BPE_MERGES: Tuple[str, ...] = (
    '": "',
    '", "',
    '{"',
    '": ',
    '", ',
    '}}}',
    'true',
    'false',
    'function',
    'arguments',
    'location',
    'celsius',
    'fahrenheit',
    'INV-',
    'USD',
    'EUR',
)


def bpe_encode(text: str) -> List[str]:
    """Deterministic greedy longest-match BPE-style tokenizer for JSON strings."""
    tokens: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        matched = None
        for tok in JSON_BPE_MERGES:
            if text.startswith(tok, i):
                matched = tok
                break
        if matched is not None:
            tokens.append(matched)
            i += len(matched)
        else:
            tokens.append(text[i])
            i += 1
    return tokens


def retokenize_after_jump(prefix_tokens: List[str], jumped_span: str) -> List[str]:
    """
    SGLang retokenize-and-prefill: reconstruct canonical string `''.join(prefix_tokens) + jumped_span`
    and re-encode with BPE so token boundaries spanning the jump seam remain bit-exact!
    """
    canonical = "".join(prefix_tokens) + jumped_span
    return bpe_encode(canonical)


# ============================================================================
# 3. Deterministic Autoregressive Mock LLM & Constrained Decoders
# ============================================================================


def _mock_llm_select_token(prefix: str, valid_chars: Sequence[str], seed: int) -> str:
    """
    Deterministic mock LLM sampler conditioned solely on `(seed, prefix)` and masked to
    `valid_chars`. Because it depends ONLY on the exact decoded prefix string, any engine
    that reaches the same prefix with the same valid set draws the BIT-EXACT same token!
    """
    assert len(valid_chars) >= 1
    if len(valid_chars) == 1:
        return valid_chars[0]
    ordered = sorted(valid_chars)
    digest = hashlib.sha256(f"{seed}:{prefix}".encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "little") % len(ordered)
    return ordered[idx]


@dataclass(frozen=True)
class DecodeBenchmarkResult:
    schema_name: str
    output_text: str
    json_valid: bool
    dfa_valid: bool
    bit_exact_match: bool
    canonical_bpe_match: bool
    total_chars: int
    naive_forward_passes: int
    jump_forward_passes: int
    jumped_chars: int
    jump_events: int
    forward_pass_reduction_x: float
    naive_latency_ms: float
    jump_latency_ms: float
    latency_speedup_x: float


def decode_naive_constrained(dfa: SchemaDFA, seed: int = 2026) -> Tuple[str, int]:
    """Naive token-by-token constrained decoding: 1 full LLM forward pass per char."""
    s = dfa.start_state
    out: List[str] = []
    fps = 0
    while s not in dfa.accept_states:
        edges = dfa.transitions[s]
        ch = _mock_llm_select_token("".join(out), list(edges.keys()), seed)
        out.append(ch)
        s = edges[ch]
        fps += 1
    return "".join(out), fps


def decode_sglang_jump_forward(
    dfa: SchemaDFA,
    jump_table: Dict[int, Tuple[str, int]],
    seed: int = 2026,
) -> Tuple[str, int, int, int, List[str]]:
    """
    SGLang Compressed-FSM Jump-Forward Decoding:
      - At any singular state `s in jump_table`: emit the ENTIRE deterministic span with
        ZERO LLM forward passes and retokenize cleanly at the boundary!
      - At any branching state: run 1 masked LLM forward pass.
    Returns: `(output_text, forward_passes, jumped_chars, jump_events, bpe_tokens)`.
    """
    s = dfa.start_state
    out: List[str] = []
    bpe_tokens: List[str] = []
    fps = 0
    jumped_chars = 0
    jump_events = 0

    while s not in dfa.accept_states:
        if s in jump_table:
            span, nxt = jump_table[s]
            out.append(span)
            bpe_tokens = retokenize_after_jump(bpe_tokens, span)
            jumped_chars += len(span)
            jump_events += 1
            s = nxt
        else:
            edges = dfa.transitions[s]
            ch = _mock_llm_select_token("".join(out), list(edges.keys()), seed)
            out.append(ch)
            bpe_tokens = retokenize_after_jump(bpe_tokens, ch)
            s = edges[ch]
            fps += 1
    return "".join(out), fps, jumped_chars, jump_events, bpe_tokens


def benchmark_schema(
    dfa: SchemaDFA,
    seed: int = 2026,
    decode_step_ms: float = 18.0,  # Memory-bandwidth-bound autoregressive step (70B FP8/BF16)
    prefill_overhead_ms: float = 1.5,  # Fixed batched prefill launch overhead per jump
    prefill_per_char_ms: float = 0.12,  # Compute-bound batched prefill per jumped char
) -> DecodeBenchmarkResult:
    """Compare Naive Constrained Decoding vs SGLang Jump-Forward on a compiled JSON DFA."""
    jump_table = compress_dfa(dfa)
    naive_text, naive_fps = decode_naive_constrained(dfa, seed=seed)
    jump_text, jump_fps, jumped_chars, jump_events, bpe_tokens = decode_sglang_jump_forward(
        dfa, jump_table, seed=seed
    )

    bit_exact = naive_text == jump_text
    canonical_bpe_ok = bpe_tokens == bpe_encode(naive_text)
    dfa_ok = dfa.validate_string(jump_text)
    try:
        json.loads(jump_text)
        json_ok = True
    except json.JSONDecodeError:
        json_ok = False

    naive_lat = naive_fps * decode_step_ms
    jump_lat = (
        jump_fps * decode_step_ms
        + jump_events * prefill_overhead_ms
        + jumped_chars * prefill_per_char_ms
    )
    return DecodeBenchmarkResult(
        schema_name=dfa.name,
        output_text=jump_text,
        json_valid=json_ok,
        dfa_valid=dfa_ok,
        bit_exact_match=bit_exact,
        canonical_bpe_match=canonical_bpe_ok,
        total_chars=len(jump_text),
        naive_forward_passes=naive_fps,
        jump_forward_passes=jump_fps,
        jumped_chars=jumped_chars,
        jump_events=jump_events,
        forward_pass_reduction_x=naive_fps / float(jump_fps),
        naive_latency_ms=naive_lat,
        jump_latency_ms=jump_lat,
        latency_speedup_x=naive_lat / jump_lat,
    )


def run_all_schema_benchmarks(seed: int = 2026) -> List[DecodeBenchmarkResult]:
    dfas = [build_user_profile_dfa(), build_tool_call_dfa(), build_invoice_record_dfa()]
    return [benchmark_schema(dfa, seed=seed) for dfa in dfas]


def print_summary() -> None:
    print("=== SGLang Compressed-FSM Jump-Forward Structured Decoding Benchmark ===")
    for r in run_all_schema_benchmarks():
        print(
            f"  {r.schema_name:15s} | exact={r.bit_exact_match} bpe={r.canonical_bpe_match} json={r.json_valid} | "
            f"FPs: {r.naive_forward_passes:3d} -> {r.jump_forward_passes:2d} ({r.forward_pass_reduction_x:.2f}x, jumped={r.jumped_chars}/{r.total_chars} in {r.jump_events} jumps) | "
            f"lat: {r.naive_latency_ms:6.1f}ms -> {r.jump_latency_ms:5.1f}ms ({r.latency_speedup_x:.2f}x)"
        )
        print(f"    JSON: {r.output_text}")


if __name__ == "__main__":
    print_summary()
