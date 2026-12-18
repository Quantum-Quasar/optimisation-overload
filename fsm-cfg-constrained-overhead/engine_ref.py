"""Pure-Python ground-truth RPDA oracle for exact bit-for-bit parity verification.

Implements:
- Exact Pushdown Automaton epsilon-closure, byte-step, and token-step transitions.
- Naive full-V bitmask oracle (ground truth for testing C++20 XGrammar & LLGuidance engines).
- Exact deterministic fast-forward span detector (maximal forced structural prefix).
"""

from __future__ import annotations

from typing import List, Set, Tuple
from grammars import GrammarIR
from vocab import BPEVocab

Stack = Tuple[Tuple[int, int], ...]  # tuple of (rule_id, local_state), top is stack[-1]


class ReferencePDA:
    """Exact pure-Python Rule-FSM Pushdown Automaton."""

    def __init__(self, grammar: GrammarIR):
        self.grammar = grammar

    def initial_stacks(self) -> Set[Stack]:
        return self.epsilon_closure({((self.grammar.root_rule, 0),)})

    def epsilon_closure(self, stacks: Set[Stack]) -> Set[Stack]:
        """Compute exact epsilon/call/pop closure over a set of PDA stacks."""
        closed: Set[Stack] = set(stacks)
        worklist: List[Stack] = list(stacks)
        rules = self.grammar.rules

        while worklist:
            stk = worklist.pop()
            r_id, s_id = stk[-1]
            rule = rules[r_id]

            # 1. Intra-rule epsilon edges
            for nxt_s in rule.eps_edges[s_id]:
                nxt_stk = stk[:-1] + ((r_id, nxt_s),)
                if nxt_stk not in closed:
                    closed.add(nxt_stk)
                    worklist.append(nxt_stk)

            # 2. Sub-rule call edges (push return state, enter callee at state 0)
            for callee_id, ret_s in rule.call_edges[s_id]:
                nxt_stk = stk[:-1] + ((r_id, ret_s), (callee_id, 0))
                if nxt_stk not in closed:
                    closed.add(nxt_stk)
                    worklist.append(nxt_stk)

            # 3. Rule accept (pop to caller)
            if s_id in rule.accept_states and len(stk) > 1:
                popped = stk[:-1]
                if popped not in closed:
                    closed.add(popped)
                    worklist.append(popped)

        return closed

    def step_byte(self, closed_stacks: Set[Stack], b: int) -> Set[Stack]:
        """Consume one byte from an already epsilon-closed stack set; returns raw (unclosed) stacks."""
        out: Set[Stack] = set()
        rules = self.grammar.rules
        for stk in closed_stacks:
            r_id, s_id = stk[-1]
            nxts = rules[r_id].byte_edges[s_id].get(b)
            if nxts:
                prefix = stk[:-1]
                for nxt_s in nxts:
                    out.add(prefix + ((r_id, nxt_s),))
        return out

    def advance_bytes(self, closed_stacks: Set[Stack], data: bytes) -> Set[Stack]:
        """Consume a byte sequence; returns epsilon-closed stack set (empty if invalid)."""
        cur = closed_stacks
        for i, b in enumerate(data):
            raw = self.step_byte(cur, b)
            if not raw:
                return set()
            if i + 1 < len(data):
                cur = self.epsilon_closure(raw)
            else:
                cur = self.epsilon_closure(raw)
        return cur

    def can_accept_bytes(self, closed_stacks: Set[Stack], data: bytes) -> bool:
        """Return True iff `data` is a valid continuation from `closed_stacks`."""
        cur = closed_stacks
        for i, b in enumerate(data):
            raw = self.step_byte(cur, b)
            if not raw:
                return False
            if i + 1 < len(data):
                cur = self.epsilon_closure(raw)
        return True

    def is_complete(self, closed_stacks: Set[Stack]) -> bool:
        """Return True iff the root rule is currently in an accept state with empty caller stack."""
        root = self.grammar.root_rule
        accepts = self.grammar.rules[root].accept_states
        for stk in closed_stacks:
            if len(stk) == 1 and stk[0][0] == root and stk[0][1] in accepts:
                return True
        return False

    def compute_mask(self, closed_stacks: Set[Stack], vocab: BPEVocab) -> bytearray:
        """Naive full-V ground-truth bitmask (1 bit per token, LSB-first in uint32 words)."""
        n_words = (vocab.size + 31) // 32
        words = [0] * n_words
        for tid, tok in enumerate(vocab.tokens):
            if self.can_accept_bytes(closed_stacks, tok):
                words[tid >> 5] |= 1 << (tid & 31)
        out = bytearray(n_words * 4)
        for i, w in enumerate(words):
            out[i * 4 : (i + 1) * 4] = w.to_bytes(4, "little")
        return out

    def forced_prefix(self, closed_stacks: Set[Stack], max_bytes: int = 64) -> bytes:
        """Detect maximal forced deterministic byte sequence when exactly 1 byte is valid at each step.

        Stops if 0 bytes are valid, >1 bytes are valid, or the grammar can already accept (EOS).
        """
        cur = closed_stacks
        forced = bytearray()
        rules = self.grammar.rules
        for _ in range(max_bytes):
            if self.is_complete(cur):
                break
            valid_bytes: Set[int] = set()
            for stk in cur:
                r_id, s_id = stk[-1]
                valid_bytes.update(rules[r_id].byte_edges[s_id].keys())
                if len(valid_bytes) > 1:
                    break
            if len(valid_bytes) != 1:
                break
            b = next(iter(valid_bytes))
            forced.append(b)
            raw = self.step_byte(cur, b)
            cur = self.epsilon_closure(raw)
        return bytes(forced)
