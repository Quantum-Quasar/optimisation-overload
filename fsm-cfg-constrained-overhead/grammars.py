"""Rule-FSM Pushdown Automaton (RPDA) IR and realistic grammar suite.

Grammars compiled into XGrammar / LLGuidance-compatible Rule-FSM Pushdown Automata:
1. json_flat   : Outlines-style flat typed JSON Schema (single-level object, no recursion).
2. json_nested : Recursive nested JSON Schema (CFG/PDA: Node -> {..., "children": [Node, ...]}).
3. sql_arith   : Recursive SQL-subset WHERE + parenthesized arithmetic/boolean CFG (PDA).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


@dataclass
class RuleFSM:
    """Single grammar rule represented as an FSM with byte edges and sub-rule call edges."""
    rule_id: int
    name: str
    num_states: int = 0
    byte_edges: List[Dict[int, List[int]]] = field(default_factory=list)
    call_edges: List[List[Tuple[int, int]]] = field(default_factory=list)
    eps_edges: List[List[int]] = field(default_factory=list)
    accept_states: Set[int] = field(default_factory=set)

    def new_state(self, accept: bool = False) -> int:
        sid = self.num_states
        self.num_states += 1
        self.byte_edges.append({})
        self.call_edges.append([])
        self.eps_edges.append([])
        if accept:
            self.accept_states.add(sid)
        return sid

    def add_byte(self, src: int, b: int, dst: int) -> None:
        lst = self.byte_edges[src].setdefault(b, [])
        if dst not in lst:
            lst.append(dst)

    def add_bytes(self, src: int, bs: bytes | List[int], dst: int) -> None:
        for b in bs:
            self.add_byte(src, b, dst)

    def add_literal(self, src: int, lit: bytes) -> int:
        """Add a literal byte path, sharing existing deterministic byte edges (prefix-trie)."""
        cur = src
        for b in lit:
            existing = self.byte_edges[cur].get(b)
            if existing:
                cur = existing[0]
            else:
                nxt = self.new_state()
                self.add_byte(cur, b, nxt)
                cur = nxt
        return cur

    def add_call(self, src: int, callee_rule_id: int, dst: int) -> None:
        edge = (callee_rule_id, dst)
        if edge not in self.call_edges[src]:
            self.call_edges[src].append(edge)

    def add_eps(self, src: int, dst: int) -> None:
        if dst not in self.eps_edges[src]:
            self.eps_edges[src].append(dst)


@dataclass
class GrammarIR:
    """Compiled multi-rule Pushdown Automaton (RPDA)."""
    name: str
    rules: List[RuleFSM]
    root_rule: int = 0
    is_recursive: bool = False

    rule_offsets: List[int] = field(default_factory=list)
    total_positions: int = 0

    def finalize(self) -> "GrammarIR":
        self.rule_offsets = []
        off = 0
        for r in self.rules:
            self.rule_offsets.append(off)
            off += r.num_states
        self.total_positions = off
        return self

    def pos_id(self, rule_id: int, local_state: int) -> int:
        return self.rule_offsets[rule_id] + local_state


DIGITS = list(b"0123456789")
DIGITS_NONZERO = list(b"123456789")
IDENT_START = list(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
IDENT_CONT = list(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
JSON_STR_CHARS = [b for b in range(32, 127) if b not in (34, 92)]
JSON_ESC_CHARS = list(b'"\\/bfnrt')


def _build_int_rule(rule_id: int) -> RuleFSM:
    """JSON integer: -?(0 | [1-9][0-9]*)"""
    r = RuleFSM(rule_id, "INT")
    s0 = r.new_state()
    s_neg = r.new_state()
    s_zero = r.new_state(accept=True)
    s_num = r.new_state(accept=True)

    r.add_byte(s0, ord("-"), s_neg)
    r.add_byte(s0, ord("0"), s_zero)
    r.add_bytes(s0, DIGITS_NONZERO, s_num)

    r.add_byte(s_neg, ord("0"), s_zero)
    r.add_bytes(s_neg, DIGITS_NONZERO, s_num)
    r.add_bytes(s_num, DIGITS, s_num)
    return r


def _build_float_rule(rule_id: int) -> RuleFSM:
    """JSON number: -?(0 | [1-9][0-9]*)(.[0-9]+)?"""
    r = RuleFSM(rule_id, "FLOAT")
    s0 = r.new_state()
    s_neg = r.new_state()
    s_zero = r.new_state(accept=True)
    s_num = r.new_state(accept=True)
    s_dot = r.new_state()
    s_frac = r.new_state(accept=True)

    r.add_byte(s0, ord("-"), s_neg)
    r.add_byte(s0, ord("0"), s_zero)
    r.add_bytes(s0, DIGITS_NONZERO, s_num)
    r.add_byte(s_neg, ord("0"), s_zero)
    r.add_bytes(s_neg, DIGITS_NONZERO, s_num)
    r.add_bytes(s_num, DIGITS, s_num)

    r.add_byte(s_zero, ord("."), s_dot)
    r.add_byte(s_num, ord("."), s_dot)
    r.add_bytes(s_dot, DIGITS, s_frac)
    r.add_bytes(s_frac, DIGITS, s_frac)
    return r


def _build_bool_rule(rule_id: int) -> RuleFSM:
    """JSON boolean: true | false"""
    r = RuleFSM(rule_id, "BOOL")
    s0 = r.new_state()
    s_t = r.add_literal(s0, b"true")
    s_f = r.add_literal(s0, b"false")
    r.accept_states.add(s_t)
    r.accept_states.add(s_f)
    return r


def _build_str_rule(rule_id: int) -> RuleFSM:
    """JSON string: \" (JSON_STR_CHARS | \\ JSON_ESC_CHARS)* \" """
    r = RuleFSM(rule_id, "STR")
    s0 = r.new_state()
    s_body = r.new_state()
    s_esc = r.new_state()
    s_end = r.new_state(accept=True)

    r.add_byte(s0, ord('"'), s_body)
    r.add_bytes(s_body, JSON_STR_CHARS, s_body)
    r.add_byte(s_body, ord("\\"), s_esc)
    r.add_bytes(s_esc, JSON_ESC_CHARS, s_body)
    r.add_byte(s_body, ord('"'), s_end)
    return r


def _build_enum_rule(rule_id: int, name: str, values: List[bytes]) -> RuleFSM:
    """String enum rule: \"v1\" | \"v2\" | ..."""
    r = RuleFSM(rule_id, name)
    s0 = r.new_state()
    s_open = r.new_state()
    r.add_byte(s0, ord('"'), s_open)
    for v in values:
        end = r.add_literal(s_open, v + b'"')
        r.accept_states.add(end)
    return r


def _build_str_array_rule(rule_id: int, str_rule_id: int) -> RuleFSM:
    """Array of strings: [ ] | [ STR (, STR)* ]"""
    r = RuleFSM(rule_id, "STR_ARRAY")
    s0 = r.new_state()
    s_open = r.new_state()
    s_after = r.new_state()
    s_end = r.new_state(accept=True)

    r.add_byte(s0, ord("["), s_open)
    r.add_byte(s_open, ord("]"), s_end)
    r.add_call(s_open, str_rule_id, s_after)
    r.add_byte(s_after, ord("]"), s_end)
    s_c = r.add_literal(s_after, b", ")
    r.add_call(s_c, str_rule_id, s_after)
    return r


def build_json_flat_grammar() -> GrammarIR:
    """Outlines-style flat JSON Schema (no recursion, single-level object)."""
    r_root = RuleFSM(0, "JSON_FLAT")
    r_int = _build_int_rule(1)
    r_str = _build_str_rule(2)
    r_enum = _build_enum_rule(3, "STATUS_ENUM", [b"pending", b"active", b"closed"])
    r_float = _build_float_rule(4)
    r_bool = _build_bool_rule(5)
    r_tags = _build_str_array_rule(6, 2)

    s = r_root.new_state()
    s = r_root.add_literal(s, b'{"id": ')
    s_after_id = r_root.new_state()
    r_root.add_call(s, 1, s_after_id)

    s = r_root.add_literal(s_after_id, b', "name": ')
    s_after_name = r_root.new_state()
    r_root.add_call(s, 2, s_after_name)

    s = r_root.add_literal(s_after_name, b', "status": ')
    s_after_status = r_root.new_state()
    r_root.add_call(s, 3, s_after_status)

    s = r_root.add_literal(s_after_status, b', "price": ')
    s_after_price = r_root.new_state()
    r_root.add_call(s, 4, s_after_price)

    s = r_root.add_literal(s_after_price, b', "active": ')
    s_after_active = r_root.new_state()
    r_root.add_call(s, 5, s_after_active)

    s = r_root.add_literal(s_after_active, b', "tags": ')
    s_after_tags = r_root.new_state()
    r_root.add_call(s, 6, s_after_tags)

    s_end = r_root.add_literal(s_after_tags, b"}")
    r_root.accept_states.add(s_end)

    return GrammarIR(
        name="json_flat",
        rules=[r_root, r_int, r_str, r_enum, r_float, r_bool, r_tags],
        root_rule=0,
        is_recursive=False,
    ).finalize()


def build_json_nested_grammar() -> GrammarIR:
    """Recursive nested JSON Schema (true CFG requiring a Pushdown Automaton)."""
    r_node = RuleFSM(0, "NODE")
    r_int = _build_int_rule(1)
    r_str = _build_str_rule(2)
    r_enum = _build_enum_rule(3, "STATUS_ENUM", [b"pending", b"active", b"closed"])
    r_tags = _build_str_array_rule(4, 2)
    r_children = RuleFSM(5, "NODE_ARRAY")

    c0 = r_children.new_state()
    c_open = r_children.new_state()
    c_after = r_children.new_state()
    c_end = r_children.new_state(accept=True)
    r_children.add_byte(c0, ord("["), c_open)
    r_children.add_byte(c_open, ord("]"), c_end)
    r_children.add_call(c_open, 0, c_after)
    r_children.add_byte(c_after, ord("]"), c_end)
    c_comma = r_children.add_literal(c_after, b", ")
    r_children.add_call(c_comma, 0, c_after)

    s = r_node.new_state()
    s = r_node.add_literal(s, b'{"id": ')
    s1 = r_node.new_state()
    r_node.add_call(s, 1, s1)

    s = r_node.add_literal(s1, b', "name": ')
    s2 = r_node.new_state()
    r_node.add_call(s, 2, s2)

    s = r_node.add_literal(s2, b', "status": ')
    s3 = r_node.new_state()
    r_node.add_call(s, 3, s3)

    s = r_node.add_literal(s3, b', "tags": ')
    s4 = r_node.new_state()
    r_node.add_call(s, 4, s4)

    s = r_node.add_literal(s4, b', "children": ')
    s5 = r_node.new_state()
    r_node.add_call(s, 5, s5)

    s_end = r_node.add_literal(s5, b"}")
    r_node.accept_states.add(s_end)

    return GrammarIR(
        name="json_nested",
        rules=[r_node, r_int, r_str, r_enum, r_tags, r_children],
        root_rule=0,
        is_recursive=True,
    ).finalize()


def build_sql_arith_grammar() -> GrammarIR:
    """Recursive SQL-subset SELECT + parenthesized arithmetic/boolean WHERE CFG."""
    r_query = RuleFSM(0, "QUERY")
    r_cols = RuleFSM(1, "COL_LIST")
    r_bool = RuleFSM(2, "BOOL_EXPR")
    r_bterm = RuleFSM(3, "BOOL_TERM")
    r_arith = RuleFSM(4, "ARITH_EXPR")
    r_aterm = RuleFSM(5, "ARITH_TERM")
    r_cmp = RuleFSM(6, "CMP_OP")
    r_ident = RuleFSM(7, "IDENT")
    r_int = _build_int_rule(8)

    i0 = r_ident.new_state()
    i1 = r_ident.new_state(accept=True)
    r_ident.add_bytes(i0, IDENT_START, i1)
    r_ident.add_bytes(i1, IDENT_CONT, i1)

    c0 = r_cmp.new_state()
    for op in (b" = ", b" != ", b" < ", b" > ", b" <= ", b" >= "):
        end = r_cmp.add_literal(c0, op)
        r_cmp.accept_states.add(end)

    cl0 = r_cols.new_state()
    cl1 = r_cols.new_state(accept=True)
    r_cols.add_call(cl0, 7, cl1)
    cl_c = r_cols.add_literal(cl1, b", ")
    r_cols.add_call(cl_c, 7, cl1)

    at0 = r_aterm.new_state()
    at_open = r_aterm.new_state()
    at_in = r_aterm.new_state()
    at_end = r_aterm.new_state(accept=True)
    r_aterm.add_byte(at0, ord("("), at_open)
    r_aterm.add_call(at_open, 4, at_in)
    r_aterm.add_byte(at_in, ord(")"), at_end)
    r_aterm.add_call(at0, 7, at_end)
    r_aterm.add_call(at0, 8, at_end)

    ae0 = r_arith.new_state()
    ae1 = r_arith.new_state(accept=True)
    r_arith.add_call(ae0, 5, ae1)
    for op in (b" + ", b" - ", b" * ", b" / "):
        ae_op = r_arith.add_literal(ae1, op)
        r_arith.add_call(ae_op, 5, ae1)

    bt0 = r_bterm.new_state()
    bt_open = r_bterm.new_state()
    bt_in = r_bterm.new_state()
    bt_end = r_bterm.new_state(accept=True)
    r_bterm.add_byte(bt0, ord("("), bt_open)
    r_bterm.add_call(bt_open, 2, bt_in)
    r_bterm.add_byte(bt_in, ord(")"), bt_end)

    bt_lhs = r_bterm.new_state()
    bt_op = r_bterm.new_state()
    r_bterm.add_call(bt0, 4, bt_lhs)
    r_bterm.add_call(bt_lhs, 6, bt_op)
    r_bterm.add_call(bt_op, 4, bt_end)

    be0 = r_bool.new_state()
    be1 = r_bool.new_state(accept=True)
    r_bool.add_call(be0, 3, be1)
    for op in (b" AND ", b" OR "):
        be_op = r_bool.add_literal(be1, op)
        r_bool.add_call(be_op, 3, be1)

    q0 = r_query.new_state()
    q_sel = r_query.add_literal(q0, b"SELECT ")
    q_cols = r_query.new_state()
    r_query.add_call(q_sel, 1, q_cols)
    q_from = r_query.add_literal(q_cols, b" FROM ")
    q_tbl = r_query.new_state(accept=True)
    r_query.add_call(q_from, 7, q_tbl)
    q_wh = r_query.add_literal(q_tbl, b" WHERE ")
    q_end = r_query.new_state(accept=True)
    r_query.add_call(q_wh, 2, q_end)

    return GrammarIR(
        name="sql_arith",
        rules=[r_query, r_cols, r_bool, r_bterm, r_arith, r_aterm, r_cmp, r_ident, r_int],
        root_rule=0,
        is_recursive=True,
    ).finalize()


def build_sample_outputs() -> Dict[str, bytes]:
    """Deterministic valid strings for each grammar used for parity & benchmark trajectories."""
    return {
        "json_flat": (
            b'{"id": 42, "name": "alpha_item", "status": "active", '
            b'"price": 19.99, "active": true, "tags": ["fast", "gpu", "llm"]}'
        ),
        "json_nested": (
            b'{"id": 1, "name": "root", "status": "active", "tags": ["top"], '
            b'"children": [{"id": 2, "name": "child_a", "status": "pending", '
            b'"tags": ["leaf", "v2"], "children": []}, '
            b'{"id": 3, "name": "child_b", "status": "closed", '
            b'"tags": [], "children": [{"id": 4, "name": "grand", '
            b'"status": "active", "tags": ["deep"], "children": []}]}]}'
        ),
        "sql_arith": (
            b"SELECT id, amount, total FROM orders WHERE "
            b"(amount + tax * 2 >= 100 AND (age > 18 OR status = 1))"
        ),
    }
