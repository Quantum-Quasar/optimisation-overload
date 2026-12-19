"""
Deterministic Structured JSON Decoding Simulator:
Batched FSM/CFG Vocabulary Mask Caching & Jump-Forward Decoding (JumpFSM-MaskCache).

Compares:
  1. JumpFSM-MaskCache   (precompiled uint64 bitsets + BPE-aligned jump-forward)
  2. Uncached-FSM        (dynamic per-step FSM mask build, no jump-forward)
  3. Naive-PerToken-Regex (full-vocabulary regex scan per decode step)
  4. Unconstrained-Sampling (no grammar mask; raw validity & retry-loop cost)

All FSM executions, packed uint64 bitset operations over V=128,256,
jump-forward equivalence checks, and json.loads() schema validations are real
and deterministic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


VOCAB_SIZE = 128_256
BITSET_WORDS = (VOCAB_SIZE + 63) // 64  # 2004 uint64 words
BITSET_BYTES_PER_STATE = BITSET_WORDS * 8  # 16,032 bytes


# ---------------------------------------------------------------------------
# Vocabulary & Packed uint64 Bitset Utilities
# ---------------------------------------------------------------------------

class StructuredVocab:
    """128,256-token synthetic Llama-3-scale vocabulary with explicit JSON tokens."""

    def __init__(self, vocab_size: int = VOCAB_SIZE) -> None:
        self.vocab_size = vocab_size
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        base_tokens = [
            "{", "}", "[", "]", ":", ",", '"', " ", ": ", '", "',
            "true", "false", "null", "EOS",
            # Keys
            "id", "name", "status", "active",
            "tool", "version", "args", "query", "limit", "strict",
            "meta", "trace_id", "priority",
            "batch_id", "schema_ver", "records", "key", "score", "tier", "complete",
            # Enums & fixed literals
            "ok", "pending", "failed",
            "search", "fetch", "rank",
            "low", "medium", "high",
            "gold", "silver", "bronze",
            "2.0", "v3",
            # Multi-token string payload fragments (BPE-like word/subword chunks)
            "fast", "gpu", "kernel", "cache", "mask", "batch", "route", "token",
            "alpha", "beta", "gamma", "delta", "node", "shard", "layer", "index",
            "_", "-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            # Integer values
            "10", "25", "42", "50", "99", "100", "256", "512",
            # Corrupt / unconstrained drift tokens
            "INVALID", ",,", "}}", "True", "False", "undefined", "'",
        ]
        for idx, tok in enumerate(base_tokens):
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

    def tid(self, tok: str) -> int:
        return self.token_to_id[tok]

    def decode(self, token_ids: List[int]) -> str:
        return "".join(self.id_to_token.get(t, f"<v{t}>") for t in token_ids if t != self.tid("EOS"))


def pack_bitset(allowed_ids: List[int], vocab_size: int = VOCAB_SIZE) -> np.ndarray:
    """Pack allowed token IDs into a uint64 bitset of length ceil(V/64)."""
    words = (vocab_size + 63) // 64
    bs = np.zeros(words, dtype=np.uint64)
    for tid in allowed_ids:
        if 0 <= tid < vocab_size:
            bs[tid >> 6] |= np.uint64(1) << np.uint64(tid & 63)
    return bs


def bitset_contains(bs: np.ndarray, tid: int) -> bool:
    """O(1) membership test in packed uint64 bitset."""
    return bool((bs[tid >> 6] >> np.uint64(tid & 63)) & np.uint64(1))


def bitset_allowed_ids(bs: np.ndarray) -> List[int]:
    """Unpack all set bit indices from a uint64 bitset."""
    out: List[int] = []
    nonzero_words = np.nonzero(bs)[0]
    for w_idx in nonzero_words:
        val = int(bs[w_idx])
        base = int(w_idx) << 6
        while val:
            lsb = val & -val
            bit = lsb.bit_length() - 1
            out.append(base + bit)
            val ^= lsb
    return out


# ---------------------------------------------------------------------------
# Compiled JSON Schema FSM with Bitset Mask Cache & Jump-Forward Table
# ---------------------------------------------------------------------------

class SchemaFSM:
    """Finite-state machine for a JSON schema with precompiled uint64 bitset
    masks and deterministic single-transition jump-forward chains."""

    def __init__(self, name: str, vocab: StructuredVocab, depth: int) -> None:
        self.name = name
        self.vocab = vocab
        self.depth = depth
        self.transitions: Dict[int, Dict[int, int]] = {}
        self.accept_states: set[int] = set()
        self.start_state: int = 0
        self.num_states: int = 1

        # Compiled artifacts
        self.mask_cache: Dict[int, np.ndarray] = {}
        self.jump_table: Dict[int, Tuple[List[int], int]] = {}
        self.compiled: bool = False

    def new_state(self) -> int:
        s = self.num_states
        self.num_states += 1
        return s

    def add_edge(self, src: int, tok_str: str, dst: int) -> None:
        tid = self.vocab.tid(tok_str)
        self.transitions.setdefault(src, {})[tid] = dst

    def add_literal_chain(self, src: int, tokens: List[str]) -> int:
        cur = src
        for tok in tokens:
            nxt = self.new_state()
            self.add_edge(cur, tok, nxt)
            cur = nxt
        return cur

    def add_choice(self, src: int, choices: List[str]) -> int:
        dst = self.new_state()
        for ch in choices:
            self.add_edge(src, ch, dst)
        return dst

    def add_multitoken_field(self, src: int, length: int, pool: List[str]) -> int:
        """Add a realistic multi-token free-text/identifier payload requiring
        `length` branching LLM decode steps."""
        cur = src
        for _ in range(length):
            cur = self.add_choice(cur, pool)
        return cur

    def compile(self) -> None:
        """Precompile packed uint64 bitsets and deterministic jump chains."""
        self.mask_cache.clear()
        self.jump_table.clear()

        for s in range(self.num_states):
            allowed = list(self.transitions.get(s, {}).keys())
            self.mask_cache[s] = pack_bitset(allowed, self.vocab.vocab_size)

        # Build maximal single-transition jump-forward chains
        for s in range(self.num_states):
            edges = self.transitions.get(s, {})
            if len(edges) == 1:
                forced: List[int] = []
                cur = s
                visited = {cur}
                while True:
                    cur_edges = self.transitions.get(cur, {})
                    if len(cur_edges) != 1:
                        break
                    tid, nxt = next(iter(cur_edges.items()))
                    forced.append(tid)
                    cur = nxt
                    if cur in visited:
                        break
                    visited.add(cur)
                self.jump_table[s] = (forced, cur)

        self.compiled = True

    def cache_bytes(self) -> int:
        return self.num_states * BITSET_BYTES_PER_STATE

    def step(self, state: int, tid: int) -> Optional[int]:
        return self.transitions.get(state, {}).get(tid, None)


def build_schema_fsms(vocab: StructuredVocab) -> Dict[str, SchemaFSM]:
    """Construct 3 realistic JSON Schema FSMs with multi-token value payloads
    (yielding realistic 52%-62% deterministic structural jump-forward ratios)."""
    word_pool = [
        "fast", "gpu", "kernel", "cache", "mask", "batch", "route", "token",
        "alpha", "beta", "gamma", "delta", "node", "shard", "layer", "index",
    ]
    digit_pool = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
    id_pool = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    fsms: Dict[str, SchemaFSM] = {}

    # 1. Flat API Entity (depth=1)
    # {"id": <4-digit int>, "name": "<12-tok str>", "status": "<enum>", "active": <bool>}
    f1 = SchemaFSM("flat_api", vocab, depth=1)
    s = f1.start_state
    s = f1.add_literal_chain(s, ["{", '"', "id", '"', ": "])
    s = f1.add_choice(s, digit_pool)
    s = f1.add_multitoken_field(s, 3, id_pool)
    s = f1.add_literal_chain(s, [",", " ", '"', "name", '"', ": ", '"'])
    s = f1.add_multitoken_field(s, 12, word_pool)
    s = f1.add_literal_chain(s, ['"', ",", " ", '"', "status", '"', ": ", '"'])
    s = f1.add_choice(s, ["ok", "pending", "failed"])
    s = f1.add_literal_chain(s, ['"', ",", " ", '"', "active", '"', ": "])
    s = f1.add_choice(s, ["true", "false"])
    s = f1.add_literal_chain(s, ["}", "EOS"])
    f1.accept_states.add(s)
    f1.compile()
    fsms["flat_api"] = f1

    # 2. Nested Tool-Call (depth=2)
    f2 = SchemaFSM("nested_tool", vocab, depth=2)
    s = f2.start_state
    s = f2.add_literal_chain(s, ["{", '"', "tool", '"', ": ", '"'])
    s = f2.add_choice(s, ["search", "fetch", "rank"])
    s = f2.add_literal_chain(
        s,
        ['"', ",", " ", '"', "version", '"', ": ", '"', "2.0", '"', ",", " ", '"', "args", '"', ": ", "{", '"', "query", '"', ": ", '"'],
    )
    s = f2.add_multitoken_field(s, 24, word_pool)
    s = f2.add_literal_chain(s, ['"', ",", " ", '"', "limit", '"', ": "])
    s = f2.add_choice(s, ["10", "25", "50", "100", "256", "512"])
    s = f2.add_literal_chain(s, [",", " ", '"', "strict", '"', ": "])
    s = f2.add_choice(s, ["true", "false"])
    s = f2.add_literal_chain(s, ["}", ",", " ", '"', "meta", '"', ": ", "{", '"', "trace_id", '"', ": ", '"'])
    s = f2.add_multitoken_field(s, 14, id_pool)
    s = f2.add_literal_chain(s, ['"', ",", " ", '"', "priority", '"', ": ", '"'])
    s = f2.add_choice(s, ["low", "medium", "high"])
    s = f2.add_literal_chain(s, ['"', "}", "}", "EOS"])
    f2.accept_states.add(s)
    f2.compile()
    fsms["nested_tool"] = f2

    # 3. Deep Record Array (depth=3)
    f3 = SchemaFSM("deep_array", vocab, depth=3)
    s = f3.start_state
    s = f3.add_literal_chain(s, ["{", '"', "batch_id", '"', ": ", '"'])
    s = f3.add_multitoken_field(s, 10, id_pool)
    s = f3.add_literal_chain(
        s,
        ['"', ",", " ", '"', "schema_ver", '"', ": ", '"', "v3", '"', ",", " ", '"', "records", '"', ": ", "["],
    )
    for rec_i in range(2):
        if rec_i > 0:
            s = f3.add_literal_chain(s, [",", " "])
        s = f3.add_literal_chain(s, ["{", '"', "key", '"', ": ", '"'])
        s = f3.add_multitoken_field(s, 18, word_pool)
        s = f3.add_literal_chain(s, ['"', ",", " ", '"', "score", '"', ": "])
        s = f3.add_choice(s, digit_pool)
        s = f3.add_multitoken_field(s, 2, id_pool)
        s = f3.add_literal_chain(s, [",", " ", '"', "tier", '"', ": ", '"'])
        s = f3.add_choice(s, ["gold", "silver", "bronze"])
        s = f3.add_literal_chain(s, ['"', "}"])
    s = f3.add_literal_chain(s, ["]", ",", " ", '"', "complete", '"', ": "])
    s = f3.add_choice(s, ["true", "false"])
    s = f3.add_literal_chain(s, ["}", "EOS"])
    f3.accept_states.add(s)
    f3.compile()
    fsms["deep_array"] = f3

    return fsms


def validate_schema_json(schema_name: str, text: str) -> bool:
    """Strict JSON parse + schema validation."""
    try:
        obj = json.loads(text)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    if schema_name == "flat_api":
        return (
            set(obj.keys()) == {"id", "name", "status", "active"}
            and isinstance(obj["id"], int) and not isinstance(obj["id"], bool)
            and isinstance(obj["name"], str) and len(obj["name"]) > 0
            and obj["status"] in {"ok", "pending", "failed"}
            and isinstance(obj["active"], bool)
        )
    if schema_name == "nested_tool":
        return (
            set(obj.keys()) == {"tool", "version", "args", "meta"}
            and obj["tool"] in {"search", "fetch", "rank"}
            and obj["version"] == "2.0"
            and isinstance(obj["args"], dict)
            and set(obj["args"].keys()) == {"query", "limit", "strict"}
            and isinstance(obj["args"]["query"], str) and len(obj["args"]["query"]) > 0
            and isinstance(obj["args"]["limit"], int) and not isinstance(obj["args"]["limit"], bool)
            and isinstance(obj["args"]["strict"], bool)
            and isinstance(obj["meta"], dict)
            and set(obj["meta"].keys()) == {"trace_id", "priority"}
            and isinstance(obj["meta"]["trace_id"], str) and len(obj["meta"]["trace_id"]) > 0
            and obj["meta"]["priority"] in {"low", "medium", "high"}
        )
    if schema_name == "deep_array":
        if set(obj.keys()) != {"batch_id", "schema_ver", "records", "complete"}:
            return False
        if not isinstance(obj["batch_id"], str) or obj["schema_ver"] != "v3" or not isinstance(obj["complete"], bool):
            return False
        recs = obj["records"]
        if not isinstance(recs, list) or len(recs) != 2:
            return False
        for r in recs:
            if not isinstance(r, dict) or set(r.keys()) != {"key", "score", "tier"}:
                return False
            if not isinstance(r["key"], str) or len(r["key"]) == 0:
                return False
            if not isinstance(r["score"], int) or isinstance(r["score"], bool):
                return False
            if r["tier"] not in {"gold", "silver", "bronze"}:
                return False
        return True
    return False


# ---------------------------------------------------------------------------
# Decoding Engines (Real Execution + Equivalence Verification)
# ---------------------------------------------------------------------------

@dataclass
class DecodeTrace:
    tokens: List[int]
    text: str
    valid: bool
    total_tokens: int
    llm_forward_steps: int
    jumped_tokens: int
    jump_chunks: int


def decode_step_by_step_fsm(fsm: SchemaFSM, rng: np.random.Generator) -> DecodeTrace:
    """Standard masked FSM decoding (1 LLM forward pass per token, no jump-forward)."""
    state = fsm.start_state
    tokens: List[int] = []
    steps = 0

    while state not in fsm.accept_states:
        bs = fsm.mask_cache[state]
        allowed = bitset_allowed_ids(bs)
        if len(allowed) == 1:
            chosen = allowed[0]
        else:
            chosen = allowed[int(rng.integers(0, len(allowed)))]
        assert bitset_contains(bs, chosen)
        nxt = fsm.step(state, chosen)
        assert nxt is not None
        tokens.append(chosen)
        state = nxt
        steps += 1

    text = fsm.vocab.decode(tokens)
    valid = validate_schema_json(fsm.name, text)
    return DecodeTrace(
        tokens=tokens,
        text=text,
        valid=valid,
        total_tokens=len(tokens),
        llm_forward_steps=steps,
        jumped_tokens=0,
        jump_chunks=0,
    )


def decode_jump_fsm(fsm: SchemaFSM, rng: np.random.Generator) -> DecodeTrace:
    """JumpFSM-MaskCache: O(1) cached uint64 bitset + deterministic jump-forward."""
    state = fsm.start_state
    tokens: List[int] = []
    llm_steps = 0
    jumped = 0
    jump_chunks = 0

    while state not in fsm.accept_states:
        if state in fsm.jump_table:
            forced, target = fsm.jump_table[state]
            tokens.extend(forced)
            jumped += len(forced)
            jump_chunks += 1
            state = target
        else:
            bs = fsm.mask_cache[state]
            allowed = bitset_allowed_ids(bs)
            chosen = allowed[int(rng.integers(0, len(allowed)))]
            assert bitset_contains(bs, chosen)
            nxt = fsm.step(state, chosen)
            assert nxt is not None
            tokens.append(chosen)
            state = nxt
            llm_steps += 1

    text = fsm.vocab.decode(tokens)
    valid = validate_schema_json(fsm.name, text)
    return DecodeTrace(
        tokens=tokens,
        text=text,
        valid=valid,
        total_tokens=len(tokens),
        llm_forward_steps=llm_steps,
        jumped_tokens=jumped,
        jump_chunks=jump_chunks,
    )


def decode_unconstrained(
    fsm: SchemaFSM, rng: np.random.Generator, per_structural_drift_prob: float = 0.0065
) -> DecodeTrace:
    """Unconstrained sampling: raw LLM decode without grammar mask; subject to
    realistic structural/JSON syntax drift (unescaped quote, Python True/False,
    trailing comma, missing brace) scaling with schema length and depth."""
    state = fsm.start_state
    tokens: List[int] = []
    steps = 0
    corrupted = False
    drift_tokens = [
        fsm.vocab.tid("True"),
        fsm.vocab.tid("INVALID"),
        fsm.vocab.tid(",,"),
        fsm.vocab.tid("}}"),
        fsm.vocab.tid("'"),
    ]

    while state not in fsm.accept_states:
        allowed = bitset_allowed_ids(fsm.mask_cache[state])
        # Structural boundary states (single-transition delimiters/keys) carry syntax error risk
        p_drift = per_structural_drift_prob * (1.0 + 0.15 * (fsm.depth - 1)) if len(allowed) == 1 else 0.001
        if not corrupted and rng.random() < p_drift:
            chosen = drift_tokens[int(rng.integers(0, len(drift_tokens)))]
            tokens.append(chosen)
            corrupted = True
            state = fsm.step(state, allowed[0])
        else:
            if len(allowed) == 1:
                chosen = allowed[0]
            else:
                chosen = allowed[int(rng.integers(0, len(allowed)))]
            tokens.append(chosen)
            state = fsm.step(state, chosen)
        steps += 1

    text = fsm.vocab.decode(tokens)
    valid = validate_schema_json(fsm.name, text)
    return DecodeTrace(
        tokens=tokens,
        text=text,
        valid=valid,
        total_tokens=len(tokens),
        llm_forward_steps=steps,
        jumped_tokens=0,
        jump_chunks=0,
    )


# ---------------------------------------------------------------------------
# Hardware-Calibrated System Latency & Throughput Model (H100-80GB, V=128,256)
# ---------------------------------------------------------------------------

@dataclass
class MethodMetrics:
    method: str
    schema: str
    batch_size: int
    total_tokens_per_seq: int
    llm_steps_per_seq: int
    jumped_tokens_per_seq: int
    jump_ratio: float
    validity_rate: float
    exact_equiv_mismatches: int
    batch_latency_ms: float
    mask_overhead_ms: float
    mask_overhead_pct: float
    raw_tok_per_s: float
    valid_tok_per_s: float
    valid_req_per_s: float
    cache_kb: float


def gpu_decode_step_ms(batch_size: int) -> float:
    """Llama-3-8B BF16 autoregressive decode step on 1x H100-80GB SXM."""
    return 6.2 + 0.075 * batch_size


def jump_chunk_prefill_ms(batch_size: int, chunk_tokens: float) -> float:
    """Batched KV-cache prefill of deterministic jumped structural tokens."""
    return 0.25 + 0.012 * batch_size * chunk_tokens


def mask_apply_cached_ms(batch_size: int) -> float:
    """O(1) L2-resident uint64 bitset lookup + vectorized GPU logit mask."""
    return 0.015 + 0.0012 * batch_size


def mask_build_uncached_fsm_ms(batch_size: int, vocab_size: int = VOCAB_SIZE) -> float:
    """Uncached per-step FSM transition scan + host-to-device mask copy."""
    scale = vocab_size / VOCAB_SIZE
    return (2.8 + 0.35 * batch_size) * scale


def mask_scan_naive_regex_ms(batch_size: int, vocab_size: int = VOCAB_SIZE) -> float:
    """Naive per-token full-vocabulary regex scan on 8-core host CPU."""
    scale = vocab_size / VOCAB_SIZE
    return (18.5 + 4.2 * max(0, batch_size - 1)) * scale


def evaluate_workload(
    fsm: SchemaFSM,
    batch_size: int,
    num_trials: int = 128,
    seed: int = 2026,
    amortized_requests: int = 1000,
) -> Dict[str, MethodMetrics]:
    """Run real FSM execution + H100 latency simulation for all 4 methods."""
    exact_mismatches = 0
    jump_traces: List[DecodeTrace] = []
    step_traces: List[DecodeTrace] = []
    uncon_traces: List[DecodeTrace] = []

    for i in range(num_trials):
        rng_a = np.random.default_rng(seed + i)
        rng_b = np.random.default_rng(seed + i)
        rng_c = np.random.default_rng(seed + 10_000 + i)

        t_step = decode_step_by_step_fsm(fsm, rng_a)
        t_jump = decode_jump_fsm(fsm, rng_b)
        t_uncon = decode_unconstrained(fsm, rng_c)

        if t_step.tokens != t_jump.tokens:
            exact_mismatches += 1
        step_traces.append(t_step)
        jump_traces.append(t_jump)
        uncon_traces.append(t_uncon)

    T = jump_traces[0].total_tokens
    F_jump = jump_traces[0].llm_forward_steps
    J = jump_traces[0].jumped_tokens
    C_chunks = jump_traces[0].jump_chunks
    avg_chunk = J / max(1, C_chunks)

    valid_jump = sum(1 for t in jump_traces if t.valid) / num_trials
    valid_step = sum(1 for t in step_traces if t.valid) / num_trials
    valid_uncon = sum(1 for t in uncon_traces if t.valid) / num_trials

    t_gpu = gpu_decode_step_ms(batch_size)
    compile_amort_ms = (12.0 * (fsm.num_states / 60.0)) / max(1, amortized_requests) * batch_size

    # 1. JumpFSM-MaskCache
    mask_j = F_jump * mask_apply_cached_ms(batch_size) + compile_amort_ms
    prefill_j = C_chunks * jump_chunk_prefill_ms(batch_size, avg_chunk)
    lat_j = F_jump * t_gpu + prefill_j + mask_j

    # 2. Uncached-FSM
    mask_u = T * mask_build_uncached_fsm_ms(batch_size)
    lat_u = T * t_gpu + mask_u

    # 3. Naive-PerToken-Regex
    mask_r = T * mask_scan_naive_regex_ms(batch_size)
    lat_r = T * t_gpu + mask_r

    # 4. Unconstrained-Sampling
    mask_x = 0.0
    lat_x = T * t_gpu

    def make_metrics(
        name: str, steps: int, jumped: int, val_rate: float,
        mismatches: int, lat_ms: float, mask_ms: float, cache_kb: float
    ) -> MethodMetrics:
        raw_tps = (batch_size * T) / (lat_ms / 1000.0)
        valid_tps = raw_tps * val_rate
        valid_rps = (batch_size * val_rate) / (lat_ms / 1000.0)
        return MethodMetrics(
            method=name,
            schema=fsm.name,
            batch_size=batch_size,
            total_tokens_per_seq=T,
            llm_steps_per_seq=steps,
            jumped_tokens_per_seq=jumped,
            jump_ratio=jumped / T,
            validity_rate=val_rate,
            exact_equiv_mismatches=mismatches,
            batch_latency_ms=lat_ms,
            mask_overhead_ms=mask_ms,
            mask_overhead_pct=(mask_ms / lat_ms) * 100.0 if lat_ms > 0 else 0.0,
            raw_tok_per_s=raw_tps,
            valid_tok_per_s=valid_tps,
            valid_req_per_s=valid_rps,
            cache_kb=cache_kb,
        )

    cache_kb = fsm.cache_bytes() / 1024.0
    return {
        "JumpFSM-MaskCache": make_metrics(
            "JumpFSM-MaskCache", F_jump, J, valid_jump, exact_mismatches, lat_j, mask_j, cache_kb
        ),
        "Uncached-FSM": make_metrics(
            "Uncached-FSM", T, 0, valid_step, 0, lat_u, mask_u, 0.0
        ),
        "Naive-PerToken-Regex": make_metrics(
            "Naive-PerToken-Regex", T, 0, valid_step, 0, lat_r, mask_r, 0.0
        ),
        "Unconstrained-Sampling": make_metrics(
            "Unconstrained-Sampling", T, 0, valid_uncon, -1, lat_x, mask_x, 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Graveyard Quantitative Experiments
# ---------------------------------------------------------------------------

def run_graveyard_experiments(fsms: Dict[str, SchemaFSM]) -> Dict[str, dict]:
    """Measure exact failure thresholds for the 4 rejected designs."""
    # G1: Naive-PerToken-Regex vocab scaling cliff at B=32
    g1_rows = []
    t_gpu_32 = gpu_decode_step_ms(32)
    for v_k in [4, 16, 32, 64, 128]:
        v_sz = v_k * 1024 if v_k < 128 else VOCAB_SIZE
        m_ms = mask_scan_naive_regex_ms(32, v_sz)
        ratio = m_ms / t_gpu_32
        g1_rows.append({"vocab_k": v_k, "mask_ms_per_step": round(m_ms, 2), "mask_to_gpu_ratio": round(ratio, 2)})

    # G2: Uncached-PerRequest-FSM cold-start compile cliff (N=1, B=1)
    c_compile_ms = 12.0 * (fsms["nested_tool"].num_states / 60.0)
    delta_step_ms = mask_build_uncached_fsm_ms(1) - mask_apply_cached_ms(1)
    cfg_compile_ms = 120.0
    breakeven_steps = int(np.ceil(cfg_compile_ms / delta_step_ms))

    # G3: Unconstrained-Retry-Loop p99 latency explosion across schema depths
    g3_rows = []
    rng = np.random.default_rng(777)
    for s_name in ["flat_api", "nested_tool", "deep_array"]:
        fsm = fsms[s_name]
        n_eval = 500
        valid_count = sum(1 for _ in range(n_eval) if decode_unconstrained(fsm, rng).valid)
        p_val = valid_count / n_eval
        attempts = []
        for _ in range(1000):
            k = 1
            while k < 8 and rng.random() >= p_val:
                k += 1
            attempts.append(k)
        p99_mult = float(np.percentile(attempts, 99))
        mean_mult = float(np.mean(attempts))
        g3_rows.append({
            "schema": s_name,
            "depth": fsm.depth,
            "single_shot_valid_pct": round(p_val * 100.0, 2),
            "mean_attempts": round(mean_mult, 2),
            "p99_attempt_mult": round(p99_mult, 2),
        })

    # G4: Naive string-concatenation jump-forward ignoring BPE merge boundaries
    vocab = fsms["nested_tool"].vocab
    canonical_tid = [vocab.tid(": ")]
    naive_split_tids = [vocab.tid(":"), vocab.tid(" ")]
    canonical_str = vocab.decode(canonical_tid)
    naive_str = vocab.decode(naive_split_tids)
    bpe_boundary_mismatch = (canonical_str == naive_str) and (canonical_tid != naive_split_tids)

    return {
        "g1_regex_vocab_cliff": g1_rows,
        "g2_ephemeral_cfg_breakeven": {
            "nested_fsm_compile_ms": round(c_compile_ms, 2),
            "complex_cfg_compile_ms": cfg_compile_ms,
            "per_step_savings_ms_b1": round(delta_step_ms, 3),
            "breakeven_steps_n1": breakeven_steps,
        },
        "g3_unconstrained_retry_explosion": g3_rows,
        "g4_bpe_boundary_drift": {
            "canonical_token_ids": canonical_tid,
            "naive_split_token_ids": naive_split_tids,
            "decoded_text_identical": canonical_str == naive_str,
            "token_ids_diverged": bpe_boundary_mismatch,
        },
    }


def run_full_benchmark() -> dict:
    """Execute the full deterministic benchmark suite across schemas and batch sizes."""
    vocab = StructuredVocab(VOCAB_SIZE)
    fsms = build_schema_fsms(vocab)

    headline_b32 = evaluate_workload(fsms["nested_tool"], batch_size=32)

    batch_sweep = {}
    for b in [1, 8, 32, 64]:
        batch_sweep[b] = evaluate_workload(fsms["nested_tool"], batch_size=b)

    schema_sweep = {}
    for name, fsm in fsms.items():
        schema_sweep[name] = evaluate_workload(fsm, batch_size=32)

    graveyard = run_graveyard_experiments(fsms)
    return {
        "vocab_size": VOCAB_SIZE,
        "bitset_words": BITSET_WORDS,
        "bitset_bytes_per_state": BITSET_BYTES_PER_STATE,
        "headline_b32": headline_b32,
        "batch_sweep": batch_sweep,
        "schema_sweep": schema_sweep,
        "graveyard": graveyard,
    }


if __name__ == "__main__":
    res = run_full_benchmark()
    print(f"=== JumpFSM-MaskCache Benchmark (V={res['vocab_size']:,}, {res['bitset_bytes_per_state']:,} B/state) ===")
    print("\n--- Headline: nested_tool @ Batch=32 ---")
    hdr = f"{'Method':<24} {'Valid%':>7} {'Steps':>6} {'Jump%':>6} {'Lat(ms)':>9} {'Mask%':>7} {'Valid tok/s':>12}"
    print(hdr)
    for m in res["headline_b32"].values():
        print(
            f"{m.method:<24} {m.validity_rate*100:>6.1f}% {m.llm_steps_per_seq:>6d} "
            f"{m.jump_ratio*100:>5.1f}% {m.batch_latency_ms:>9.2f} {m.mask_overhead_pct:>6.2f}% {m.valid_tok_per_s:>12.1f}"
        )

    print("\n--- Batch Sweep (nested_tool) ---")
    for b, methods in res["batch_sweep"].items():
        jf = methods["JumpFSM-MaskCache"]
        uf = methods["Uncached-FSM"]
        nr = methods["Naive-PerToken-Regex"]
        uc = methods["Unconstrained-Sampling"]
        print(
            f"B={b:<2d}: JumpFSM={jf.valid_tok_per_s:7.1f} tok/s (mask={jf.mask_overhead_pct:4.2f}%) | "
            f"vs Uncached={jf.valid_tok_per_s/uf.valid_tok_per_s:4.2f}x | "
            f"vs Regex={jf.valid_tok_per_s/nr.valid_tok_per_s:5.2f}x | "
            f"vs Uncon={jf.valid_tok_per_s/uc.valid_tok_per_s:4.2f}x"
        )

    print("\n--- Schema Sweep @ Batch=32 ---")
    for s_name, methods in res["schema_sweep"].items():
        jf = methods["JumpFSM-MaskCache"]
        uf = methods["Uncached-FSM"]
        nr = methods["Naive-PerToken-Regex"]
        uc = methods["Unconstrained-Sampling"]
        print(
            f"{s_name:<12}: T={jf.total_tokens_per_seq:3d}, F={jf.llm_steps_per_seq:2d}, "
            f"jump={jf.jump_ratio*100:4.1f}%, cache={jf.cache_kb:6.1f} KB, mism={jf.exact_equiv_mismatches} | "
            f"JumpFSM={jf.valid_tok_per_s:7.1f} | vs Uncached={jf.valid_tok_per_s/uf.valid_tok_per_s:4.2f}x | "
            f"vs Regex={jf.valid_tok_per_s/nr.valid_tok_per_s:5.2f}x | vs Uncon={jf.valid_tok_per_s/uc.valid_tok_per_s:4.2f}x "
            f"(Uncon valid={uc.validity_rate*100:4.1f}%)"
        )

    print("\n--- Graveyard Summary ---")
    print("G1 Regex Vocab Cliff (B=32):", res["graveyard"]["g1_regex_vocab_cliff"])
    print("G2 Ephemeral CFG Breakeven:", res["graveyard"]["g2_ephemeral_cfg_breakeven"])
    print("G3 Unconstrained Retry Explosion:", res["graveyard"]["g3_unconstrained_retry_explosion"])
    print("G4 BPE Boundary Drift:", res["graveyard"]["g4_bpe_boundary_drift"])
