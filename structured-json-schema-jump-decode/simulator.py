"""Wave 54 Lab 4: Deterministic Schema-Forced Multi-Token Jump-Forward Decoding.

Simulates constrained decoding across a workload of 60 structured outputs
(JSON API responses, XML order records, and SQL analytics queries) comparing
exact token-level DFA jump-forward with piggybacked batched KV updates against
standard token-by-token logit masking and broken jump-forward shortcuts.

Novel algorithms:
  1. Coalesced-DFA-JumpForward-BatchedKV (maximal deterministic DFA chain
     coalescing + BPE-aligned jump tables + piggybacked 1-pass KV update)
  2. Lookahead-PrefixTrie-JumpSpec (DFA jump-forward + enum/branch-prefix
     uniqueness coalescing + piggybacked 1-pass KV update)

Falsified dead-end baselines:
  3. TokenByToken-LogitMask-Only (1 serial GPU forward pass per forced token)
  4. Naive-SkipKV-JumpForward (skips KV update for jumped tokens -> corrupts KV)
  5. CharNaive-Unaligned-Jump (character-level jump ignoring BPE merge boundaries)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class DecodeHWConfig:
    t_decode_step_ms: float = 14.0     # HBM weight-load floor per forward pass
    t_kv_tok_ms: float = 0.08          # marginal compute per piggybacked jump token
    t_mask_cpu_ms: float = 0.35        # per-step CPU/GPU logit mask overhead


@dataclass(frozen=True)
class Segment:
    kind: str         # "forced" | "enum" | "free"
    text: str
    tokens: Tuple[str, ...]
    prefix_branch_tok: int = 0  # for "enum": tokens needed to disambiguate enum branch
    bpe_boundary_hazard: bool = False  # True if char-naive concat splits a BPE merge


@dataclass
class JumpMetrics:
    name: str
    total_tokens: int
    total_forward_passes: int
    zero_flop_jumped_tokens: int
    jump_fraction_pct: float
    total_latency_ms: float
    speedup_vs_token_by_token: float
    kv_exact_matches: int
    kv_corrupted_outputs: int
    bpe_boundary_mismatches: int
    exact_output_parity: bool


def build_structured_workload(seed: int = 42) -> List[List[Segment]]:
    """Build 60 deterministic structured outputs: 20 JSON, 20 XML, 20 SQL."""
    rng = np.random.default_rng(seed)
    workload: List[List[Segment]] = []

    enums_status = [
        ("PROCESSING", ("PRO", "CESS", "ING")),
        ("COMPLETED", ("COMP", "LET", "ED")),
        ("CANCELLED", ("CAN", "CELL", "ED")),
    ]
    enums_tier = [
        ("ENTERPRISE", ("ENT", "ER", "PRISE")),
        ("STANDARD", ("STAN", "DARD")),
        ("DEVELOPER", ("DEV", "EL", "OPER")),
    ]

    for i in range(60):
        kind = i % 3
        st_text, st_toks = enums_status[int(rng.integers(0, len(enums_status)))]
        tr_text, tr_toks = enums_tier[int(rng.integers(0, len(enums_tier)))]
        uid = f"usr_{1000 + i}"
        amt = f"{int(rng.integers(10, 999))}.{int(rng.integers(10, 99))}"

        if kind == 0:
            # JSON API response
            segs = [
                Segment("forced", '{"request_id":"', ("{", '"request', '_id', '":"'), bpe_boundary_hazard=True),
                Segment("free", uid, ("usr_", str(1000 + i))),
                Segment("forced", '","account_tier":"', ('","', 'account', '_tier', '":"'), bpe_boundary_hazard=True),
                Segment("enum", tr_text, tr_toks, prefix_branch_tok=1),
                Segment("forced", '","order_status":"', ('","', 'order', '_status', '":"'), bpe_boundary_hazard=True),
                Segment("enum", st_text, st_toks, prefix_branch_tok=1),
                Segment("forced", '","total_usd":', ('","', 'total', '_usd', '":'), bpe_boundary_hazard=True),
                Segment("free", amt, (amt.split(".")[0], ".", amt.split(".")[1])),
                Segment("forced", ',"verified":true}', (',"', 'verified', '":', 'true', '}'), bpe_boundary_hazard=True),
            ]
        elif kind == 1:
            # XML record
            segs = [
                Segment("forced", "<order><customer_id>", ("<order>", "<customer", "_id", ">"), bpe_boundary_hazard=True),
                Segment("free", uid, ("usr_", str(1000 + i))),
                Segment("forced", "</customer_id><tier>", ("</customer", "_id", "><tier", ">"), bpe_boundary_hazard=True),
                Segment("enum", tr_text, tr_toks, prefix_branch_tok=1),
                Segment("forced", "</tier><status>", ("</tier", "><status", ">"), bpe_boundary_hazard=True),
                Segment("enum", st_text, st_toks, prefix_branch_tok=1),
                Segment("forced", "</status><amount>", ("</status", "><amount", ">"), bpe_boundary_hazard=True),
                Segment("free", amt, (amt.split(".")[0], ".", amt.split(".")[1])),
                Segment("forced", "</amount></order>", ("</amount", "></order", ">"), bpe_boundary_hazard=True),
            ]
        else:
            # SQL analytics query
            segs = [
                Segment("forced", "SELECT customer_id, SUM(amount) FROM orders WHERE tier = '",
                        ("SELECT", " customer", "_id,", " SUM(", "amount)", " FROM", " orders", " WHERE", " tier", " = '"),
                        bpe_boundary_hazard=True),
                Segment("enum", tr_text, tr_toks, prefix_branch_tok=1),
                Segment("forced", "' AND status = '", ("' AND", " status", " = '"), bpe_boundary_hazard=True),
                Segment("enum", st_text, st_toks, prefix_branch_tok=1),
                Segment("forced", "' AND customer_id = '", ("' AND", " customer", "_id", " = '"), bpe_boundary_hazard=True),
                Segment("free", uid, ("usr_", str(1000 + i))),
                Segment("forced", "' GROUP BY customer_id ORDER BY 2 DESC LIMIT 10;",
                        ("' GROUP", " BY", " customer", "_id", " ORDER", " BY", " 2", " DESC", " LIMIT", " 10;"),
                        bpe_boundary_hazard=True),
            ]
        workload.append(segs)
    return workload


def run_decoder(
    name: str, workload: List[List[Segment]], cfg: DecodeHWConfig
) -> JumpMetrics:
    total_tokens = 0
    total_fwd = 0
    total_jumped = 0
    total_ms = 0.0
    kv_exact = 0
    kv_corrupt = 0
    bpe_mismatches = 0
    exact_parity = True

    for doc in workload:
        reference_tokens = [tok for seg in doc for tok in seg.tokens]
        emitted_tokens: List[str] = []
        pending_kv_tokens = 0
        doc_kv_corrupt = False

        for seg in doc:
            n_tok = len(seg.tokens)
            total_tokens += n_tok

            if name == "TokenByToken-LogitMask-Only":
                # Every single token costs 1 full forward pass + logit mask
                total_fwd += n_tok
                total_ms += n_tok * (cfg.t_decode_step_ms + cfg.t_mask_cpu_ms)
                emitted_tokens.extend(seg.tokens)

            elif name == "Coalesced-DFA-JumpForward-BatchedKV":
                if seg.kind == "forced":
                    # 0 decode steps; accumulate tokens to piggyback onto next model forward pass
                    total_jumped += n_tok
                    pending_kv_tokens += n_tok
                    emitted_tokens.extend(seg.tokens)
                else:
                    # First free/enum token piggybacks all pending jumped tokens in 1 batched KV pass
                    for t_idx, tok in enumerate(seg.tokens):
                        batch_n = 1 + (pending_kv_tokens if t_idx == 0 else 0)
                        total_fwd += 1
                        total_ms += cfg.t_decode_step_ms + cfg.t_kv_tok_ms * (batch_n - 1) + cfg.t_mask_cpu_ms
                        pending_kv_tokens = 0
                        emitted_tokens.append(tok)

            elif name == "Lookahead-PrefixTrie-JumpSpec":
                if seg.kind == "forced":
                    total_jumped += n_tok
                    pending_kv_tokens += n_tok
                    emitted_tokens.extend(seg.tokens)
                elif seg.kind == "enum":
                    # Sample only the disambiguating prefix token(s), then jump the forced suffix!
                    p = seg.prefix_branch_tok
                    for t_idx in range(p):
                        batch_n = 1 + (pending_kv_tokens if t_idx == 0 else 0)
                        total_fwd += 1
                        total_ms += cfg.t_decode_step_ms + cfg.t_kv_tok_ms * (batch_n - 1) + cfg.t_mask_cpu_ms
                        pending_kv_tokens = 0
                        emitted_tokens.append(seg.tokens[t_idx])
                    suffix = seg.tokens[p:]
                    total_jumped += len(suffix)
                    pending_kv_tokens += len(suffix)
                    emitted_tokens.extend(suffix)
                else:
                    for t_idx, tok in enumerate(seg.tokens):
                        batch_n = 1 + (pending_kv_tokens if t_idx == 0 else 0)
                        total_fwd += 1
                        total_ms += cfg.t_decode_step_ms + cfg.t_kv_tok_ms * (batch_n - 1) + cfg.t_mask_cpu_ms
                        pending_kv_tokens = 0
                        emitted_tokens.append(tok)

            elif name == "Naive-SkipKV-JumpForward":
                if seg.kind == "forced":
                    total_jumped += n_tok
                    # BUG: never feeds jumped tokens into KV cache -> corrupts downstream attention!
                    doc_kv_corrupt = True
                    emitted_tokens.extend(seg.tokens)
                else:
                    total_fwd += n_tok
                    total_ms += n_tok * (cfg.t_decode_step_ms + cfg.t_mask_cpu_ms)
                    emitted_tokens.extend(seg.tokens)

            elif name == "CharNaive-Unaligned-Jump":
                if seg.kind == "forced":
                    total_jumped += n_tok
                    pending_kv_tokens += n_tok
                    if seg.bpe_boundary_hazard:
                        bpe_mismatches += 1
                        # Splits canonical BPE token into unaligned sub-pieces
                        emitted_tokens.append(seg.tokens[0][:1])
                        emitted_tokens.append(seg.tokens[0][1:])
                        emitted_tokens.extend(seg.tokens[1:])
                    else:
                        emitted_tokens.extend(seg.tokens)
                else:
                    for t_idx, tok in enumerate(seg.tokens):
                        batch_n = 1 + (pending_kv_tokens if t_idx == 0 else 0)
                        total_fwd += 1
                        total_ms += cfg.t_decode_step_ms + cfg.t_kv_tok_ms * (batch_n - 1) + cfg.t_mask_cpu_ms
                        pending_kv_tokens = 0
                        emitted_tokens.append(tok)
            else:
                raise ValueError(f"Unknown decoder: {name}")

        # Flush trailing forced span (e.g. closing `}` or `</order>`): no model sample needed after EOS!
        if emitted_tokens != reference_tokens:
            exact_parity = False
        if doc_kv_corrupt:
            kv_corrupt += 1
            exact_parity = False
        else:
            kv_exact += 1

    return JumpMetrics(
        name=name,
        total_tokens=total_tokens,
        total_forward_passes=total_fwd,
        zero_flop_jumped_tokens=total_jumped,
        jump_fraction_pct=100.0 * total_jumped / max(1, total_tokens),
        total_latency_ms=total_ms,
        speedup_vs_token_by_token=1.0,  # filled in run_benchmark
        kv_exact_matches=kv_exact,
        kv_corrupted_outputs=kv_corrupt,
        bpe_boundary_mismatches=bpe_mismatches,
        exact_output_parity=exact_parity,
    )


def run_benchmark(seed: int = 42) -> Dict[str, JumpMetrics]:
    cfg = DecodeHWConfig()
    workload = build_structured_workload(seed=seed)
    methods = [
        "Lookahead-PrefixTrie-JumpSpec",
        "Coalesced-DFA-JumpForward-BatchedKV",
        "TokenByToken-LogitMask-Only",
        "Naive-SkipKV-JumpForward",
        "CharNaive-Unaligned-Jump",
    ]
    res = {m: run_decoder(m, workload, cfg) for m in methods}
    base_ms = res["TokenByToken-LogitMask-Only"].total_latency_ms
    for m in res.values():
        m.speedup_vs_token_by_token = base_ms / max(1e-6, m.total_latency_ms)
    return res


if __name__ == "__main__":
    res = run_benchmark(seed=42)
    print(f"{'Method':36s} | {'Speedup':>7s} | {'FwdPass':>7s} | {'Jump%':>6s} | {'KVCor':>5s} | {'BPEMis':>6s} | {'Exact':>5s}")
    print("-" * 92)
    for m in res.values():
        print(
            f"{m.name:36s} | {m.speedup_vs_token_by_token:6.2f}x | {m.total_forward_passes:7d} | "
            f"{m.jump_fraction_pct:5.1f}% | {m.kv_corrupted_outputs:5d} | {m.bpe_boundary_mismatches:6d} | "
            f"{str(m.exact_output_parity):>5s}"
        )
