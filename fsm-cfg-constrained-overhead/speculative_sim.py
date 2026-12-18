"""CPU-GPU Overlap, Speculative Grammar Verification, and Fast-Forward Analytical + Empirical Models.

Covers:
1. Async CPU-GPU mask overlap vs. synchronous per-token CPU-GPU barrier dead end.
2. Fast-forward deterministic structural token skipping (exact step reduction on real trajectories).
3. Speculative K-token verification: grammar-aware draft pruning vs. unconstrained draft
   acceptance-rate collapse when grammar sparsity > 99%.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from cpp_bridge import CppGrammarEngine
from vocab import BPEVocab, encode_greedy


@dataclass
class OverlapResult:
    regime: str
    batch_size: int
    gpu_tpot_us: float
    mask_us_per_tok: float
    cpu_threads: int
    async_step_us: float
    sync_step_us: float
    async_overhead_pct: float
    sync_overhead_pct: float
    stalls_gpu_async: bool


def evaluate_cpu_gpu_overlap(
    mask_us_per_tok: float,
    regime: str,
    gpu_tpot_us: float,
    batch_size: int = 1,
    cpu_threads: int = 1,
    vocab_size: int = 128000,
    sync_barrier_us: float = 180.0,
    async_tok_d2h_us: float = 15.0,
) -> OverlapResult:
    """Compute exact step latency under async CPU-GPU overlap vs. synchronous per-token barrier.

    Bitmask H2D transfer size per request is ceil(V/8) bytes (16 KiB at V=128K).
    At PCIe Gen5 x16 effective small-transfer bandwidth (~16 GB/s), 16 KiB takes ~1.0 us/req.
    """
    mask_bytes_per_req = (vocab_size + 7) // 8
    h2d_us = (batch_size * mask_bytes_per_req) / (16e9) * 1e6  # ~1 us per 16 KiB
    cpu_batch_us = (batch_size * mask_us_per_tok) / max(1, cpu_threads)

    # Async overlap: CPU generates next-step masks during GPU forward pass of current step
    cpu_critical_async = async_tok_d2h_us + cpu_batch_us + h2d_us
    async_step_us = max(gpu_tpot_us, cpu_critical_async)

    # Sync barrier (Dead End): GPU waits for cudaStreamSynchronize + CPU mask + H2D every step
    sync_step_us = gpu_tpot_us + sync_barrier_us + cpu_batch_us + h2d_us

    async_overhead_pct = 100.0 * (async_step_us - gpu_tpot_us) / gpu_tpot_us
    sync_overhead_pct = 100.0 * (sync_step_us - gpu_tpot_us) / gpu_tpot_us

    return OverlapResult(
        regime=regime,
        batch_size=batch_size,
        gpu_tpot_us=gpu_tpot_us,
        mask_us_per_tok=mask_us_per_tok,
        cpu_threads=cpu_threads,
        async_step_us=async_step_us,
        sync_step_us=sync_step_us,
        async_overhead_pct=async_overhead_pct,
        sync_overhead_pct=sync_overhead_pct,
        stalls_gpu_async=(cpu_critical_async > gpu_tpot_us),
    )


@dataclass
class FastForwardResult:
    grammar_name: str
    total_bytes: int
    standard_tokens: int
    llm_decode_steps: int
    forced_spans: int
    forced_bytes: int
    forced_tokens_skipped: int
    step_reduction_pct: float


def measure_fast_forward(
    engine: CppGrammarEngine, vocab: BPEVocab, target_bytes: bytes
) -> FastForwardResult:
    """Measure exact LLM decode steps saved by fast-forwarding forced deterministic spans."""
    standard_tids = encode_greedy(vocab, target_bytes)
    engine.reset()

    pos = 0
    n = len(target_bytes)
    llm_steps = 0
    forced_spans = 0
    forced_bytes_total = 0
    forced_tokens_skipped = 0

    tok_to_id = {t: i for i, t in enumerate(vocab.tokens)}
    max_tok_len = max(vocab.lengths)

    while pos < n:
        fp = engine.forced_prefix(max_bytes=64)
        if len(fp) > 0:
            # Verify the forced prefix matches the target bytes (exactness guarantee!)
            assert target_bytes[pos : pos + len(fp)] == fp, (
                f"Forced prefix {fp!r} does not match target {target_bytes[pos:pos+len(fp)]!r}"
            )
            fp_tids = encode_greedy(vocab, fp)
            for tid in fp_tids:
                assert engine.advance(tid), f"Failed to advance forced token {vocab.tokens[tid]!r}"
            pos += len(fp)
            forced_spans += 1
            forced_bytes_total += len(fp)
            forced_tokens_skipped += len(fp_tids)
        else:
            # One real LLM decode step (longest valid BPE token matching target_bytes[pos:])
            chosen_tid = None
            for L in range(min(max_tok_len, n - pos), 0, -1):
                sub = target_bytes[pos : pos + L]
                tid = tok_to_id.get(sub)
                if tid is not None:
                    chosen_tid = tid
                    break
            assert chosen_tid is not None
            assert engine.advance(chosen_tid)
            pos += vocab.lengths[chosen_tid]
            llm_steps += 1

    assert engine.is_complete(), f"Fast-forward trajectory did not complete for {engine.grammar.name}"
    reduction_pct = 100.0 * (len(standard_tids) - llm_steps) / len(standard_tids)
    return FastForwardResult(
        grammar_name=engine.grammar.name,
        total_bytes=n,
        standard_tokens=len(standard_tids),
        llm_decode_steps=llm_steps,
        forced_spans=forced_spans,
        forced_bytes=forced_bytes_total,
        forced_tokens_skipped=forced_tokens_skipped,
        step_reduction_pct=reduction_pct,
    )


@dataclass
class SpeculativeGrammarResult:
    mode: str
    draft_k: int
    base_alpha: float
    p_illegal_draft: float
    effective_alpha: float
    expected_tokens_per_step: float
    step_time_ms: float
    effective_tpot_ms: float
    speedup_vs_ar: float


def expected_accepted_tokens(alpha: float, k: int) -> float:
    """Leviathan et al. exact expected tokens emitted per verify step (draft K + 1 bonus)."""
    if abs(1.0 - alpha) < 1e-9:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def evaluate_speculative_grammar_decoding(
    gpu_target_tpot_ms: float = 11.0,
    draft_cost_ratio: float = 0.08,
    verify_overhead_ratio: float = 0.12,
    draft_k: int = 8,
    base_alpha: float = 0.80,
    mask_us_per_tok: float = 15.0,
    fast_forward_step_reduction_pct: float = 40.0,
) -> List[SpeculativeGrammarResult]:
    """Compare unconstrained speculative drafting (dead end at >99% sparsity) vs.
    grammar-pruned speculative drafting + persistent-stack rollback + fast-forward.

    Parameters match realistic 70B target (11.0 ms TPOT) + 1B/EAGLE draft (0.88 ms/tok).
    """
    t_draft_ms = gpu_target_tpot_ms * draft_cost_ratio
    t_verify_ms = gpu_target_tpot_ms * (1.0 + verify_overhead_ratio)
    mask_ms = mask_us_per_tok / 1000.0

    results: List[SpeculativeGrammarResult] = []

    # 1. Standard Constrained AR baseline (async XGrammar overlap -> ~0 overhead)
    results.append(
        SpeculativeGrammarResult(
            mode="Constrained AR (Async XGrammar)",
            draft_k=0,
            base_alpha=1.0,
            p_illegal_draft=0.0,
            effective_alpha=1.0,
            expected_tokens_per_step=1.0,
            step_time_ms=gpu_target_tpot_ms,
            effective_tpot_ms=gpu_target_tpot_ms,
            speedup_vs_ar=1.0,
        )
    )

    # 2. Dead End: Unconstrained draft when grammar sparsity > 99% (p_illegal = 0.65 and 0.85)
    for label, p_ill in [
        ("Unconstrained Draft (99% sparsity, p_illegal=0.65)", 0.65),
        ("Unconstrained Draft (99.9% sparsity, p_illegal=0.85)", 0.85),
    ]:
        eff_alpha = base_alpha * (1.0 - p_ill)
        exp_toks = expected_accepted_tokens(eff_alpha, draft_k)
        # Draft runs K steps unconstrained; target verifies K+1 tokens + CPU verifies K masks
        step_ms = draft_k * t_draft_ms + t_verify_ms + max(0.0, draft_k * mask_ms - t_verify_ms)
        eff_tpot = step_ms / exp_toks
        results.append(
            SpeculativeGrammarResult(
                mode=label,
                draft_k=draft_k,
                base_alpha=base_alpha,
                p_illegal_draft=p_ill,
                effective_alpha=eff_alpha,
                expected_tokens_per_step=exp_toks,
                step_time_ms=step_ms,
                effective_tpot_ms=eff_tpot,
                speedup_vs_ar=gpu_target_tpot_ms / eff_tpot,
            )
        )

    # 3. Promising: Grammar-Pruned Speculative Drafting + Persistent-Stack Rollback
    # Constraining draft eliminates illegal tokens (p_illegal = 0) and concentrates mass on valid support
    eff_alpha_pruned = min(0.95, base_alpha + 0.05)  # slight boost from shared constrained support
    exp_toks_pruned = expected_accepted_tokens(eff_alpha_pruned, draft_k)
    # Each draft step overlaps its ~15us mask with t_draft_ms (~880us) -> zero stall!
    step_ms_pruned = draft_k * max(t_draft_ms, mask_ms) + t_verify_ms
    eff_tpot_pruned = step_ms_pruned / exp_toks_pruned
    results.append(
        SpeculativeGrammarResult(
            mode="Grammar-Pruned Speculative (Persistent-Stack Rollback)",
            draft_k=draft_k,
            base_alpha=base_alpha,
            p_illegal_draft=0.0,
            effective_alpha=eff_alpha_pruned,
            expected_tokens_per_step=exp_toks_pruned,
            step_time_ms=step_ms_pruned,
            effective_tpot_ms=eff_tpot_pruned,
            speedup_vs_ar=gpu_target_tpot_ms / eff_tpot_pruned,
        )
    )

    # 4. Promising: Grammar-Pruned Speculative + Fast-Forward Forced Structural Tokens
    # Fast-forward emits forced_frac of tokens in zero LLM steps (prefilled in verification pass)
    ff_frac = fast_forward_step_reduction_pct / 100.0
    eff_tpot_ff = eff_tpot_pruned * (1.0 - ff_frac)
    results.append(
        SpeculativeGrammarResult(
            mode=f"Grammar-Pruned Speculative + Fast-Forward (-{fast_forward_step_reduction_pct:.0f}% steps)",
            draft_k=draft_k,
            base_alpha=base_alpha,
            p_illegal_draft=0.0,
            effective_alpha=eff_alpha_pruned,
            expected_tokens_per_step=exp_toks_pruned / (1.0 - ff_frac),
            step_time_ms=step_ms_pruned,
            effective_tpot_ms=eff_tpot_ff,
            speedup_vs_ar=gpu_target_tpot_ms / eff_tpot_ff,
        )
    )

    return results
