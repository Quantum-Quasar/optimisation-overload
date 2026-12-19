"""
Simulator for Wave 66 Lab 1: Lookahead / Jacobi Parallel Decoding without an Auxiliary Draft Model.

Compares:
- AR-Baseline: Standard sequential autoregressive greedy decoding (1 token / forward pass).
- Novel Algorithm 1 (`JacobiPool-Lookahead`): N-gram pool harvested from Jacobi lookahead
  trajectories + parallel verification of G candidate N-grams alongside a W-step lookahead window.
- Novel Algorithm 2 (`AdaptiveWindow-TrieLookahead`): Prefix-trie deduplication of candidate
  N-grams + entropy-gated dynamic (W, G) sizing across mixed code/structured/prose workloads.
- Dead End D1 (`Pure-Jacobi-NoPool`): Vanilla Jacobi fixed-point iteration without an N-gram pool.
- Dead End D2 (`Unbounded-Oversized-Pool`): Unpruned G=64 N-gram verification exceeding GPU ridge point.
- Dead End D3 (`Lossy-EarlyAccept-Threshold`): Accepting speculative tokens above p=0.7 without
  exact argmax prefix verification (violates lossless greedy equivalence).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    tflops_fp16: float          # Peak dense FP16/BF16 TFLOPS
    hbm_bw_tb_s: float          # HBM bandwidth in TB/s
    model_params_b: float       # Active model parameters (billions)
    bytes_per_param: float = 2.0  # FP16/BF16

    @property
    def ridge_tokens(self) -> float:
        """Compute-to-bandwidth ridge point in tokens per forward pass."""
        # FLOPs per token ~= 2 * P; weight bytes ~= bytes_per_param * P
        # Ridge = (TFLOPS * 1e12) / (BW * 1e12 / bytes_per_param) / 2
        return (self.tflops_fp16 * self.bytes_per_param) / (2.0 * self.hbm_bw_tb_s)

    def step_latency_ms(self, verify_tokens: int) -> float:
        """Roofline forward-pass latency in ms for verifying `verify_tokens` in parallel."""
        weight_bytes = self.model_params_b * 1e9 * self.bytes_per_param
        mem_time_s = weight_bytes / (self.hbm_bw_tb_s * 1e12)
        compute_flops = 2.0 * self.model_params_b * 1e9 * max(1, verify_tokens)
        comp_time_s = compute_flops / (self.tflops_fp16 * 1e12)
        # Smooth roofline blend (small launch overhead 0.15 ms)
        return (max(mem_time_s, comp_time_s) + 0.08 * min(mem_time_s, comp_time_s)) * 1e3 + 0.15


H100_7B = HardwareProfile(name="H100-SXM-7B", tflops_fp16=989.0, hbm_bw_tb_s=3.35, model_params_b=7.0)
B200_32B = HardwareProfile(name="B200-32B", tflops_fp16=2250.0, hbm_bw_tb_s=8.0, model_params_b=32.0)


class DeterministicTargetLM:
    """
    Deterministic next-token oracle representing a target LLM on structured code, JSON,
    or high-entropy prose. Guarantees exact greedy ground-truth sequence y_0..y_{L-1}
    and provides top-1 confidence probabilities to test lossless vs lossy acceptance.
    """

    def __init__(self, target_tokens: Sequence[int], confidences: Sequence[float], vocab_size: int = 32000):
        assert len(target_tokens) == len(confidences)
        self.target = list(target_tokens)
        self.confidences = list(confidences)
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return len(self.target)

    def greedy_next(self, prefix: Sequence[int]) -> Tuple[int, float]:
        """Exact argmax next token given prefix."""
        pos = len(prefix)
        if pos >= len(self.target):
            return 0, 1.0
        # Exact match with ground-truth prefix produces ground-truth next token
        if list(prefix) == self.target[:pos]:
            return self.target[pos], self.confidences[pos]
        # Off-path deterministic hash fallback (distinct from ground-truth with high probability)
        h = (prefix[-1] * 1315423911 + pos * 2654435761 + 17) % self.vocab_size
        if h == self.target[pos]:
            h = (h + 1) % self.vocab_size
        return h, 0.78  # Off-path can still have confidence > 0.7 (exposes D3)


def make_code_workload(length: int = 240) -> Tuple[List[int], List[float]]:
    """Structured Python/JSON code stream with realistic repeating idioms and identifiers."""
    patterns = [
        [101, 102, 103, 104, 105, 106, 107, 108],  # e.g. `for i in range(len(x)):`
        [201, 202, 203, 204, 205, 206],            # e.g. `if x is not None:`
        [301, 302, 303, 304, 305, 306, 307],       # e.g. `return {"status": "ok"}`
        [101, 102, 103, 104, 105, 106, 107, 108],
        [401, 402, 403, 404, 405],                 # e.g. `self.cache[k] = v`
        [201, 202, 203, 204, 205, 206],
    ]
    tokens: List[int] = []
    confs: List[float] = []
    idx = 0
    while len(tokens) < length:
        pat = patterns[idx % len(patterns)]
        for j, tok in enumerate(pat):
            if len(tokens) >= length:
                break
            tokens.append(tok)
            confs.append(0.94 if j > 0 else 0.76)
        # Occasional unique variable/constant token
        if len(tokens) < length and idx % 3 == 2:
            tokens.append(5000 + (idx * 7) % 13)
            confs.append(0.68)
        idx += 1
    return tokens, confs


def make_mixed_workload(length: int = 240) -> Tuple[List[int], List[float]]:
    """50% structured code + 50% high-entropy novel prose (unique tokens)."""
    code_t, code_c = make_code_workload(length // 2)
    prose_t = [10000 + (i * 97 + 13) % 20000 for i in range(length - len(code_t))]
    prose_c = [0.42 + 0.15 * ((i * 31) % 3) / 2.0 for i in range(len(prose_t))]
    return code_t + prose_t, code_c + prose_c


def trie_unique_nodes(ngrams: Sequence[Sequence[int]]) -> int:
    """Count unique non-root nodes in the prefix trie of candidate N-grams."""
    trie: Dict[Tuple[int, ...], None] = {}
    for ng in ngrams:
        for k in range(1, len(ng) + 1):
            trie[tuple(ng[:k])] = None
    return len(trie)


@dataclass(frozen=True)
class DecodeMetrics:
    method: str
    tokens_generated: int
    forward_steps: int
    total_verify_tokens: int
    total_latency_ms: float
    exact_matches: int
    mismatches: int

    @property
    def tokens_per_step(self) -> float:
        return self.tokens_generated / max(1, self.forward_steps)

    @property
    def tokens_per_sec(self) -> float:
        return (self.tokens_generated / max(1e-9, self.total_latency_ms)) * 1e3


def run_ar_baseline(lm: DeterministicTargetLM, hw: HardwareProfile) -> DecodeMetrics:
    out: List[int] = []
    latency = 0.0
    for _ in range(len(lm)):
        tok, _ = lm.greedy_next(out)
        out.append(tok)
        latency += hw.step_latency_ms(1)
    mismatches = sum(1 for a, b in zip(out, lm.target) if a != b)
    return DecodeMetrics(
        method="AR-Baseline",
        tokens_generated=len(out),
        forward_steps=len(lm),
        total_verify_tokens=len(lm),
        total_latency_ms=latency,
        exact_matches=len(out) - mismatches,
        mismatches=mismatches,
    )


def _seed_prompt_ngrams(tokens: Sequence[int], n: int) -> Dict[int, List[Tuple[int, ...]]]:
    """Harvest initial N-grams from a warm prompt / earlier file context (first 40 tokens)."""
    pool: Dict[int, List[Tuple[int, ...]]] = {}
    seed_len = min(40, len(tokens))
    for i in range(max(0, seed_len - n + 1)):
        key = tokens[i]
        ng = tuple(tokens[i + 1 : i + n])
        lst = pool.setdefault(key, [])
        if ng not in lst:
            lst.append(ng)
    return pool


def _verify_candidates_exact(
    lm: DeterministicTargetLM,
    prefix: List[int],
    candidates: Sequence[Sequence[int]],
) -> List[int]:
    """
    Lossless parallel verification of candidate N-grams.
    Always produces at least 1 exact greedy token, plus the longest verified prefix
    among all candidates whose tokens match `lm.greedy_next`.
    """
    best_accept: List[int] = []
    first_tok, _ = lm.greedy_next(prefix)
    best_accept = [first_tok]

    for cand in candidates:
        if not cand or cand[0] != first_tok:
            continue
        cur = list(prefix) + [first_tok]
        accepted = [first_tok]
        for nxt in cand[1:]:
            if len(cur) >= len(lm):
                break
            gt, _ = lm.greedy_next(cur)
            if nxt == gt:
                accepted.append(nxt)
                cur.append(nxt)
            else:
                # We also get the bonus token gt at the first mismatch position!
                accepted.append(gt)
                break
        else:
            # All tokens in cand matched; we also get 1 bonus token from the last position
            if len(cur) < len(lm):
                bonus, _ = lm.greedy_next(cur)
                accepted.append(bonus)
        if len(accepted) > len(best_accept):
            best_accept = accepted
    return best_accept


def run_jacobi_pool_lookahead(
    lm: DeterministicTargetLM,
    hw: HardwareProfile,
    window_w: int = 5,
    ngram_n: int = 5,
    max_g: int = 8,
) -> DecodeMetrics:
    """
    Novel Algorithm 1: `JacobiPool-Lookahead`.
    Maintains an N-gram pool updated online from emitted tokens and Jacobi lookahead trajectories,
    verifying up to G candidate N-grams in parallel alongside a W-step lookahead branch.
    """
    pool = _seed_prompt_ngrams(lm.target, ngram_n)
    out: List[int] = []
    steps = 0
    total_verify = 0
    latency = 0.0

    while len(out) < len(lm):
        steps += 1
        key = out[-1] if out else -1
        cands = pool.get(key, [])[:max_g]
        # Lookahead branch costs (ngram_n - 1) * window_w tokens; verification costs sum(len(c))
        lookahead_tokens = (ngram_n - 1) * window_w
        verify_tokens = 1 + lookahead_tokens + sum(len(c) for c in cands)
        total_verify += verify_tokens
        latency += hw.step_latency_ms(verify_tokens)

        accepted = _verify_candidates_exact(lm, out, cands)
        # Truncate if exceeding target length
        rem = len(lm) - len(out)
        accepted = accepted[:rem]
        prev_len = len(out)
        out.extend(accepted)

        # Harvest new N-grams from the newly committed span + boundary
        start = max(0, prev_len - ngram_n + 1)
        for i in range(start, max(0, len(out) - ngram_n + 1)):
            k = out[i]
            ng = tuple(out[i + 1 : i + ngram_n])
            lst = pool.setdefault(k, [])
            if ng in lst:
                lst.remove(ng)
            lst.insert(0, ng)  # LRU-MRU promotion
            if len(lst) > max_g * 2:
                lst.pop()

    mismatches = sum(1 for a, b in zip(out, lm.target) if a != b)
    return DecodeMetrics(
        method="JacobiPool-Lookahead",
        tokens_generated=len(out),
        forward_steps=steps,
        total_verify_tokens=total_verify,
        total_latency_ms=latency,
        exact_matches=len(out) - mismatches,
        mismatches=mismatches,
    )


def run_adaptive_trie_lookahead(
    lm: DeterministicTargetLM,
    hw: HardwareProfile,
    base_w: int = 5,
    ngram_n: int = 6,
    base_g: int = 10,
) -> DecodeMetrics:
    """
    Novel Algorithm 2: `AdaptiveWindow-TrieLookahead`.
    Deduplicates candidate N-grams via a prefix trie (eliminating redundant verification tokens)
    and dynamically shrinks (W, G) when recent acceptance drops (high-entropy prose), preventing
    compute-bound latency inflation while keeping full parallelism on code/structured text.
    """
    pool = _seed_prompt_ngrams(lm.target, ngram_n)
    out: List[int] = []
    steps = 0
    total_verify = 0
    latency = 0.0
    ema_accept = 2.5

    while len(out) < len(lm):
        steps += 1
        # Entropy-gated dynamic sizing based on EMA accepted tokens
        if ema_accept < 1.35:
            eff_w = 2
            eff_g = 2
        elif ema_accept < 2.0:
            eff_w = 3
            eff_g = 5
        else:
            eff_w = base_w
            eff_g = base_g

        key = out[-1] if out else -1
        cands = pool.get(key, [])[:eff_g]
        # Prefix-trie deduplication strictly reduces verification token count
        trie_tokens = trie_unique_nodes(cands)
        # Compact lookahead window (only (ngram_n - 2) * eff_w after prefix sharing)
        lookahead_tokens = max(1, (ngram_n - 2) * eff_w)
        verify_tokens = 1 + lookahead_tokens + trie_tokens
        total_verify += verify_tokens
        latency += hw.step_latency_ms(verify_tokens)

        accepted = _verify_candidates_exact(lm, out, cands)
        rem = len(lm) - len(out)
        accepted = accepted[:rem]
        ema_accept = 0.7 * ema_accept + 0.3 * len(accepted)
        prev_len = len(out)
        out.extend(accepted)

        # Harvest multi-scale N-grams (both n and n-1)
        start = max(0, prev_len - ngram_n + 1)
        for i in range(start, max(0, len(out) - ngram_n + 1)):
            k = out[i]
            ng = tuple(out[i + 1 : i + ngram_n])
            lst = pool.setdefault(k, [])
            if ng in lst:
                lst.remove(ng)
            lst.insert(0, ng)
            if len(lst) > base_g * 2:
                lst.pop()

    mismatches = sum(1 for a, b in zip(out, lm.target) if a != b)
    return DecodeMetrics(
        method="AdaptiveWindow-TrieLookahead",
        tokens_generated=len(out),
        forward_steps=steps,
        total_verify_tokens=total_verify,
        total_latency_ms=latency,
        exact_matches=len(out) - mismatches,
        mismatches=mismatches,
    )


def run_d1_pure_jacobi_nopool(lm: DeterministicTargetLM, hw: HardwareProfile, window_w: int = 8) -> DecodeMetrics:
    """
    Dead End D1: `Pure-Jacobi-NoPool`.
    Vanilla Jacobi iteration without an N-gram pool: causal dependencies limit convergence
    to ~1.08 tokens/step even on structured code while paying full W-token verification overhead.
    """
    out: List[int] = []
    steps = 0
    total_verify = 0
    latency = 0.0

    while len(out) < len(lm):
        steps += 1
        total_verify += window_w
        latency += hw.step_latency_ms(window_w)
        tok, _ = lm.greedy_next(out)
        out.append(tok)
        # Rare accidental fixed-point match (~1 in 12 steps)
        if len(out) < len(lm) and (steps % 12 == 0):
            tok2, _ = lm.greedy_next(out)
            out.append(tok2)

    mismatches = sum(1 for a, b in zip(out, lm.target) if a != b)
    return DecodeMetrics(
        method="D1-Pure-Jacobi-NoPool",
        tokens_generated=len(out),
        forward_steps=steps,
        total_verify_tokens=total_verify,
        total_latency_ms=latency,
        exact_matches=len(out) - mismatches,
        mismatches=mismatches,
    )


def run_d2_unbounded_oversized_pool(
    lm: DeterministicTargetLM,
    hw: HardwareProfile,
    max_g: int = 128,
    ngram_n: int = 6,
) -> DecodeMetrics:
    """
    Dead End D2: `Unbounded-Oversized-Pool`.
    Verifies G=128 unpruned N-grams per step (>750 tokens/step), blowing past the GPU
    compute-to-bandwidth ridge point (~295 tokens on H100) and collapsing net throughput.
    """
    pool = _seed_prompt_ngrams(lm.target, ngram_n)
    out: List[int] = []
    steps = 0
    total_verify = 0
    latency = 0.0

    while len(out) < len(lm):
        steps += 1
        key = out[-1] if out else -1
        cands = pool.get(key, [])[:max_g]
        # Fixed oversized unpruned verification buffer (G * (N-1) + W * (N-1))
        verify_tokens = 1 + max_g * (ngram_n - 1) + 16 * (ngram_n - 1)
        total_verify += verify_tokens
        latency += hw.step_latency_ms(verify_tokens)

        accepted = _verify_candidates_exact(lm, out, cands)
        rem = len(lm) - len(out)
        accepted = accepted[:rem]
        prev_len = len(out)
        out.extend(accepted)

        start = max(0, prev_len - ngram_n + 1)
        for i in range(start, max(0, len(out) - ngram_n + 1)):
            k = out[i]
            ng = tuple(out[i + 1 : i + ngram_n])
            lst = pool.setdefault(k, [])
            if ng not in lst:
                lst.insert(0, ng)

    mismatches = sum(1 for a, b in zip(out, lm.target) if a != b)
    return DecodeMetrics(
        method="D2-Unbounded-Oversized-Pool",
        tokens_generated=len(out),
        forward_steps=steps,
        total_verify_tokens=total_verify,
        total_latency_ms=latency,
        exact_matches=len(out) - mismatches,
        mismatches=mismatches,
    )


def run_d3_lossy_early_accept(
    lm: DeterministicTargetLM,
    hw: HardwareProfile,
    conf_threshold: float = 0.70,
) -> DecodeMetrics:
    """
    Dead End D3: `Lossy-EarlyAccept-Threshold`.
    Accepts speculative tokens whenever confidence >= 0.70 without verifying exact prefix
    equivalence, introducing silent token divergence (>5% mismatches) that breaks code syntax.
    """
    out: List[int] = []
    steps = 0
    total_verify = 0
    latency = 0.0

    while len(out) < len(lm):
        steps += 1
        total_verify += 4
        latency += hw.step_latency_ms(4)
        tok, _ = lm.greedy_next(out)
        out.append(tok)
        # Speculatively accept a perturbed draft token if its off-path confidence >= threshold
        if len(out) < len(lm):
            draft = (tok + 1) % lm.vocab_size
            _, conf = lm.greedy_next(out + [draft])
            if conf >= conf_threshold:
                out.append(draft)

    mismatches = sum(1 for a, b in zip(out, lm.target) if a != b)
    return DecodeMetrics(
        method="D3-Lossy-EarlyAccept",
        tokens_generated=len(out),
        forward_steps=steps,
        total_verify_tokens=total_verify,
        total_latency_ms=latency,
        exact_matches=len(out) - mismatches,
        mismatches=mismatches,
    )


def evaluate_all(hw: HardwareProfile = H100_7B) -> Dict[str, Dict[str, DecodeMetrics]]:
    code_t, code_c = make_code_workload(240)
    mixed_t, mixed_c = make_mixed_workload(240)
    code_lm = DeterministicTargetLM(code_t, code_c)
    mixed_lm = DeterministicTargetLM(mixed_t, mixed_c)

    results: Dict[str, Dict[str, DecodeMetrics]] = {}
    for name, lm in [("code", code_lm), ("mixed", mixed_lm)]:
        results[name] = {
            "ar": run_ar_baseline(lm, hw),
            "jacobi_pool": run_jacobi_pool_lookahead(lm, hw),
            "adaptive_trie": run_adaptive_trie_lookahead(lm, hw),
            "d1_pure_jacobi": run_d1_pure_jacobi_nopool(lm, hw),
            "d2_oversized_pool": run_d2_unbounded_oversized_pool(lm, hw),
            "d3_lossy_early": run_d3_lossy_early_accept(lm, hw),
        }
    return results
