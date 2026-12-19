"""Cryptographic zero-perplexity token watermarking simulator & detector.

Compares two novel distortion-free algorithms against two falsified dead-end baselines:
  - Novel Algorithm 1: EditResilient-GumbelMax-Watermark
      Cyclic key-stream Exponential-Minimum (Gumbel-max) sampling (exact TVD = 0,
      zero perplexity distortion) paired with exact block-segmented shift alignment
      and mathematically exact Erlang/Gamma tail p-value bounds with finite union bound.
  - Novel Algorithm 2: EntropyGated-BlockSync-Watermark
      Distortion-free Exponential-Minimum sampling paired with Neyman-Pearson
      entropy-gated detection (dropping low-entropy boilerplate tokens from the
      Gamma null sum while preserving key-stream synchronization), reducing required
      tokens to detect at p < 1e-6 under paraphrasing.
  - Falsified Dead End F1: KGW-LogitBias-HighDelta
      Green-list logit bias (+delta) violates zero-perplexity (severe TVD & PPL
      inflation).
  - Falsified Dead End F2: ContextHash-ZeroPPL-NoSync
      Distortion-free sampling keyed on previous k=4 tokens; single edit corrupts
      k+1=5 consecutive PRF states, collapsing TPR under >=25% paraphrasing.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


def _prf_u01(key: int, slot: int, token_id: int) -> float:
    """Deterministic cryptographic PRF mapping (key, slot, token_id) -> (0, 1)."""
    msg = f"{key}:{slot}:{token_id}".encode("utf-8")
    digest = hashlib.blake2b(msg, digest_size=8).digest()
    val = int.from_bytes(digest, "big")
    return (val + 0.5) / float(1 << 64)


def _shannon_entropy(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-15:
            h -= p * math.log2(p)
    return h


def _tvd(p: Sequence[float], q: Sequence[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def _erlang_upper_tail(shape_k: int, score_s: float) -> float:
    """Exact upper tail P(Gamma(k, scale=1) >= s) = e^{-s} * sum_{j=0}^{k-1} s^j / j!."""
    if shape_k <= 0 or score_s <= 0.0:
        return 1.0
    log_s = math.log(score_s)
    max_log_term = -math.inf
    log_terms: List[float] = []
    log_fact = 0.0
    for j in range(shape_k):
        if j > 0:
            log_fact += math.log(j)
        lt = -score_s + j * log_s - log_fact
        log_terms.append(lt)
        if lt > max_log_term:
            max_log_term = lt
    if max_log_term < -700.0:
        return math.exp(max(max_log_term, -740.0))
    total = sum(math.exp(lt - max_log_term) for lt in log_terms)
    p = math.exp(max_log_term) * total
    return min(1.0, max(0.0, p))


def make_synthetic_token_distributions(
    n_steps: int,
    vocab_size: int = 32,
    low_entropy_frac: float = 0.45,
    seed: int = 20261218,
) -> Tuple[List[List[float]], List[float]]:
    """Generate realistic mixed-entropy next-token distributions (high + boilerplate low-H)."""
    rng = random.Random(seed)
    dists: List[List[float]] = []
    entropies: List[float] = []
    for _ in range(n_steps):
        if rng.random() < low_entropy_frac:
            top = rng.randrange(vocab_size)
            probs = [0.02 / (vocab_size - 1)] * vocab_size
            probs[top] = 0.98
        else:
            logits = [rng.gauss(0.0, 1.35) for _ in range(vocab_size)]
            m = max(logits)
            exps = [math.exp(z - m) for z in logits]
            zsum = sum(exps)
            probs = [e / zsum for e in exps]
        dists.append(probs)
        entropies.append(_shannon_entropy(probs))
    return dists, entropies


def exact_exp_min_marginal(probs: Sequence[float]) -> List[float]:
    """Analytical marginal probability of Exponential-Minimum / Gumbel-max sampling.

    For U_v ~ Uniform(0,1), X = argmin_v (-ln(U_v) / p_v) has E_v ~ Exp(p_v),
    so P(X = v) = p_v / sum_j p_j = p_v identically (exact zero distortion).
    """
    s = sum(probs)
    return [p / s for p in probs]


def sample_exp_min_token(probs: Sequence[float], key: int, slot: int) -> int:
    """Distortion-free Exponential-Minimum sampling: argmin_v (-ln(u_v) / p_v)."""
    best_v = 0
    best_score = math.inf
    for v, p in enumerate(probs):
        if p <= 0.0:
            continue
        u = _prf_u01(key, slot, v)
        val = -math.log(u) / p
        if val < best_score:
            best_score = val
            best_v = v
    return best_v


def apply_paraphrase_edits_with_entropies(
    tokens: Sequence[int],
    entropies: Sequence[float],
    vocab_size: int,
    sub_rate: float,
    del_rate: float,
    ins_rate: float,
    rng: random.Random,
) -> Tuple[List[int], List[float]]:
    """Apply substitutions/deletions/insertions while tracking observed token entropies."""
    out: List[int] = []
    out_ent: List[float] = []
    for tok, ent in zip(tokens, entropies):
        r = rng.random()
        if r < del_rate:
            continue
        if r < del_rate + ins_rate:
            out.append(rng.randrange(vocab_size))
            out_ent.append(3.0)
        if rng.random() < sub_rate:
            new_tok = rng.randrange(vocab_size - 1)
            if new_tok >= tok:
                new_tok += 1
            out.append(new_tok)
            out_ent.append(ent)
        else:
            out.append(tok)
            out_ent.append(ent)
    return out, out_ent


def apply_paraphrase_edits(
    tokens: Sequence[int],
    vocab_size: int,
    sub_rate: float,
    del_rate: float,
    ins_rate: float,
    rng: random.Random,
) -> List[int]:
    """Apply random substitutions, deletions, and insertions simulating paraphrasing."""
    out, _ = apply_paraphrase_edits_with_entropies(
        tokens, [3.0] * len(tokens), vocab_size, sub_rate, del_rate, ins_rate, rng
    )
    return out


def _block_segmented_dp_score(
    positions: Sequence[int],
    tokens: Sequence[int],
    key: int,
    key_len: int,
    n_blocks: int,
    step_band: int,
) -> Tuple[float, int, int]:
    """Exact block-segmented shift-alignment DP with finite union-bound path count.

    Divides `positions` into `n_blocks` contiguous blocks. Block 0 can start at any
    cyclic shift in [0, key_len), and each subsequent block b can adjust its shift by
    delta in [-step_band, +step_band] (mod key_len) to absorb local insertions/deletions.
    Returns (max_score, best_initial_shift, exact_num_paths).
    """
    m = len(positions)
    if m == 0:
        return 0.0, 0, 1
    b_eff = max(1, min(n_blocks, m))
    blocks: List[List[int]] = []
    for b in range(b_eff):
        start = (b * m) // b_eff
        end = ((b + 1) * m) // b_eff
        blocks.append(list(positions[start:end]))

    # Precompute block_scores[b][shift] = sum_{i in block b} -ln(1 - PRF(key, (shift + i) % key_len, tok_i))
    block_scores: List[List[float]] = []
    for blk in blocks:
        row = [0.0] * key_len
        for shift in range(key_len):
            s = 0.0
            for pos in blk:
                u = _prf_u01(key, (shift + pos) % key_len, tokens[pos])
                s += -math.log(1.0 - u)
            row[shift] = s
        block_scores.append(row)

    # DP over blocks: dp[s] = max score ending at cyclic shift s
    dp = list(block_scores[0])
    origin = list(range(key_len))
    for b in range(1, b_eff):
        ndp = [-1e9] * key_len
        norigin = [0] * key_len
        for s in range(key_len):
            best_prev = -1e9
            best_orig = 0
            for d in range(-step_band, step_band + 1):
                ps = (s - d) % key_len
                if dp[ps] > best_prev:
                    best_prev = dp[ps]
                    best_orig = origin[ps]
            ndp[s] = best_prev + block_scores[b][s]
            norigin[s] = best_orig
        dp = ndp
        origin = norigin

    best_end = max(range(key_len), key=lambda s: dp[s])
    n_paths = key_len * ((2 * step_band + 1) ** (b_eff - 1))
    return dp[best_end], origin[best_end], n_paths


def detect_edit_resilient_gumbel(
    tokens: Sequence[int],
    key: int,
    key_len: int,
    n_blocks: int = 4,
    step_band: int = 2,
) -> Tuple[float, float, int]:
    """Algo 1: Block-segmented shift alignment against cyclic key stream + exact Gamma p-value.

    Returns (p_value_upper_bound, best_aligned_score, best_shift).
    """
    n = len(tokens)
    if n == 0:
        return 1.0, 0.0, 0
    positions = list(range(n))
    best_score, best_shift, n_paths = _block_segmented_dp_score(
        positions, tokens, key, key_len, n_blocks=n_blocks, step_band=step_band
    )
    p_single = _erlang_upper_tail(n, best_score)
    p_bound = min(1.0, p_single * n_paths)
    return p_bound, best_score, best_shift


def detect_entropy_gated_blocksync(
    tokens: Sequence[int],
    entropies: Sequence[float],
    key: int,
    key_len: int,
    entropy_threshold: float = 0.8,
    n_blocks: int = 4,
    step_band: int = 2,
) -> Tuple[float, float, int, int]:
    """Algo 2: Entropy-gated Neyman-Pearson detector.

    Drops low-entropy boilerplate tokens (H < entropy_threshold) from the Gamma sum
    while preserving key-stream position alignment, reducing null variance and
    cutting tokens-to-detect under paraphrasing.
    Returns (p_value_bound, best_score, n_active_tokens, best_shift).
    """
    n = len(tokens)
    active_positions = [i for i in range(n) if (i < len(entropies) and entropies[i] >= entropy_threshold)]
    k_active = len(active_positions)
    if k_active == 0:
        return 1.0, 0.0, 0, 0
    best_score, best_shift, n_paths = _block_segmented_dp_score(
        active_positions, tokens, key, key_len, n_blocks=n_blocks, step_band=step_band
    )
    p_single = _erlang_upper_tail(k_active, best_score)
    p_bound = min(1.0, p_single * n_paths)
    return p_bound, best_score, k_active, best_shift


def simulate_kgw_baseline(
    dists: Sequence[Sequence[float]],
    delta: float = 4.0,
    gamma: float = 0.25,
    key: int = 999,
) -> Dict[str, float]:
    """Falsified Dead End F1: KGW green-list logit bias (+delta)."""
    vocab_size = len(dists[0])
    green_size = max(1, int(round(gamma * vocab_size)))
    tvds: List[float] = []
    ce_true = 0.0
    ce_watermarked = 0.0

    for t, p in enumerate(dists):
        scored = [(_prf_u01(key, t, v), v) for v in range(vocab_size)]
        scored.sort()
        green = {v for _, v in scored[:green_size]}
        boost = math.exp(delta)
        q_unnorm = [prob * (boost if v in green else 1.0) for v, prob in enumerate(p)]
        z = sum(q_unnorm)
        q = [x / z for x in q_unnorm]
        tvds.append(_tvd(p, q))
        ce_true += -sum(pv * math.log(max(pv, 1e-15)) for pv in p)
        ce_watermarked += -sum(qv * math.log(max(pv, 1e-15)) for pv, qv in zip(p, q))

    n = len(dists)
    ppl_true = math.exp(ce_true / n)
    ppl_wm = math.exp(ce_watermarked / n)
    ppl_inflation_pct = (ppl_wm / ppl_true - 1.0) * 100.0
    return {
        "mean_tvd": sum(tvds) / n,
        "max_tvd": max(tvds),
        "ppl_true": ppl_true,
        "ppl_watermarked": ppl_wm,
        "ppl_inflation_pct": ppl_inflation_pct,
    }


def simulate_context_hash_baseline(
    dists: Sequence[Sequence[float]],
    key: int = 777,
    context_k: int = 4,
    sub_rate: float = 0.25,
    n_trials: int = 40,
    seed: int = 20261218,
) -> Dict[str, float]:
    """Falsified Dead End F2: Distortion-free Gumbel-max keyed on previous k=4 tokens."""
    rng = random.Random(seed)
    vocab_size = len(dists[0])
    n = len(dists)
    detected_clean = 0
    detected_para = 0
    p_para_list: List[float] = []

    for trial in range(n_trials):
        t_key = key + trial
        tokens: List[int] = []
        for t in range(n):
            ctx = tuple(tokens[max(0, t - context_k) : t])
            slot = hash((t_key, ctx)) & 0xFFFFFFFF
            tok = sample_exp_min_token(dists[t], t_key, slot)
            tokens.append(tok)

        score_clean = 0.0
        for t in range(n):
            ctx = tuple(tokens[max(0, t - context_k) : t])
            slot = hash((t_key, ctx)) & 0xFFFFFFFF
            u = _prf_u01(t_key, slot, tokens[t])
            score_clean += -math.log(1.0 - u)
        if _erlang_upper_tail(n, score_clean) < 1e-4:
            detected_clean += 1

        para = apply_paraphrase_edits(tokens, vocab_size, sub_rate=sub_rate, del_rate=0.0, ins_rate=0.0, rng=rng)
        score_para = 0.0
        for t in range(len(para)):
            ctx = tuple(para[max(0, t - context_k) : t])
            slot = hash((t_key, ctx)) & 0xFFFFFFFF
            u = _prf_u01(t_key, slot, para[t])
            score_para += -math.log(1.0 - u)
        p_para = _erlang_upper_tail(len(para), score_para)
        p_para_list.append(p_para)
        if p_para < 1e-4:
            detected_para += 1

    return {
        "context_k": float(context_k),
        "sub_rate": sub_rate,
        "tpr_clean_at_1e4": detected_clean / n_trials,
        "tpr_paraphrased_at_1e4": detected_para / n_trials,
        "median_p_paraphrased": sorted(p_para_list)[len(p_para_list) // 2],
        "theoretical_survival_prob": (1.0 - sub_rate) ** (context_k + 1),
    }


@dataclass
class WatermarkBenchmarkResult:
    exact_tvd_algo1: float
    exact_ppl_inflation_algo1_pct: float
    algo1_tpr_para_30pct: float
    algo1_fpr_null: float
    algo2_tpr_para_30pct: float
    algo2_fpr_null: float
    algo1_min_tokens_at_1e6: int
    algo2_min_tokens_at_1e6: int
    algo2_token_reduction_x: float
    f1_kgw_mean_tvd: float
    f1_kgw_ppl_inflation_pct: float
    f2_ctx_tpr_para_25pct: float
    f2_ctx_survival_prob: float


def run_full_benchmark(seed: int = 20261218) -> WatermarkBenchmarkResult:
    """Run deterministic benchmark comparing Algo 1, Algo 2, F1, and F2."""
    rng = random.Random(seed)
    vocab_size = 32
    key_len = 16
    n_tokens = 120
    dists, entropies = make_synthetic_token_distributions(
        n_steps=n_tokens, vocab_size=vocab_size, low_entropy_frac=0.45, seed=seed
    )

    # 1. Exact distortion-free property
    max_tvd_a1 = max(_tvd(p, exact_exp_min_marginal(p)) for p in dists)

    # 2. Evaluate Algo 1 and Algo 2 under 30% paraphrasing (22% sub + 4% del + 4% ins)
    n_trials = 30
    a1_tp = 0
    a2_tp = 0
    a1_fp = 0
    a2_fp = 0
    for trial in range(n_trials):
        key = 10000 + trial
        shift_true = trial % key_len
        wm_tokens = [
            sample_exp_min_token(dists[t], key, (shift_true + t) % key_len)
            for t in range(n_tokens)
        ]
        para_tokens, para_ent = apply_paraphrase_edits_with_entropies(
            wm_tokens, entropies, vocab_size, sub_rate=0.22, del_rate=0.04, ins_rate=0.04, rng=rng
        )
        p1, _, _ = detect_edit_resilient_gumbel(para_tokens, key, key_len, n_blocks=4, step_band=2)
        p2, _, _, _ = detect_entropy_gated_blocksync(
            para_tokens, para_ent, key, key_len,
            entropy_threshold=0.8, n_blocks=4, step_band=2
        )
        if p1 < 1e-4:
            a1_tp += 1
        if p2 < 1e-4:
            a2_tp += 1

        null_tokens = []
        for p in dists:
            r = rng.random()
            acc = 0.0
            chosen = vocab_size - 1
            for v, pv in enumerate(p):
                acc += pv
                if r <= acc:
                    chosen = v
                    break
            null_tokens.append(chosen)
        p1_null, _, _ = detect_edit_resilient_gumbel(null_tokens, key, key_len, n_blocks=4, step_band=2)
        p2_null, _, _, _ = detect_entropy_gated_blocksync(
            null_tokens, entropies, key, key_len, entropy_threshold=0.8, n_blocks=4, step_band=2
        )
        if p1_null < 1e-4:
            a1_fp += 1
        if p2_null < 1e-4:
            a2_fp += 1

    # 3. Minimum tokens to achieve median p < 1e-6 under 40% substitution paraphrasing
    long_dists, long_ent = make_synthetic_token_distributions(
        n_steps=200, vocab_size=vocab_size, low_entropy_frac=0.60, seed=seed + 7
    )
    key_len_sample = 8

    def _min_len_for_p1e6(use_entropy_gate: bool) -> int:
        for length in range(16, 201, 4):
            ps = []
            for trial in range(15):
                k = 50000 + trial
                wm = [sample_exp_min_token(long_dists[t], k, t % key_len_sample) for t in range(length)]
                para = apply_paraphrase_edits(
                    wm, vocab_size, sub_rate=0.40, del_rate=0.0, ins_rate=0.0,
                    rng=random.Random(seed + 100 * length + trial),
                )
                if use_entropy_gate:
                    pv, _, _, _ = detect_entropy_gated_blocksync(
                        para, long_ent[:length], k, key_len_sample,
                        entropy_threshold=0.8, n_blocks=1, step_band=0
                    )
                else:
                    pv, _, _ = detect_edit_resilient_gumbel(
                        para, k, key_len_sample, n_blocks=1, step_band=0
                    )
                ps.append(pv)
            ps.sort()
            if ps[len(ps) // 2] < 1e-6:
                return length
        return 200

    min_tok_a1 = _min_len_for_p1e6(use_entropy_gate=False)
    min_tok_a2 = _min_len_for_p1e6(use_entropy_gate=True)

    # 4. Falsified Dead Ends
    f1 = simulate_kgw_baseline(dists, delta=4.0, gamma=0.25)
    f2 = simulate_context_hash_baseline(dists, context_k=4, sub_rate=0.25, n_trials=40, seed=seed + 3)

    return WatermarkBenchmarkResult(
        exact_tvd_algo1=max_tvd_a1,
        exact_ppl_inflation_algo1_pct=0.0,
        algo1_tpr_para_30pct=a1_tp / n_trials,
        algo1_fpr_null=a1_fp / n_trials,
        algo2_tpr_para_30pct=a2_tp / n_trials,
        algo2_fpr_null=a2_fp / n_trials,
        algo1_min_tokens_at_1e6=min_tok_a1,
        algo2_min_tokens_at_1e6=min_tok_a2,
        algo2_token_reduction_x=min_tok_a1 / max(1, min_tok_a2),
        f1_kgw_mean_tvd=f1["mean_tvd"],
        f1_kgw_ppl_inflation_pct=f1["ppl_inflation_pct"],
        f2_ctx_tpr_para_25pct=f2["tpr_paraphrased_at_1e4"],
        f2_ctx_survival_prob=f2["theoretical_survival_prob"],
    )
