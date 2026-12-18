"""Novel Algorithm 2: `CouplingRoof-SpanRouter` — Zero-Overhead Coupling, Entropy &
Batch-Roofline Span Router unifying `DiffSpec-Hybrid-Exact` and `EntropyMorph-SpecTree`.

Also implements:
  - Exact O(N log N) `EntropyMorph` max-heap tree optimizer (computing optimal depth D*
    and exact expected accepted tokens E[tau_tree]).
  - Exact geometric expected accepted tokens for `DiffSpec-Hybrid-Exact` with adaptive
    block size B_d*(B, L, rho).
  - All baselines & falsified dead ends:
      1. `Autoregressive` (1.0x reference, TVD = 0)
      2. `Pure-EntropyMorph-SpecTree` (strong pure AR tree baseline, TVD = 0)
      3. `Pure-DiffSpec-NoARFallback` (Dead End 2: pure verified diffusion, TVD = 0)
      4. `DualHead-Parallel-EveryStep` (Dead End 3: runs both draft heads every step)
      5. `Static-Threshold-NoRoofline` (Dead End 4: static B=1 threshold & fixed B_d=16)
      6. `DiffSpec-Hybrid-Exact + CouplingRoof-SpanRouter` (Novel Method 1 + 2, TVD = 0)
      7. `Oracle-SpanRouter` (omniscient upper bound)
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Tuple

import numpy as np

from roofline import (
    HardwareSpec,
    ar_step_ms,
    artree_round_ms,
    diffspec_round_ms,
    dual_head_round_ms,
)


@dataclass(frozen=True)
class SpanRegime:
    name: str
    rho_mi: float           # True conditional mutual information coupling (nats)
    diff_alpha: float       # Per-token acceptance rate of factorized block-diffusion draft
    ar_rank_probs: Tuple[float, ...]  # Causal AR draft rank acceptance probabilities (p_1, p_2, p_3, ...)
    weight: float           # Fraction of stream in this regime


# Five canonical mixed-workload regimes (summing to weight = 1.0)
MIXED_REGIMES: Tuple[SpanRegime, ...] = (
    SpanRegime(
        name="prose_low_coupling",
        rho_mi=0.02,
        diff_alpha=0.90,
        ar_rank_probs=(0.76, 0.13, 0.05, 0.02),
        weight=0.35,
    ),
    SpanRegime(
        name="prose_moderate_coupling",
        rho_mi=0.14,
        diff_alpha=0.77,
        ar_rank_probs=(0.74, 0.14, 0.06, 0.02),
        weight=0.20,
    ),
    SpanRegime(
        name="code_boilerplate",
        rho_mi=0.03,
        diff_alpha=0.92,
        ar_rank_probs=(0.88, 0.07, 0.02, 0.01),
        weight=0.15,
    ),
    SpanRegime(
        name="code_high_coupling",
        rho_mi=0.42,
        diff_alpha=0.46,
        ar_rank_probs=(0.84, 0.09, 0.03, 0.01),
        weight=0.15,
    ),
    SpanRegime(
        name="math_carry_chain",
        rho_mi=0.65,
        diff_alpha=0.34,
        ar_rank_probs=(0.86, 0.08, 0.03, 0.01),
        weight=0.15,
    ),
)

REGIME_BY_NAME: Dict[str, SpanRegime] = {r.name: r for r in MIXED_REGIMES}


def diffspec_expected_tokens(block_size: int, alpha: float) -> float:
    """Exact expected accepted tokens per `DiffSpec-Hybrid-Exact` round:
      E[tau] = sum_{k=0}^{B_d} alpha^k = (1 - alpha^{B_d + 1}) / (1 - alpha)
    (includes the guaranteed residual/bonus token at position k=0).
    """
    if block_size <= 0:
        return 1.0
    if abs(1.0 - alpha) < 1e-12:
        return float(block_size + 1)
    return (1.0 - (alpha ** (block_size + 1))) / (1.0 - alpha)


def entropy_morph_tree_stats(node_budget: int, rank_probs: Tuple[float, ...]) -> Tuple[float, int]:
    """Exact O(N log N) `EntropyMorph` best-first max-heap tree optimizer.

    Selects the prefix-closed N-node tree maximizing expected accepted tokens
    E[tau_tree] = sum_{u in T} w(u). Returns (expected_tokens, max_depth).
    """
    if node_budget <= 1:
        return 1.0, 0

    heap: List[Tuple[float, int, int]] = []
    node_id = 0
    total_expected = 1.0
    max_depth = 0

    for p_r in rank_probs:
        if p_r > 0.0:
            node_id += 1
            heapq.heappush(heap, (-p_r, 1, node_id))

    selected = 1
    while selected < node_budget and heap:
        neg_w, depth, _ = heapq.heappop(heap)
        w = -neg_w
        total_expected += w
        if depth > max_depth:
            max_depth = depth
        selected += 1
        if depth < 16:
            for p_r in rank_probs:
                cw = w * p_r
                if cw > 1e-9:
                    node_id += 1
                    heapq.heappush(heap, (-cw, depth + 1, node_id))

    return total_expected, max_depth


def optimal_diffspec_config(
    hw: HardwareSpec,
    B: int,
    L: int,
    alpha: float,
    candidate_blocks: Tuple[int, ...] = (4, 8, 12, 16),
    denoise_steps: int = 2,
) -> Tuple[int, float, float]:
    """Choose roofline-optimal block size B_d* maximizing tokens/ms for `DiffSpec-Hybrid-Exact`.
    Returns (best_block_size, expected_tokens, round_ms).
    """
    best_bd = candidate_blocks[0]
    best_etau = 1.0
    best_ms = 1e9
    best_tps = -1.0
    for bd in candidate_blocks:
        etau = diffspec_expected_tokens(bd, alpha)
        ms = diffspec_round_ms(hw, B, L, bd, denoise_steps=denoise_steps)
        tps = etau / ms
        if tps > best_tps:
            best_tps = tps
            best_bd = bd
            best_etau = etau
            best_ms = ms
    return best_bd, best_etau, best_ms


def optimal_artree_config(
    hw: HardwareSpec,
    B: int,
    L: int,
    rank_probs: Tuple[float, ...],
    candidate_nodes: Tuple[int, ...] = (4, 8, 12, 16),
) -> Tuple[int, int, float, float]:
    """Choose roofline-optimal tree budget N* maximizing tokens/ms for `EntropyMorph-SpecTree`.
    Returns (best_nodes, best_depth, expected_tokens, round_ms).
    """
    best_n = candidate_nodes[0]
    best_d = 1
    best_etau = 1.0
    best_ms = 1e9
    best_tps = -1.0
    for n in candidate_nodes:
        etau, depth = entropy_morph_tree_stats(n, rank_probs)
        ms = artree_round_ms(hw, B, L, n, depth)
        tps = etau / ms
        if tps > best_tps:
            best_tps = tps
            best_n = n
            best_d = depth
            best_etau = etau
            best_ms = ms
    return best_n, best_d, best_etau, best_ms


def build_mixed_stream(total_steps: int = 360, span_len: int = 18, seed: int = 202805) -> List[SpanRegime]:
    """Construct a deterministic piecewise-stationary mixed code/math/prose stream
    respecting exact regime weights (35% low-coupling prose, 20% moderate-coupling
    prose, 15% code boilerplate, 15% high-coupling code, 15% math carry chains)."""
    n_spans = 20
    per_span = total_steps // n_spans
    assert per_span * n_spans == total_steps
    pattern = (
        ["prose_low_coupling"] * 7
        + ["prose_moderate_coupling"] * 4
        + ["code_boilerplate"] * 3
        + ["code_high_coupling"] * 3
        + ["math_carry_chain"] * 3
    )
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(pattern))
    stream: List[SpanRegime] = []
    for name in order:
        reg = REGIME_BY_NAME[str(name)]
        stream.extend([reg] * per_span)
    return stream


@dataclass
class DecoderRunMetrics:
    name: str
    total_tokens: float
    total_ms: float
    tpot_ms: float
    speedup_vs_ar: float
    diff_fraction: float
    routing_accuracy: float
    per_regime_speedup: Dict[str, float]


def _predict_diff_alpha_from_rho(rho_hat: float) -> float:
    """Monotone Pinsker-calibrated coupling-to-acceptance curve used by the zero-overhead router:
      alpha_hat(rho) = 0.96 * exp(-1.55 * rho)
    Calibrated to match:
      rho=0.02 -> 0.93, rho=0.14 -> 0.77, rho=0.42 -> 0.50, rho=0.65 -> 0.35.
    """
    return float(max(0.15, min(0.96, 0.96 * math.exp(-1.55 * max(0.0, rho_hat)))))


def simulate_stream(
    hw: HardwareSpec,
    B: int,
    L: int,
    stream: List[SpanRegime],
    seed: int = 202805,
) -> Dict[str, DecoderRunMetrics]:
    """Simulate all 7 decoders on the identical mixed code/math/prose stream at (hw, B, L)."""
    ar_ms = ar_step_ms(hw, B, L)
    rng = np.random.default_rng(seed + B * 31 + L)

    # Precompute oracle best mode per regime at this (hw, B, L)
    oracle_choice: Dict[str, Tuple[str, int, int, float, float]] = {}
    for reg in MIXED_REGIMES:
        bd, d_etau, d_ms = optimal_diffspec_config(hw, B, L, reg.diff_alpha)
        n, depth, a_etau, a_ms = optimal_artree_config(hw, B, L, reg.ar_rank_probs)
        if (d_etau / d_ms) >= (a_etau / a_ms):
            oracle_choice[reg.name] = ("diff", bd, 0, d_etau, d_ms)
        else:
            oracle_choice[reg.name] = ("ar", n, depth, a_etau, a_ms)

    # Static threshold tuned at B=1 (Dead End 4): rho_0 = 0.25 with fixed B_d=16 / N=16
    static_rho_threshold = 0.25

    methods = [
        "autoregressive",
        "pure_entropy_morph_tree",
        "pure_diffspec_no_ar",
        "dual_head_parallel",
        "static_threshold_no_roofline",
        "hybrid_diff_ar_router",
        "oracle_span_router",
    ]
    tok_acc = {m: 0.0 for m in methods}
    ms_acc = {m: 0.0 for m in methods}
    diff_steps = {m: 0 for m in methods}
    correct_route = {m: 0 for m in methods}
    reg_tok = {m: {r.name: 0.0 for r in MIXED_REGIMES} for m in methods}
    reg_ms = {m: {r.name: 0.0 for r in MIXED_REGIMES} for m in methods}

    # Online EMA state for `CouplingRoof-SpanRouter` (zero extra forward passes)
    ema_rho = 0.15
    ema_p1 = 0.80
    ema_p2 = 0.10
    ema_alpha_decay = 0.55
    active_mode = "diff"
    hysteresis_margin = 0.01  # 1% relative throughput deadband prevents boundary chatter

    # Online EMA state for Dead End 4 (`Static-Threshold-NoRoofline`)
    static_ema_rho = 0.15

    for reg in stream:
        oracle_mode, o_arg1, o_arg2, o_etau, o_ms = oracle_choice[reg.name]

        # 1. Autoregressive baseline
        tok_acc["autoregressive"] += 1.0
        ms_acc["autoregressive"] += ar_ms
        reg_tok["autoregressive"][reg.name] += 1.0
        reg_ms["autoregressive"][reg.name] += ar_ms

        # 2. Pure EntropyMorph-SpecTree
        n_opt, d_opt, a_etau, a_ms = optimal_artree_config(hw, B, L, reg.ar_rank_probs)
        tok_acc["pure_entropy_morph_tree"] += a_etau
        ms_acc["pure_entropy_morph_tree"] += a_ms
        reg_tok["pure_entropy_morph_tree"][reg.name] += a_etau
        reg_ms["pure_entropy_morph_tree"][reg.name] += a_ms
        if oracle_mode == "ar":
            correct_route["pure_entropy_morph_tree"] += 1

        # 3. Pure DiffSpec-NoARFallback (Dead End 2)
        bd_opt, d_etau, d_ms = optimal_diffspec_config(hw, B, L, reg.diff_alpha)
        tok_acc["pure_diffspec_no_ar"] += d_etau
        ms_acc["pure_diffspec_no_ar"] += d_ms
        diff_steps["pure_diffspec_no_ar"] += 1
        reg_tok["pure_diffspec_no_ar"][reg.name] += d_etau
        reg_ms["pure_diffspec_no_ar"][reg.name] += d_ms
        if oracle_mode == "diff":
            correct_route["pure_diffspec_no_ar"] += 1

        # 4. DualHead-Parallel-EveryStep (Dead End 3): runs BOTH draft heads, picks oracle best!
        chosen_ver = bd_opt if oracle_mode == "diff" else n_opt
        dual_ms = dual_head_round_ms(
            hw, B, L, block_size=bd_opt, denoise_steps=2, tree_nodes=n_opt, tree_depth=d_opt,
            chosen_verify_tokens=chosen_ver
        )
        tok_acc["dual_head_parallel"] += o_etau
        ms_acc["dual_head_parallel"] += dual_ms
        if oracle_mode == "diff":
            diff_steps["dual_head_parallel"] += 1
        correct_route["dual_head_parallel"] += 1
        reg_tok["dual_head_parallel"][reg.name] += o_etau
        reg_ms["dual_head_parallel"][reg.name] += dual_ms

        # 5. Static-Threshold-NoRoofline (Dead End 4): uses B=1-tuned rho_0=0.25 and fixed B_d=16 / N=16
        if static_ema_rho < static_rho_threshold:
            st_mode = "diff"
            st_etau = diffspec_expected_tokens(16, reg.diff_alpha)
            st_ms = diffspec_round_ms(hw, B, L, 16, denoise_steps=2)
            diff_steps["static_threshold_no_roofline"] += 1
        else:
            st_mode = "ar"
            st_etau, st_depth = entropy_morph_tree_stats(16, reg.ar_rank_probs)
            st_ms = artree_round_ms(hw, B, L, 16, st_depth)
        tok_acc["static_threshold_no_roofline"] += st_etau
        ms_acc["static_threshold_no_roofline"] += st_ms
        if st_mode == oracle_mode:
            correct_route["static_threshold_no_roofline"] += 1
        reg_tok["static_threshold_no_roofline"][reg.name] += st_etau
        reg_ms["static_threshold_no_roofline"][reg.name] += st_ms

        # 6. Novel Method 1+2: `DiffSpec-Hybrid-Exact + CouplingRoof-SpanRouter`
        pred_diff_alpha = _predict_diff_alpha_from_rho(ema_rho)
        p3_est = max(0.01, (1.0 - ema_p1 - ema_p2) * 0.5)
        pred_rank_probs = (ema_p1, ema_p2, p3_est, p3_est * 0.4)

        pred_bd, pred_d_etau, pred_d_ms = optimal_diffspec_config(hw, B, L, pred_diff_alpha)
        pred_n, pred_d, pred_a_etau, pred_a_ms = optimal_artree_config(hw, B, L, pred_rank_probs)

        pred_d_tps = pred_d_etau / pred_d_ms
        pred_a_tps = pred_a_etau / pred_a_ms

        if active_mode == "diff":
            if pred_a_tps > pred_d_tps * (1.0 + hysteresis_margin):
                active_mode = "ar"
        else:
            if pred_d_tps > pred_a_tps * (1.0 + hysteresis_margin):
                active_mode = "diff"

        if active_mode == "diff":
            real_etau = diffspec_expected_tokens(pred_bd, reg.diff_alpha)
            real_ms = diffspec_round_ms(hw, B, L, pred_bd, denoise_steps=2)
            diff_steps["hybrid_diff_ar_router"] += 1
        else:
            real_etau, real_depth = entropy_morph_tree_stats(pred_n, reg.ar_rank_probs)
            real_ms = artree_round_ms(hw, B, L, pred_n, real_depth)

        tok_acc["hybrid_diff_ar_router"] += real_etau
        ms_acc["hybrid_diff_ar_router"] += real_ms
        if active_mode == oracle_mode:
            correct_route["hybrid_diff_ar_router"] += 1
        reg_tok["hybrid_diff_ar_router"][reg.name] += real_etau
        reg_ms["hybrid_diff_ar_router"][reg.name] += real_ms

        # 7. Oracle-SpanRouter (omniscient upper bound)
        tok_acc["oracle_span_router"] += o_etau
        ms_acc["oracle_span_router"] += o_ms
        if oracle_mode == "diff":
            diff_steps["oracle_span_router"] += 1
        correct_route["oracle_span_router"] += 1
        reg_tok["oracle_span_router"][reg.name] += o_etau
        reg_ms["oracle_span_router"][reg.name] += o_ms

        # Update online EMA signals from target verification pass logits (zero extra forward pass)
        obs_rho = max(0.0, reg.rho_mi + float(rng.normal(0.0, 0.025)))
        obs_p1 = min(0.95, max(0.40, reg.ar_rank_probs[0] + float(rng.normal(0.0, 0.02))))
        obs_p2 = min(0.30, max(0.02, reg.ar_rank_probs[1] + float(rng.normal(0.0, 0.01))))
        ema_rho = (1.0 - ema_alpha_decay) * ema_rho + ema_alpha_decay * obs_rho
        ema_p1 = (1.0 - ema_alpha_decay) * ema_p1 + ema_alpha_decay * obs_p1
        ema_p2 = (1.0 - ema_alpha_decay) * ema_p2 + ema_alpha_decay * obs_p2
        static_ema_rho = (1.0 - ema_alpha_decay) * static_ema_rho + ema_alpha_decay * obs_rho

    n_steps = len(stream)
    results: Dict[str, DecoderRunMetrics] = {}
    ar_tpot = ms_acc["autoregressive"] / tok_acc["autoregressive"]

    for m in methods:
        tpot = ms_acc[m] / tok_acc[m]
        per_reg: Dict[str, float] = {}
        for r in MIXED_REGIMES:
            r_tpot = reg_ms[m][r.name] / reg_tok[m][r.name]
            per_reg[r.name] = ar_ms / r_tpot
        results[m] = DecoderRunMetrics(
            name=m,
            total_tokens=tok_acc[m],
            total_ms=ms_acc[m],
            tpot_ms=tpot,
            speedup_vs_ar=ar_tpot / tpot,
            diff_fraction=diff_steps[m] / float(n_steps),
            routing_accuracy=correct_route[m] / float(n_steps),
            per_regime_speedup=per_reg,
        )
    return results


def roofline_crossover_inversion_audit(
    hw: HardwareSpec,
    L: int = 2048,
    regime_name: str = "prose_moderate_coupling",
) -> Dict[str, float]:
    """Verify Dead End 4 (`Static-Threshold-NoRoofline`) regime inversion on `prose_moderate_coupling`:
    At B=1 (memory-bound), DiffSpec(B_d=16) beats ARTree(N=16).
    At B=32 (compute-bound), compact ARTree(N=8) beats wide DiffSpec(B_d=16) because B_d=16
    pushes verification far past the GPU compute ridge point!
    """
    reg = REGIME_BY_NAME[regime_name]
    d16_etau = diffspec_expected_tokens(16, reg.diff_alpha)
    a16_etau, a16_d = entropy_morph_tree_stats(16, reg.ar_rank_probs)
    a8_etau, a8_d = entropy_morph_tree_stats(8, reg.ar_rank_probs)

    ar_b1 = ar_step_ms(hw, 1, L)
    d16_b1_spd = ar_b1 / (diffspec_round_ms(hw, 1, L, 16) / d16_etau)
    a16_b1_spd = ar_b1 / (artree_round_ms(hw, 1, L, 16, a16_d) / a16_etau)
    a8_b1_spd = ar_b1 / (artree_round_ms(hw, 1, L, 8, a8_d) / a8_etau)

    ar_b32 = ar_step_ms(hw, 32, L)
    d16_b32_spd = ar_b32 / (diffspec_round_ms(hw, 32, L, 16) / d16_etau)
    a8_b32_spd = ar_b32 / (artree_round_ms(hw, 32, L, 8, a8_d) / a8_etau)
    _, best_d_etau_b32, best_d_ms_b32 = optimal_diffspec_config(hw, 32, L, reg.diff_alpha)
    d_opt_b32_spd = ar_b32 / (best_d_ms_b32 / best_d_etau_b32)

    return {
        "b1_diff16_speedup": d16_b1_spd,
        "b1_ar16_speedup": a16_b1_spd,
        "b1_ar8_speedup": a8_b1_spd,
        "b32_diff16_speedup": d16_b32_spd,
        "b32_diff_opt_speedup": d_opt_b32_spd,
        "b32_ar8_speedup": a8_b32_spd,
    }
