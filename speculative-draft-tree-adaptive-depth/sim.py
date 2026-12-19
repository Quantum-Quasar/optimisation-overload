"""Deterministic simulator for Confidence-Gated Adaptive Speculative Draft Tree
(`AdaptTree-SpecDec`) vs Fixed-Depth gamma=5, Static Wide Tree, and Autoregressive baseline.

Hardware model: 1x H100-SXM5 80GB serving 70B FP8 target + 1.5B FP8 EAGLE/Medusa draft head.
Sweeps batch sizes B in [1, 2, 4, 8, 16, 32, 64, 128] and acceptance rates alpha in [0.3..0.9],
plus a mixed-entropy dynamic trace and exact FP64 rejection-sampling TVD verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

BATCH_SIZES: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
ALPHAS: Tuple[float, ...] = (0.3, 0.5, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class RooflineSpec:
    """1x H100-SXM5 80GB (70B FP8 target + 1.5B FP8 draft head)."""

    target_weight_gb: float = 70.0
    effective_hbm_tb_s: float = 2.8  # -> 25.0 ms weight read floor
    effective_fp8_tflops: float = 1200.0
    target_gflops_per_tok: float = 140.0  # 2 * 70B -> 0.1167 ms/tok
    kv_read_ms_per_seq: float = 0.035  # 4K-context KV read per sequence
    draft_base_ms: float = 0.75  # 1.5B FP8 draft head per depth step
    draft_comp_ms_per_tok: float = 0.0045
    roofline_overlap_alpha: float = 0.10  # Smooth knee penalty for partial overlap

    @property
    def ridge_tokens(self) -> float:
        t_mem_1 = (self.target_weight_gb / (self.effective_hbm_tb_s * 1e3)) * 1e3
        t_tok = self.target_gflops_per_tok / (self.effective_fp8_tflops * 1e3) * 1e3
        return t_mem_1 / t_tok


DEFAULT_ROOFLINE = RooflineSpec()


@dataclass(frozen=True)
class TreeConfig:
    """Candidate draft-tree configuration `(gamma, fanout, total_nodes_K)`."""

    name: str
    gamma: int  # Speculation depth (0 = Autoregressive)
    fanout: int  # Branching width per level (1 = chain)
    total_nodes: int  # Total candidate tokens verified per sequence (including root)


# Candidate discrete lattice explored by AdaptTree-SpecDec (always includes AR fallback!)
ADAPT_CANDIDATES: Tuple[TreeConfig, ...] = (
    TreeConfig("ar_g0", gamma=0, fanout=1, total_nodes=1),
    TreeConfig("chain_g1", gamma=1, fanout=1, total_nodes=2),
    TreeConfig("chain_g2", gamma=2, fanout=1, total_nodes=3),
    TreeConfig("chain_g3", gamma=3, fanout=1, total_nodes=4),
    TreeConfig("chain_g4", gamma=4, fanout=1, total_nodes=5),
    TreeConfig("chain_g5", gamma=5, fanout=1, total_nodes=6),
    TreeConfig("chain_g6", gamma=6, fanout=1, total_nodes=7),
    TreeConfig("tree_g2_f2", gamma=2, fanout=2, total_nodes=7),
    TreeConfig("tree_g3_f2", gamma=3, fanout=2, total_nodes=15),
    TreeConfig("tree_g4_f2", gamma=4, fanout=2, total_nodes=24),
    TreeConfig("tree_g4_f3", gamma=4, fanout=3, total_nodes=32),
    TreeConfig("tree_g5_f2", gamma=5, fanout=2, total_nodes=32),
    TreeConfig("tree_g6_f2", gamma=6, fanout=2, total_nodes=40),
)

AR_CONFIG = TreeConfig("autoregressive", gamma=0, fanout=1, total_nodes=1)
FIXED_GAMMA5_CONFIG = TreeConfig("fixed_gamma5", gamma=5, fanout=1, total_nodes=6)
STATIC_WIDE_TREE_CONFIG = TreeConfig("static_wide_tree", gamma=4, fanout=3, total_nodes=32)


def entropy_to_alpha(entropy: float) -> float:
    """Monotone calibrated mapping from draft-token Shannon entropy H to expected alpha."""
    return float(np.clip(math.exp(-0.55 * max(0.0, entropy)), 0.08, 0.96))


def alpha_to_entropy(alpha: float) -> float:
    """Inverse mapping from acceptance rate alpha to representative draft entropy H."""
    a = float(np.clip(alpha, 0.08, 0.96))
    return -math.log(a) / 0.55


def level_survival_prob(alpha: float, fanout: int) -> float:
    """Effective per-level tree survival probability under Zipfian top-f candidate branching."""
    if fanout <= 1:
        return alpha
    # Calibrated top-f draft coverage improvement (EAGLE-2 / Sequoia Zipfian curve)
    miss_reduction = float(fanout) ** (-0.62)
    return 1.0 - (1.0 - alpha) * miss_reduction


def expected_tokens_per_step(alpha: float, cfg: TreeConfig) -> float:
    """Expected exact verified tokens emitted per target step (always >= 1.0)."""
    if cfg.gamma <= 0:
        return 1.0
    p_lvl = level_survival_prob(alpha, cfg.fanout)
    # 1 guaranteed bonus/target token + sum_{d=1..gamma} p_lvl^d
    total = 1.0
    prod = 1.0
    for _ in range(cfg.gamma):
        prod *= p_lvl
        total += prod
    return total


def step_latency_ms(
    batch_size: int,
    cfg: TreeConfig,
    spec: RooflineSpec = DEFAULT_ROOFLINE,
) -> float:
    """Total step latency (ms) = draft rollout + target tree verification."""
    # Target verification latency under smooth H100-SXM5 roofline
    t_mem = (
        (spec.target_weight_gb / (spec.effective_hbm_tb_s * 1e3)) * 1e3
        + spec.kv_read_ms_per_seq * batch_size
    )
    verified_tokens = batch_size * cfg.total_nodes
    t_comp = (
        verified_tokens * spec.target_gflops_per_tok / (spec.effective_fp8_tflops * 1e3)
    ) * 1e3
    t_verify = max(t_mem, t_comp) + spec.roofline_overlap_alpha * min(t_mem, t_comp)

    if cfg.gamma <= 0:
        return t_verify

    # Draft rollout latency scales with depth gamma and average frontier width
    avg_width = max(1.0, (cfg.total_nodes - 1) / cfg.gamma)
    t_draft = cfg.gamma * (
        spec.draft_base_ms + spec.draft_comp_ms_per_tok * batch_size * avg_width
    )
    return t_draft + t_verify


def throughput_tok_per_s(
    batch_size: int,
    alpha: float,
    cfg: TreeConfig,
    spec: RooflineSpec = DEFAULT_ROOFLINE,
) -> Tuple[float, float, float]:
    """Return `(total_tok_per_s, per_seq_tok_per_s, step_ms)`."""
    e_tok = expected_tokens_per_step(alpha, cfg)
    lat_ms = step_latency_ms(batch_size, cfg, spec)
    per_seq = (e_tok / lat_ms) * 1e3
    return (batch_size * per_seq, per_seq, lat_ms)


def select_adapt_tree_config(
    batch_size: int,
    entropy: float,
    spec: RooflineSpec = DEFAULT_ROOFLINE,
) -> TreeConfig:
    """Confidence-Gated Adaptive Speculative Draft Tree (`AdaptTree-SpecDec`) controller.

    Uses live draft-token entropy `H` (mapped to `alpha_hat`) and current batch size `B`
    to choose the roofline-optimal `(gamma, fanout, K)` configuration, with exact AR
    (`gamma=0`) fallback preventing any high-batch or low-confidence slowdown inversion.
    """
    alpha_hat = entropy_to_alpha(entropy)
    best_cfg = AR_CONFIG
    best_tps = throughput_tok_per_s(batch_size, alpha_hat, AR_CONFIG, spec)[0]
    for cfg in ADAPT_CANDIDATES:
        tps = throughput_tok_per_s(batch_size, alpha_hat, cfg, spec)[0]
        if tps > best_tps + 1e-9:
            best_tps = tps
            best_cfg = cfg
    return best_cfg


def verify_exact_rejection_sampling(num_trials: int = 200, vocab_size: int = 128, seed: int = 42) -> float:
    """Verify exact FP64 zero-loss target distribution preservation (`TVD(p_spec, p_target)`).

    Computes the exact analytical marginal distribution induced by speculative rejection
    sampling `min(p, q) + (1 - sum min(p, q)) * normalize(max(0, p - q))` and returns
    the maximum Total Variation Distance across `num_trials` random `(p, q)` pairs.
    """
    rng = np.random.default_rng(seed)
    max_tvd = 0.0
    for _ in range(num_trials):
        p = rng.dirichlet(np.ones(vocab_size) * 0.7)
        q = rng.dirichlet(np.ones(vocab_size) * 0.7)
        acc_mass = np.minimum(p, q)
        p_accept = float(np.sum(acc_mass))
        resid = np.maximum(0.0, p - q)
        resid_sum = float(np.sum(resid))
        if resid_sum > 0.0:
            p_spec = acc_mass + (1.0 - p_accept) * (resid / resid_sum)
        else:
            p_spec = acc_mass
        tvd = 0.5 * float(np.sum(np.abs(p_spec - p)))
        if tvd > max_tvd:
            max_tvd = tvd
    return max_tvd


@dataclass
class GridCellResult:
    batch_size: int
    alpha: float
    ar_tps: float
    fixed5_tps: float
    fixed5_speedup: float
    wide_tps: float
    wide_speedup: float
    adapt_tps: float
    adapt_speedup: float
    adapt_cfg: TreeConfig


def run_batch_alpha_grid(
    batch_sizes: Tuple[int, ...] = BATCH_SIZES,
    alphas: Tuple[float, ...] = ALPHAS,
    spec: RooflineSpec = DEFAULT_ROOFLINE,
) -> Dict[Tuple[int, float], GridCellResult]:
    """Run full deterministic `(B, alpha)` sweep across all 4 policies."""
    grid: Dict[Tuple[int, float], GridCellResult] = {}
    for b in batch_sizes:
        for a in alphas:
            ar_tps = throughput_tok_per_s(b, a, AR_CONFIG, spec)[0]
            f5_tps = throughput_tok_per_s(b, a, FIXED_GAMMA5_CONFIG, spec)[0]
            wt_tps = throughput_tok_per_s(b, a, STATIC_WIDE_TREE_CONFIG, spec)[0]
            ent = alpha_to_entropy(a)
            ad_cfg = select_adapt_tree_config(b, ent, spec)
            ad_tps = throughput_tok_per_s(b, a, ad_cfg, spec)[0]
            grid[(b, a)] = GridCellResult(
                batch_size=b,
                alpha=a,
                ar_tps=ar_tps,
                fixed5_tps=f5_tps,
                fixed5_speedup=f5_tps / ar_tps,
                wide_tps=wt_tps,
                wide_speedup=wt_tps / ar_tps,
                adapt_tps=ad_tps,
                adapt_speedup=ad_tps / ar_tps,
                adapt_cfg=ad_cfg,
            )
    return grid


@dataclass
class MixedTraceResult:
    batch_size: int
    ar_tps: float
    fixed5_speedup: float
    wide_speedup: float
    adapt_speedup: float
    mean_gamma: float
    mean_tree_nodes: float


def run_mixed_entropy_trace(
    batch_sizes: Tuple[int, ...] = BATCH_SIZES,
    num_steps: int = 200,
    seed: int = 42,
    spec: RooflineSpec = DEFAULT_ROOFLINE,
) -> Dict[int, MixedTraceResult]:
    """Simulate a realistic bimodal workload alternating easy boilerplate (alpha~0.88)
    and hard reasoning/code tokens (alpha~0.35) across B=1..128.
    """
    rng = np.random.default_rng(seed)
    # 50% easy high-confidence spans, 50% hard high-entropy spans
    is_easy = rng.random(num_steps) < 0.5
    step_alphas = np.where(
        is_easy,
        rng.uniform(0.80, 0.92, size=num_steps),
        rng.uniform(0.28, 0.45, size=num_steps),
    )

    out: Dict[int, MixedTraceResult] = {}
    for b in batch_sizes:
        ar_toks = ar_ms = 0.0
        f5_toks = f5_ms = 0.0
        wt_toks = wt_ms = 0.0
        ad_toks = ad_ms = 0.0
        gammas: List[int] = []
        nodes: List[int] = []

        for a in step_alphas:
            a_f = float(a)
            ar_toks += b * expected_tokens_per_step(a_f, AR_CONFIG)
            ar_ms += step_latency_ms(b, AR_CONFIG, spec)

            f5_toks += b * expected_tokens_per_step(a_f, FIXED_GAMMA5_CONFIG)
            f5_ms += step_latency_ms(b, FIXED_GAMMA5_CONFIG, spec)

            wt_toks += b * expected_tokens_per_step(a_f, STATIC_WIDE_TREE_CONFIG)
            wt_ms += step_latency_ms(b, STATIC_WIDE_TREE_CONFIG, spec)

            cfg = select_adapt_tree_config(b, alpha_to_entropy(a_f), spec)
            ad_toks += b * expected_tokens_per_step(a_f, cfg)
            ad_ms += step_latency_ms(b, cfg, spec)
            gammas.append(cfg.gamma)
            nodes.append(cfg.total_nodes)

        ar_tps = (ar_toks / ar_ms) * 1e3
        f5_tps = (f5_toks / f5_ms) * 1e3
        wt_tps = (wt_toks / wt_ms) * 1e3
        ad_tps = (ad_toks / ad_ms) * 1e3
        out[b] = MixedTraceResult(
            batch_size=b,
            ar_tps=ar_tps,
            fixed5_speedup=f5_tps / ar_tps,
            wide_speedup=wt_tps / ar_tps,
            adapt_speedup=ad_tps / ar_tps,
            mean_gamma=float(np.mean(gammas)),
            mean_tree_nodes=float(np.mean(nodes)),
        )
    return out
