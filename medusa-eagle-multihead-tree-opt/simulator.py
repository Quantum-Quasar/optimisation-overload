"""
medusa-eagle-multihead-tree-opt/simulator.py
============================================
Wave 33 Research Lab: Optimal Multi-Head / EAGLE-3 Feature-Draft Tree Topology
& Dynamic Draft-Depth Controller under Batch-Size Roofline Transitions.

Implements:
  1. Eagle3-Roofline-OptTree (NOVEL, PROMISING):
     Exact globally optimal rooted draft tree topology of size M maximizing
     expected accepted tokens E[tau(T)] = 1 + sum_{v in T} prod_{u in path(v)} p(u),
     plus exact lossless speculative tree verification (TVD = 0.0).
  2. Roofline-DynDepth-Ctrl (NOVEL, PROMISING):
     Batch-size roofline-aware dynamic (M, D) controller solving
     argmax_{M, D} E[tau(T*(M, D))] / T_step(B, M, D) across memory-bound
     to compute-bound GPU transitions (NVIDIA B200 & H100).
  3. Static-FullTree-HighBatch (BASELINE, NOT PROMISING):
     Fixed M=64, D=6 tree across all batch sizes; collapses past compute ridge.
  4. Uniform-Complete-kAry-Tree (BASELINE, NOT PROMISING):
     Symmetric k-ary tree wasting node budget on low-probability deep branches.
  5. Naive-Independent-Head-Draft (BASELINE, NOT PROMISING):
     Medusa-style unconditioned independent heads with super-exponential decay.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_tflops: float      # FP8/BF16 dense tensor TFLOP/s
    hbm_bw_tb_s: float      # HBM bandwidth in TB/s
    model_params_b: float   # Active model parameters in billions (e.g., 70B)
    weight_bytes: float     # Bytes per parameter (e.g., 1.0 for FP8, 2.0 for BF16)
    kv_bytes_per_tok: float # Bytes of KV cache per token across all layers
    draft_head_ms: float    # Per-depth EAGLE-3 / Medusa draft step latency (ms)

    @property
    def ridge_ai(self) -> float:
        """Operational intensity ridge point (FLOP/Byte)."""
        return (self.peak_tflops * 1e12) / (self.hbm_bw_tb_s * 1e12)


B200_SPEC = HardwareSpec(
    name="NVIDIA-B200-FP8",
    peak_tflops=4500.0,
    hbm_bw_tb_s=8.0,
    model_params_b=70.0,
    weight_bytes=1.0,
    kv_bytes_per_tok=327_680.0,  # 80 layers * 8 kv_heads * 128 dim * 2 (K,V) * 2B
    draft_head_ms=0.22,
)

H100_SPEC = HardwareSpec(
    name="NVIDIA-H100-FP8",
    peak_tflops=1979.0,
    hbm_bw_tb_s=3.35,
    model_params_b=70.0,
    weight_bytes=1.0,
    kv_bytes_per_tok=327_680.0,
    draft_head_ms=0.35,
)


@dataclass(frozen=True)
class AcceptanceModel:
    """Conditional per-branch acceptance probabilities p(depth, rank).

    For EAGLE-3 feature-conditioned drafting, p(d, r) decays gently with depth d
    and follows a Zipfian/power-law across sibling rank r >= 1.
    For Medusa independent heads, conditional acceptance decays much faster
    with depth because head d does not condition on sampled tokens 1..d-1.
    """
    base_top1: float = 0.78
    depth_decay: float = 0.96
    rank_zipf_alpha: float = 1.65
    max_branching: int = 8

    def branch_prob(self, depth: int, rank: int, conditioned: bool = True) -> float:
        """Probability that rank-th child (1-indexed) at depth (1-indexed) is accepted
        given its parent was accepted."""
        if rank < 1 or rank > self.max_branching or depth < 1:
            return 0.0
        # Normalize sibling mass so sum_{r=1}^K p(r) <= 0.98
        raw_ranks = np.array([r ** (-self.rank_zipf_alpha) for r in range(1, self.max_branching + 1)])
        # Top-1 gets base_top1, remaining mass distributed by Zipf tail
        if conditioned:
            top1_d = self.base_top1 * (self.depth_decay ** (depth - 1))
        else:
            # Unconditioned independent Medusa heads: steep degradation with depth
            top1_d = self.base_top1 * (0.72 ** (depth - 1))
        if rank == 1:
            return float(top1_d)
        rem_mass = max(0.0, min(0.96 - top1_d, 0.22 * (self.depth_decay ** (depth - 1))))
        tail_weights = raw_ranks[1:] / np.sum(raw_ranks[1:])
        return float(rem_mass * tail_weights[rank - 2])


@dataclass
class TreeResult:
    nodes: List[Tuple[int, ...]]
    expected_tokens: float
    max_depth: int
    size: int


def build_optimal_eagle_tree(
    budget_m: int,
    max_depth: int,
    acc_model: AcceptanceModel,
    conditioned: bool = True,
) -> TreeResult:
    """Exact globally optimal rooted tree of size M maximizing E[tau(T)].

    Because each node's marginal contribution g(v) = prod_{u in path(v)} p(u)
    is strictly non-increasing along any root-to-leaf path (0 <= p(u) <= 1),
    a max-heap frontier expansion selecting the highest-g(v) valid child at each
    step is guaranteed to produce the globally optimal connected rooted subtree.
    """
    if budget_m <= 0 or max_depth <= 0:
        return TreeResult(nodes=[], expected_tokens=1.0, max_depth=0, size=0)

    # Max-heap entries: (-prefix_prob, depth, path_tuple)
    heap: List[Tuple[float, int, Tuple[int, ...]]] = []
    for r in range(1, acc_model.max_branching + 1):
        p = acc_model.branch_prob(1, r, conditioned=conditioned)
        if p > 0.0:
            heapq.heappush(heap, (-p, 1, (r,)))

    selected: List[Tuple[int, ...]] = []
    total_gain = 0.0
    reached_depth = 0

    while heap and len(selected) < budget_m:
        neg_g, d, path = heapq.heappop(heap)
        g = -neg_g
        selected.append(path)
        total_gain += g
        if d > reached_depth:
            reached_depth = d
        if d < max_depth:
            for r in range(1, acc_model.max_branching + 1):
                p_child = acc_model.branch_prob(d + 1, r, conditioned=conditioned)
                if p_child > 0.0:
                    heapq.heappush(heap, (-(g * p_child), d + 1, path + (r,)))

    return TreeResult(
        nodes=selected,
        expected_tokens=1.0 + total_gain,
        max_depth=reached_depth,
        size=len(selected),
    )


def build_uniform_kary_tree(
    budget_m: int,
    k: int,
    max_depth: int,
    acc_model: AcceptanceModel,
    conditioned: bool = True,
) -> TreeResult:
    """Baseline: breadth-first symmetric complete k-ary tree truncated at M nodes."""
    if budget_m <= 0 or max_depth <= 0 or k <= 0:
        return TreeResult(nodes=[], expected_tokens=1.0, max_depth=0, size=0)

    selected: List[Tuple[int, ...]] = []
    total_gain = 0.0
    reached_depth = 0
    queue: List[Tuple[Tuple[int, ...], int, float]] = [((), 0, 1.0)]
    q_idx = 0

    while q_idx < len(queue) and len(selected) < budget_m:
        path, d, g = queue[q_idx]
        q_idx += 1
        if d >= max_depth:
            continue
        for r in range(1, min(k, acc_model.max_branching) + 1):
            if len(selected) >= budget_m:
                break
            p = acc_model.branch_prob(d + 1, r, conditioned=conditioned)
            child_g = g * p
            child_path = path + (r,)
            selected.append(child_path)
            total_gain += child_g
            if d + 1 > reached_depth:
                reached_depth = d + 1
            queue.append((child_path, d + 1, child_g))

    return TreeResult(
        nodes=selected,
        expected_tokens=1.0 + total_gain,
        max_depth=reached_depth,
        size=len(selected),
    )


def roofline_step_latency_ms(
    hw: HardwareSpec,
    batch_size: int,
    tree_size_m: int,
    draft_depth_d: int,
    seq_len: int = 4096,
) -> float:
    """Roofline latency (ms) for one speculative verification + draft step.

    Tokens verified per sequence = 1 (root) + tree_size_m.
    Pure AR decode corresponds to tree_size_m = 0, draft_depth_d = 0.
    """
    tokens_per_seq = 1 + tree_size_m
    total_tokens = batch_size * tokens_per_seq

    # Memory traffic: model weights + KV cache read across batch
    weight_bytes = hw.model_params_b * 1e9 * hw.weight_bytes
    kv_bytes = batch_size * seq_len * hw.kv_bytes_per_tok
    total_bytes = weight_bytes + kv_bytes
    t_mem_ms = (total_bytes / (hw.hbm_bw_tb_s * 1e12)) * 1e3

    # Compute FLOPs: 2 * P * total_tokens (dense GEMMs) + tree attention overhead
    flops = 2.0 * (hw.model_params_b * 1e9) * total_tokens
    t_compute_ms = (flops / (hw.peak_tflops * 1e12)) * 1e3

    t_verify_ms = max(t_mem_ms, t_compute_ms)
    # Draft overhead scales linearly with depth D and modestly with batch size
    t_draft_ms = draft_depth_d * hw.draft_head_ms * (1.0 + 0.004 * batch_size) if tree_size_m > 0 else 0.0
    return t_verify_ms + t_draft_ms


def throughput_tok_s(
    hw: HardwareSpec,
    batch_size: int,
    expected_tokens: float,
    tree_size_m: int,
    draft_depth_d: int,
    seq_len: int = 4096,
) -> float:
    """Aggregate cluster throughput in tokens/sec."""
    lat_ms = roofline_step_latency_ms(hw, batch_size, tree_size_m, draft_depth_d, seq_len=seq_len)
    return (batch_size * expected_tokens) / (lat_ms * 1e-3)


def roofline_dynamic_controller(
    hw: HardwareSpec,
    batch_size: int,
    acc_model: AcceptanceModel,
    seq_len: int = 4096,
    candidate_m: Tuple[int, ...] = (0, 2, 4, 8, 12, 16, 24, 32, 48, 64),
    candidate_d: Tuple[int, ...] = (0, 2, 3, 4, 5, 6, 8),
) -> Dict[str, float]:
    """Roofline-DynDepth-Ctrl: selects exact optimal (M*, D*) maximizing tok/s."""
    best_tps = -1.0
    best_cfg: Dict[str, float] = {}

    for m in candidate_m:
        depths = (0,) if m == 0 else tuple(d for d in candidate_d if d > 0)
        for d in depths:
            tree = build_optimal_eagle_tree(m, d, acc_model, conditioned=True)
            eff_d = tree.max_depth
            tps = throughput_tok_s(hw, batch_size, tree.expected_tokens, m, eff_d, seq_len=seq_len)
            if tps > best_tps:
                best_tps = tps
                best_cfg = {
                    "batch_size": float(batch_size),
                    "opt_m": float(m),
                    "opt_d": float(eff_d),
                    "expected_tokens": float(tree.expected_tokens),
                    "latency_ms": roofline_step_latency_ms(hw, batch_size, m, eff_d, seq_len=seq_len),
                    "throughput_tok_s": float(tps),
                }
    return best_cfg


def exact_speculative_verify_tvd(
    vocab_size: int = 64,
    num_trials: int = 200,
    seed: int = 42,
) -> float:
    """Analytically verifies exact lossless speculative rejection sampling (TVD = 0).

    For any draft distribution p and target distribution q, the exact acceptance
    probability is a(x) = min(1, q(x) / p(x)), and on rejection we draw from
    p_res(x) = max(0, q(x) - p(x)) / sum_y max(0, q(y) - p(y)).
    The exact marginal output distribution is:
      P_out(x) = p(x) * min(1, q(x)/p(x)) + (1 - sum_y min(p(y), q(y))) * p_res(x)
               = min(p(x), q(x)) + max(0, q(x) - p(x)) = q(x).
    Returns max TVD across `num_trials` random (p, q) pairs.
    """
    rng = np.random.default_rng(seed)
    max_tvd = 0.0
    for _ in range(num_trials):
        logits_q = rng.normal(0.0, 2.0, size=vocab_size)
        logits_p = logits_q + rng.normal(0.0, 0.8, size=vocab_size)
        q = np.exp(logits_q - np.max(logits_q))
        q /= np.sum(q)
        p = np.exp(logits_p - np.max(logits_p))
        p /= np.sum(p)

        accept_prob = np.minimum(1.0, q / np.maximum(p, 1e-30))
        total_accept = np.sum(p * accept_prob)
        diff = np.maximum(0.0, q - p)
        z = np.sum(diff)
        p_res = diff / z if z > 0.0 else np.zeros_like(q)
        p_out = p * accept_prob + (1.0 - total_accept) * p_res
        tvd = 0.5 * float(np.sum(np.abs(p_out - q)))
        if tvd > max_tvd:
            max_tvd = tvd
    return max_tvd


def run_benchmark_suite(seed: int = 42) -> Dict[str, object]:
    """Run deterministic full benchmark suite across B200 and H100."""
    acc = AcceptanceModel()
    seq_len = 4096
    batches = [1, 4, 8, 16, 32, 64, 128, 256]

    # 1. Tree topology comparison at M=32, D=6
    opt_tree_32 = build_optimal_eagle_tree(32, 6, acc, conditioned=True)
    kary_tree_32 = build_uniform_kary_tree(32, 3, 6, acc, conditioned=True)
    indep_tree_32 = build_optimal_eagle_tree(32, 6, acc, conditioned=False)

    # 2. Batch-size roofline sweep on B200
    static_m, static_d = 64, 6
    static_tree = build_optimal_eagle_tree(static_m, static_d, acc, conditioned=True)

    b200_rows = []
    for b in batches:
        ar_tps = throughput_tok_s(B200_SPEC, b, 1.0, 0, 0, seq_len=seq_len)
        static_tps = throughput_tok_s(B200_SPEC, b, static_tree.expected_tokens, static_m, static_tree.max_depth, seq_len=seq_len)
        dyn = roofline_dynamic_controller(B200_SPEC, b, acc, seq_len=seq_len)
        b200_rows.append({
            "B": b,
            "ar_tps": ar_tps,
            "static64_tps": static_tps,
            "static64_vs_ar": static_tps / ar_tps,
            "dyn_tps": dyn["throughput_tok_s"],
            "dyn_vs_ar": dyn["throughput_tok_s"] / ar_tps,
            "dyn_vs_static64": dyn["throughput_tok_s"] / static_tps,
            "opt_m": int(dyn["opt_m"]),
            "opt_d": int(dyn["opt_d"]),
            "exp_tok": dyn["expected_tokens"],
        })

    # 3. H100 spot check at B=1 and B=128
    h100_b1_ar = throughput_tok_s(H100_SPEC, 1, 1.0, 0, 0, seq_len=seq_len)
    h100_b1_dyn = roofline_dynamic_controller(H100_SPEC, 1, acc, seq_len=seq_len)
    h100_b128_ar = throughput_tok_s(H100_SPEC, 128, 1.0, 0, 0, seq_len=seq_len)
    h100_b128_static = throughput_tok_s(H100_SPEC, 128, static_tree.expected_tokens, static_m, static_tree.max_depth, seq_len=seq_len)
    h100_b128_dyn = roofline_dynamic_controller(H100_SPEC, 128, acc, seq_len=seq_len)

    # 4. Exactness check
    max_tvd = exact_speculative_verify_tvd(vocab_size=64, num_trials=200, seed=seed)

    return {
        "tree_m32": {
            "opt_exp_tokens": opt_tree_32.expected_tokens,
            "kary3_exp_tokens": kary_tree_32.expected_tokens,
            "indep_exp_tokens": indep_tree_32.expected_tokens,
            "opt_vs_kary_gain_pct": (opt_tree_32.expected_tokens / kary_tree_32.expected_tokens - 1.0) * 100.0,
            "opt_vs_indep_gain_pct": (opt_tree_32.expected_tokens / indep_tree_32.expected_tokens - 1.0) * 100.0,
        },
        "b200_sweep": b200_rows,
        "h100_b1_speedup": h100_b1_dyn["throughput_tok_s"] / h100_b1_ar,
        "h100_b128_static_vs_ar": h100_b128_static / h100_b128_ar,
        "h100_b128_dyn_vs_static": h100_b128_dyn["throughput_tok_s"] / h100_b128_static,
        "max_tvd": max_tvd,
    }
