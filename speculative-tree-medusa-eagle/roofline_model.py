"""H100 SXM5 and B200 SXM batched speculative tree verification roofline model.

Models:
1. Per-step target verification latency c_ver(B, N) across batch sizes B and tree budgets N,
   capturing weight HBM reads, per-sequence KV-cache reads (amortized across N tree tokens),
   GEMM + tree-attention FLOPs, and kernel/communication overhead.
2. Exact batch-size crossover B*(N) where verification transitions from the HBM memory-bound
   plateau to the Tensor Core compute wall (t_compute(B, N) == t_mem(B, N)).
3. Draft-phase latency c_draft(B, D) for Medusa (1-shot MLP heads), EAGLE-2/3 (D sequential
   single-layer autoregressive draft passes), and separate 8B draft LLM.
4. Hardware-aware Sequoia joint optimizer: selects N*(B) and optimal tree T*(N*(B))
   maximizing net throughput TPS(B, T) = B * E[tau(T)] / (c_draft + c_ver).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from tree_topologies import SequoiaDPResult, sequoia_dp_optimize


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    hbm_bw_tb_s: float          # Peak HBM bandwidth (TB/s)
    fp8_tflops: float           # Peak FP8 dense Tensor Core TFLOP/s
    bf16_tflops: float          # Peak BF16 dense Tensor Core TFLOP/s
    bw_efficiency: float = 0.82
    compute_efficiency: float = 0.70
    launch_overhead_us: float = 180.0  # Per-forward-pass CUDA/all-reduce fixed floor (us)

    def effective_bw_bytes_s(self) -> float:
        return self.hbm_bw_tb_s * 1e12 * self.bw_efficiency

    def effective_flops_s(self, precision: str = "fp8") -> float:
        peak = self.fp8_tflops if precision == "fp8" else self.bf16_tflops
        return peak * 1e12 * self.compute_efficiency

    def ridge_point_flop_per_byte(self, precision: str = "fp8") -> float:
        return self.effective_flops_s(precision) / self.effective_bw_bytes_s()


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_billions: float
    n_layers: int
    d_model: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int = 128256


H100_SXM5 = HardwareSpec(
    name="H100-SXM5",
    hbm_bw_tb_s=3.35,
    fp8_tflops=1979.0,
    bf16_tflops=989.5,
    bw_efficiency=0.82,
    compute_efficiency=0.70,
    launch_overhead_us=180.0,
)

B200_SXM = HardwareSpec(
    name="B200-SXM",
    hbm_bw_tb_s=8.00,
    fp8_tflops=4500.0,
    bf16_tflops=2250.0,
    bw_efficiency=0.82,
    compute_efficiency=0.70,
    launch_overhead_us=140.0,
)

LLAMA3_70B = ModelSpec(
    name="Llama-3-70B",
    params_billions=70.6,
    n_layers=80,
    d_model=8192,
    n_kv_heads=8,
    head_dim=128,
)


@dataclass
class VerifyCostBreakdown:
    batch_size: int
    tree_budget: int
    total_tokens: int
    t_mem_ms: float
    t_compute_ms: float
    t_overhead_ms: float
    t_total_ms: float
    arithmetic_intensity: float
    ridge_point: float
    is_compute_bound: bool


def verify_latency_breakdown(
    hw: HardwareSpec,
    model: ModelSpec,
    batch_size: int,
    tree_budget: int,
    prefix_len: int = 2048,
    tp: int = 4,
    precision: str = "fp8",
) -> VerifyCostBreakdown:
    """Compute exact roofline verification latency c_ver(B, N) in milliseconds."""
    weight_bytes = 1.0 if precision == "fp8" else 2.0
    kv_bytes = 1.0 if precision == "fp8" else 2.0
    act_bytes = 2.0  # BF16 activations

    total_tokens = batch_size * tree_budget

    # Memory traffic per TP rank:
    # 1. Model weights read once per step (amortized over B * N tokens)
    m_weights = (model.params_billions * 1e9 * weight_bytes) / tp
    # 2. KV cache read once per sequence in batch B (amortized over N tree tokens)
    kv_per_seq = 2.0 * model.n_layers * model.n_kv_heads * model.head_dim * prefix_len * kv_bytes
    m_kv = (batch_size * kv_per_seq) / tp
    # 3. Activation & tree-attention scratchpad traffic (scales with B * N)
    m_act = (4.0 * model.n_layers * total_tokens * model.d_model * act_bytes) / tp

    total_bytes = m_weights + m_kv + m_act

    # Compute FLOPs per TP rank:
    # 1. Dense GEMM FLOPs: 2 * P * (B * N) / tp
    flops_gemm = (2.0 * model.params_billions * 1e9 * total_tokens) / tp
    # 2. Attention FLOPs (prefix + tree causal): 4 * L_layers * d_model * B * N * (prefix_len + N/2) / tp
    flops_attn = (
        4.0 * model.n_layers * model.d_model * total_tokens * (prefix_len + 0.5 * tree_budget)
    ) / tp
    total_flops = flops_gemm + flops_attn

    bw = hw.effective_bw_bytes_s()
    peak = hw.effective_flops_s(precision)
    ridge = peak / bw

    t_mem_ms = (total_bytes / bw) * 1e3
    t_compute_ms = (total_flops / peak) * 1e3

    # Tree-attention mask + all-reduce overhead grows gently with total_tokens
    t_overhead_ms = (hw.launch_overhead_us + 0.08 * total_tokens) * 1e-3
    t_total_ms = max(t_mem_ms, t_compute_ms) + t_overhead_ms

    ai = total_flops / total_bytes
    return VerifyCostBreakdown(
        batch_size=batch_size,
        tree_budget=tree_budget,
        total_tokens=total_tokens,
        t_mem_ms=t_mem_ms,
        t_compute_ms=t_compute_ms,
        t_overhead_ms=t_overhead_ms,
        t_total_ms=t_total_ms,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        is_compute_bound=(t_compute_ms > t_mem_ms),
    )


def draft_latency_ms(
    hw: HardwareSpec,
    model: ModelSpec,
    batch_size: int,
    tree_depth: int,
    tree_budget: int,
    draft_method: str = "eagle3",
    prefix_len: int = 2048,
    tp: int = 4,
    precision: str = "fp8",
) -> float:
    """Compute draft-phase latency c_draft(B, D, N) in milliseconds.

    Methods:
      - 'none': 0 ms (for N=1 autoregressive baseline)
      - 'medusa': 1 parallel MLP head forward pass (~2.5% of 1 target layer per head, parallel)
      - 'eagle3': `tree_depth` sequential single-layer autoregressive draft passes
      - 'draft_8b': `tree_depth` sequential passes of a separate 8B draft LLM
    """
    if tree_budget <= 1 or tree_depth <= 0 or draft_method == "none":
        return 0.0

    weight_bytes = 1.0 if precision == "fp8" else 2.0
    bw = hw.effective_bw_bytes_s()
    peak = hw.effective_flops_s(precision)

    if draft_method == "medusa":
        # K parallel MLP heads + LM-head projection (~0.8B effective params total)
        params = 0.8e9
        m_bytes = (params * weight_bytes) / tp
        flops = (2.0 * params * batch_size) / tp
        return max(m_bytes / bw, flops / peak) * 1e3 + 0.04

    if draft_method == "eagle3":
        # Single transformer decoder layer (~0.9B params + LM head shared/projected)
        # Runs `tree_depth` sequential steps; each step expands ~min(4, N) frontier nodes
        layer_params = (model.params_billions * 1e9) / model.n_layers
        kv_1layer = 2.0 * model.n_kv_heads * model.head_dim * prefix_len * weight_bytes
        frontier_w = min(4, max(1, tree_budget // max(1, tree_depth)))
        step_tokens = batch_size * frontier_w
        m_bytes = (layer_params * weight_bytes + batch_size * kv_1layer) / tp
        flops = (2.0 * layer_params * step_tokens) / tp
        per_step_ms = max(m_bytes / bw, flops / peak) * 1e3 + 0.035
        return tree_depth * per_step_ms

    if draft_method == "draft_8b":
        # Separate 8B draft model (32 layers) run `tree_depth` sequential steps
        params = 8.0e9
        kv_8b = 2.0 * 32 * 8 * 128 * prefix_len * weight_bytes
        step_tokens = batch_size * min(4, max(1, tree_budget // max(1, tree_depth)))
        m_bytes = (params * weight_bytes + batch_size * kv_8b) / tp
        flops = (2.0 * params * step_tokens) / tp
        per_step_ms = max(m_bytes / bw, flops / peak) * 1e3 + 0.08
        return tree_depth * per_step_ms

    raise ValueError(f"Unknown draft_method: {draft_method}")


def exact_batch_crossover(
    hw: HardwareSpec,
    model: ModelSpec,
    tree_budget: int,
    prefix_len: int = 2048,
    tp: int = 4,
    precision: str = "fp8",
) -> float:
    """Solve analytically for exact continuous batch size B*(N) where t_compute(B, N) == t_mem(B, N).

    Since:
      total_bytes(B) = W + B * (KV + N * A)
      total_flops(B) = B * N * (F_gemm + F_attn)
    Setting total_flops(B) / peak == total_bytes(B) / bw yields a linear equation in B:
      B * [ N * (F_gemm + F_attn) / ridge - (KV + N * A) ] = W
    """
    weight_bytes = 1.0 if precision == "fp8" else 2.0
    kv_bytes = 1.0 if precision == "fp8" else 2.0
    act_bytes = 2.0

    W = (model.params_billions * 1e9 * weight_bytes) / tp
    KV = (2.0 * model.n_layers * model.n_kv_heads * model.head_dim * prefix_len * kv_bytes) / tp
    A = (4.0 * model.n_layers * model.d_model * act_bytes) / tp

    F_per_tok = (
        2.0 * model.params_billions * 1e9
        + 4.0 * model.n_layers * model.d_model * (prefix_len + 0.5 * tree_budget)
    ) / tp

    ridge = hw.ridge_point_flop_per_byte(precision)
    denom = tree_budget * (F_per_tok / ridge - A) - KV
    if denom <= 0.0:
        return float("inf")
    return W / denom


@dataclass
class RooflineSweepPoint:
    batch_size: int
    tree_budget: int
    expected_tokens: float
    ar_tps: float
    spec_tps: float
    speedup: float
    t_draft_ms: float
    t_ver_ms: float
    is_compute_bound: bool
    arithmetic_intensity: float


def sweep_batched_roofline(
    hw: HardwareSpec,
    model: ModelSpec,
    profile: np.ndarray,
    batch_sizes: Sequence[int] = (1, 4, 16, 32, 64, 128),
    tree_budgets: Sequence[int] = (1, 4, 8, 16, 32, 64),
    draft_method: str = "eagle3",
    prefix_len: int = 2048,
    tp: int = 4,
    precision: str = "fp8",
    max_depth: int = 12,
) -> Tuple[List[RooflineSweepPoint], Dict[int, SequoiaDPResult], Dict[int, RooflineSweepPoint]]:
    """Run full (B, N) roofline sweep and select Sequoia hardware-aware optimal N*(B) per batch size.

    Returns:
      - all_points: list of RooflineSweepPoint for every (B, N)
      - dp_trees: dict mapping N -> SequoiaDPResult
      - best_by_batch: dict mapping B -> optimal RooflineSweepPoint maximizing throughput
    """
    dp_trees: Dict[int, SequoiaDPResult] = {}
    for n in tree_budgets:
        dp_trees[n] = sequoia_dp_optimize(n, profile, max_depth=min(max_depth, max(1, n - 1)))

    all_points: List[RooflineSweepPoint] = []
    best_by_batch: Dict[int, RooflineSweepPoint] = {}

    for b in batch_sizes:
        ar_ver = verify_latency_breakdown(hw, model, b, 1, prefix_len=prefix_len, tp=tp, precision=precision)
        ar_tps = (b * 1000.0) / ar_ver.t_total_ms

        best_pt: Optional[RooflineSweepPoint] = None
        for n in tree_budgets:
            dp_res = dp_trees[n]
            ver = verify_latency_breakdown(hw, model, b, n, prefix_len=prefix_len, tp=tp, precision=precision)
            d_ms = draft_latency_ms(
                hw,
                model,
                batch_size=b,
                tree_depth=dp_res.max_depth,
                tree_budget=n,
                draft_method="none" if n == 1 else draft_method,
                prefix_len=prefix_len,
                tp=tp,
                precision=precision,
            )
            step_ms = ver.t_total_ms + d_ms
            spec_tps = (b * dp_res.expected_tokens * 1000.0) / step_ms
            speedup = spec_tps / ar_tps

            pt = RooflineSweepPoint(
                batch_size=b,
                tree_budget=n,
                expected_tokens=dp_res.expected_tokens,
                ar_tps=ar_tps,
                spec_tps=spec_tps,
                speedup=speedup,
                t_draft_ms=d_ms,
                t_ver_ms=ver.t_total_ms,
                is_compute_bound=ver.is_compute_bound,
                arithmetic_intensity=ver.arithmetic_intensity,
            )
            all_points.append(pt)
            if best_pt is None or pt.speedup > best_pt.speedup:
                best_pt = pt

        assert best_pt is not None
        best_by_batch[b] = best_pt

    return all_points, dp_trees, best_by_batch
