"""Compiler lowering models, ragged varlen FP64 reference kernels, DP-optimal
CUDA Graph bucket synthesis, and GuardBudget-SymJIT controller for
`dynamic-shape-ragged-compiler/`.

All workloads use deterministic PRNG seeds for 100% reproducibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Hardware & Model Profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareProfile:
    """Roofline and compiler-overhead profile for an LLM serving deployment."""
    name: str
    # Model dimensions (e.g., Llama-3-70B FP8)
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    tp_size: int
    # Compute & memory bandwidth (per-GPU effective sustained)
    tflops_fp8: float          # effective sustained FP8 TFLOPS per GPU
    hbm_bw_tb_s: float         # effective sustained HBM bandwidth (TB/s) per GPU
    weight_bytes_per_gpu: float  # model weights per GPU in bytes
    kv_bytes_per_tok_per_gpu: float  # KV cache bytes per token across all layers per GPU
    # Kernel launch & CUDA Graph parameters
    kernels_per_layer: int     # kernels dispatched per transformer layer
    extra_kernels: int         # embedding, final norm, lm_head
    cpu_launch_us_per_kernel: float  # eager CPU dispatch overhead per kernel (us)
    graph_launch_us: float     # single CUDA Graph replay launch overhead (us)
    sym_kernel_launch_us_per_kernel: float  # fused symbolic Triton/Inductor launch (us)
    sym_kernel_fusion_factor: float  # fusion reduces kernel count vs eager
    # Memory & JIT parameters
    graph_hbm_budget_gb: float       # max HBM budget allocated for CUDA Graph pool (GB)
    graph_shared_pool_base_gb: float # high-water-mark shared activation pool (GB)
    graph_meta_mb_per_graph: float   # per-graph metadata/node descriptor overhead (MB)
    unaliased_graph_mb_per_graph: float  # per-graph HBM without shared-pool aliasing (MB)
    jit_compile_sec_per_shape: float # shape-specialized JIT compile time (seconds)
    sym_jit_compile_sec: float       # one-time symbolic-shape JIT compile time (seconds)

    @property
    def eager_kernel_count(self) -> int:
        return self.num_layers * self.kernels_per_layer + self.extra_kernels

    @property
    def eager_launch_ms(self) -> float:
        return (self.eager_kernel_count * self.cpu_launch_us_per_kernel) / 1000.0

    @property
    def graph_launch_ms(self) -> float:
        return self.graph_launch_us / 1000.0

    @property
    def sym_launch_ms(self) -> float:
        fused_kernels = max(1, int(round(self.eager_kernel_count / self.sym_kernel_fusion_factor)))
        return (fused_kernels * self.sym_kernel_launch_us_per_kernel) / 1000.0

    @property
    def max_shared_pool_graphs(self) -> int:
        avail_mb = max(0.0, (self.graph_hbm_budget_gb - self.graph_shared_pool_base_gb) * 1024.0)
        return int(avail_mb // self.graph_meta_mb_per_graph)


H100_TP4_LLAMA70B = HardwareProfile(
    name="H100-SXM5-TP4 (Llama-3-70B FP8)",
    num_layers=80,
    hidden_dim=8192,
    ffn_dim=28672,
    num_q_heads=64,
    num_kv_heads=8,
    head_dim=128,
    tp_size=4,
    tflops_fp8=1150.0,       # sustained effective FP8 TFLOPS/GPU
    hbm_bw_tb_s=2.85,        # sustained HBM3 bandwidth/GPU
    weight_bytes_per_gpu=17.5e9,  # 70B * 1B / 4
    kv_bytes_per_tok_per_gpu=80.0 * 2.0 * (8 / 4) * 128.0 * 1.0,  # FP8 KV = 40,960 B/tok/GPU
    kernels_per_layer=9,     # norm, qkv, rope, kv_store, attn, o_proj, allreduce, norm+ffn, allreduce
    extra_kernels=8,
    cpu_launch_us_per_kernel=18.0,  # 728 * 18 us = 13.104 ms eager CPU launch
    graph_launch_us=28.0,           # 0.028 ms CUDA Graph replay
    sym_kernel_launch_us_per_kernel=15.0,
    sym_kernel_fusion_factor=2.2,   # Inductor/Triton fuses elementwise ops -> ~331 kernels (~4.96 ms)
    graph_hbm_budget_gb=4.0,        # 4.0 GB reserved for CUDA Graphs (rest for weights + KV cache)
    graph_shared_pool_base_gb=1.6,  # shared activation workspace pool
    graph_meta_mb_per_graph=16.0,   # ~16 MB per captured graph descriptor + param buffers
    unaliased_graph_mb_per_graph=220.0,  # ~220 MB per unaliased static graph
    jit_compile_sec_per_shape=1.25, # 1.25s per torch.compile(dynamic=False) guard miss
    sym_jit_compile_sec=2.10,       # 2.10s one-time dynamic=True symbolic compile
)

B200_TP2_LLAMA70B = HardwareProfile(
    name="B200-SXM-TP2 (Llama-3-70B FP8)",
    num_layers=80,
    hidden_dim=8192,
    ffn_dim=28672,
    num_q_heads=64,
    num_kv_heads=8,
    head_dim=128,
    tp_size=2,
    tflops_fp8=2800.0,       # sustained effective FP8 TFLOPS/GPU
    hbm_bw_tb_s=6.8,         # sustained HBM3e bandwidth/GPU
    weight_bytes_per_gpu=35.0e9,  # 70B * 1B / 2
    kv_bytes_per_tok_per_gpu=80.0 * 2.0 * (8 / 2) * 128.0 * 1.0,  # 81,920 B/tok/GPU
    kernels_per_layer=9,
    extra_kernels=8,
    cpu_launch_us_per_kernel=18.0,  # CPU launch does NOT shrink with faster GPU!
    graph_launch_us=25.0,
    sym_kernel_launch_us_per_kernel=15.0,
    sym_kernel_fusion_factor=2.2,
    graph_hbm_budget_gb=6.0,
    graph_shared_pool_base_gb=2.4,
    graph_meta_mb_per_graph=20.0,
    unaliased_graph_mb_per_graph=280.0,
    jit_compile_sec_per_shape=1.25,
    sym_jit_compile_sec=2.10,
)


# ---------------------------------------------------------------------------
# Serving Iteration & Trace Representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ServingBatch:
    """One continuous-batching serving iteration."""
    batch_size: int                  # B in [1, 256]
    active_tokens: Tuple[int, ...]   # q_i per sequence (1 for decode, >1 for prefill)
    kv_lengths: Tuple[int, ...]      # total KV context length L_i per sequence in [128, 32768]

    @property
    def total_active_tokens(self) -> int:
        return sum(self.active_tokens)

    @property
    def max_active_len(self) -> int:
        return max(self.active_tokens)

    @property
    def total_kv_tokens(self) -> int:
        return sum(self.kv_lengths)

    @property
    def max_kv_len(self) -> int:
        return max(self.kv_lengths)


def generate_serving_traces(seed: int = 20261218) -> Dict[str, List[ServingBatch]]:
    """Generate 4 deterministic realistic LLM serving traces."""
    rng = np.random.default_rng(seed)
    traces: Dict[str, List[ServingBatch]] = {}

    # 1. Pareto-HeavyTail: mixed decode + chunked prefill, ragged lengths [128, 32768]
    pareto_batches: List[ServingBatch] = []
    for _ in range(1500):
        b = int(np.clip(np.round(rng.pareto(1.8) * 8.0) + 1, 1, 128))
        kv_lens = np.clip(np.round(128.0 * (1.0 + rng.pareto(1.15, size=b) * 4.5)), 128, 32768).astype(int)
        is_prefill = rng.random(b) < 0.08
        q_lens = np.ones(b, dtype=int)
        for i in range(b):
            if is_prefill[i]:
                q_lens[i] = int(min(kv_lens[i], max(64, int(rng.pareto(1.6) * 192.0 + 64))))
        pareto_batches.append(ServingBatch(b, tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens)))
    traces["Pareto-HeavyTail"] = pareto_batches

    # 2. Zipfian-Skew: Zipfian sequence lengths [128, 32768], dynamic B in [1, 256]
    zipf_batches: List[ServingBatch] = []
    for _ in range(1500):
        b = int(np.clip(rng.zipf(1.35) * 2, 1, 256))
        kv_raw = rng.zipf(1.25, size=b) * 128
        kv_lens = np.clip(kv_raw, 128, 32768).astype(int)
        is_prefill = rng.random(b) < 0.05
        q_lens = np.ones(b, dtype=int)
        for i in range(b):
            if is_prefill[i]:
                q_lens[i] = int(min(kv_lens[i], max(128, int(rng.zipf(1.4) * 128))))
        zipf_batches.append(ServingBatch(b, tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens)))
    traces["Zipfian-Skew"] = zipf_batches

    # 3. SmallBatch-Decode: latency-sensitive low-B decode (B in [1, 16], L in [256, 16384])
    small_decode: List[ServingBatch] = []
    for _ in range(1500):
        b = int(rng.integers(1, 17))
        kv_lens = np.clip(np.round(256.0 * (1.0 + rng.pareto(1.3, size=b) * 3.0)), 256, 16384).astype(int)
        q_lens = np.ones(b, dtype=int)
        small_decode.append(ServingBatch(b, tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens)))
    traces["SmallBatch-Decode"] = small_decode

    # 4. Ragged-PrefillMix: prefill-heavy ragged batches (B in [2, 32], q_i in [128, 8192])
    prefill_mix: List[ServingBatch] = []
    for _ in range(1000):
        b = int(rng.integers(2, 33))
        q_lens = np.clip(np.round(128.0 * (1.0 + rng.pareto(1.2, size=b) * 3.5)), 128, 8192).astype(int)
        kv_lens = q_lens.copy()
        prefill_mix.append(ServingBatch(b, tuple(int(x) for x in q_lens), tuple(int(x) for x in kv_lens)))
    traces["Ragged-PrefillMix"] = prefill_mix

    return traces


# ---------------------------------------------------------------------------
# Roofline Execution Cost Model
# ---------------------------------------------------------------------------

def linear_step_ms(hw: HardwareProfile, num_tokens: int) -> Tuple[float, float]:
    """Compute (time_ms, flops) for dense linear/FFN/norm layers over `num_tokens`."""
    d = hw.hidden_dim
    d_kv = hw.num_kv_heads * hw.head_dim
    d_ffn = hw.ffn_dim
    flops_per_tok_layer = (2.0 * d * (d + 2.0 * d_kv) + 2.0 * d * d + 6.0 * d * d_ffn) / hw.tp_size
    total_flops = hw.num_layers * num_tokens * flops_per_tok_layer
    t_compute_ms = (total_flops / (hw.tflops_fp8 * 1e12)) * 1e3

    act_bytes = hw.num_layers * num_tokens * 12.0 * d * 2.0 / hw.tp_size
    total_bytes = hw.weight_bytes_per_gpu + act_bytes
    t_mem_ms = (total_bytes / (hw.hbm_bw_tb_s * 1e12)) * 1e3

    return max(t_compute_ms, t_mem_ms), total_flops


def roofline_launch_cutoff_tokens(hw: HardwareProfile) -> int:
    """Exact roofline token threshold T_cutoff* above which GPU linear compute
    completely hides symbolic-shape kernel launch overhead (0.25 * T_lin(T) >= T_sym_launch).

    Below T_cutoff*, CUDA Graphs save real host dispatch latency.
    Above T_cutoff*, symbolic varlen incurs 0 unhidden launch stall and 0% padding waste!
    """
    lo, hi = 1, 65536
    while lo < hi:
        mid = (lo + hi) // 2
        t_lin, _ = linear_step_ms(hw, mid)
        if t_lin * 0.25 >= hw.sym_launch_ms:
            hi = mid
        else:
            lo = mid + 1
    return lo


def attention_step_ms(
    hw: HardwareProfile,
    active_tokens: Sequence[int],
    kv_lengths: Sequence[int],
    padded_2d_shape: Tuple[int, int] | None = None,
) -> Tuple[float, float]:
    """Compute (time_ms, flops) for attention (ragged varlen vs static 2D padded)."""
    q_heads_gpu = hw.num_q_heads / hw.tp_size
    d_h = hw.head_dim

    if padded_2d_shape is None:
        attn_pairs = sum(q * l for q, l in zip(active_tokens, kv_lengths))
        kv_toks_read = sum(kv_lengths)
    else:
        b_pad, l_pad = padded_2d_shape
        q_pad = max(active_tokens) if max(active_tokens) > 1 else 1
        attn_pairs = b_pad * q_pad * l_pad
        kv_toks_read = b_pad * l_pad

    total_flops = hw.num_layers * 4.0 * q_heads_gpu * d_h * attn_pairs
    t_compute_ms = (total_flops / (hw.tflops_fp8 * 1e12)) * 1e3

    kv_bytes = kv_toks_read * hw.kv_bytes_per_tok_per_gpu
    t_mem_ms = (kv_bytes / (hw.hbm_bw_tb_s * 1e12)) * 1e3

    return max(t_compute_ms, t_mem_ms), total_flops


# ---------------------------------------------------------------------------
# Exact FP64 Numerical Parity Verification: Ragged Varlen vs Reference
# ---------------------------------------------------------------------------

def fp64_reference_ragged_block(
    xs: List[np.ndarray],
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    w_up: np.ndarray,
    w_gate: np.ndarray,
    w_down: np.ndarray,
) -> List[np.ndarray]:
    """Exact per-sequence causal self-attention + SwiGLU MLP in FP64."""
    outs: List[np.ndarray] = []
    d = w_q.shape[0]
    scale = 1.0 / math.sqrt(d)
    for x in xs:
        L = x.shape[0]
        q = x @ w_q
        k = x @ w_k
        v = x @ w_v
        scores = (q @ k.T) * scale
        mask = np.triu(np.full((L, L), -np.inf, dtype=np.float64), k=1)
        scores = scores + mask
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - scores_max)
        probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        attn_out = (probs @ v) @ w_o
        h = x + attn_out
        gate = h @ w_gate
        silu_gate = gate / (1.0 + np.exp(-gate))
        ffn_out = (silu_gate * (h @ w_up)) @ w_down
        outs.append(h + ffn_out)
    return outs


def fp64_ragged_varlen_bucketed_block(
    xs: List[np.ndarray],
    token_bucket: int,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    w_up: np.ndarray,
    w_gate: np.ndarray,
    w_down: np.ndarray,
) -> Tuple[List[np.ndarray], int, int]:
    """SymGraph-RaggedDP lowering in FP64:
      1. Pack ragged sequences into 1D CSR tensor [T_active, D] with `cu_seqlens`.
      2. Pad 1D token tensor to `token_bucket >= T_active` for graphed GEMMs (QKV, O, SwiGLU).
      3. Run exact varlen attention over `cu_seqlens` (ZERO attention padding tokens!).
      4. Unpack back to per-sequence outputs.
    """
    lens = [x.shape[0] for x in xs]
    t_active = sum(lens)
    assert token_bucket >= t_active, f"bucket {token_bucket} < T_active {t_active}"
    d = xs[0].shape[1]
    scale = 1.0 / math.sqrt(d)

    x_buf = np.zeros((token_bucket, d), dtype=np.float64)
    cu_seqlens = [0]
    offset = 0
    for x in xs:
        L = x.shape[0]
        x_buf[offset : offset + L] = x
        offset += L
        cu_seqlens.append(offset)

    q_buf = x_buf @ w_q
    k_buf = x_buf @ w_k
    v_buf = x_buf @ w_v

    ctx_buf = np.zeros((token_bucket, d), dtype=np.float64)
    attn_pairs = 0
    for i in range(len(xs)):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        L = e - s
        attn_pairs += L * L
        qi, ki, vi = q_buf[s:e], k_buf[s:e], v_buf[s:e]
        scores = (qi @ ki.T) * scale
        mask = np.triu(np.full((L, L), -np.inf, dtype=np.float64), k=1)
        scores = scores + mask
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - scores_max)
        probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        ctx_buf[s:e] = probs @ vi

    h_buf = x_buf + (ctx_buf @ w_o)
    gate_buf = h_buf @ w_gate
    silu_buf = gate_buf / (1.0 + np.exp(-gate_buf))
    out_buf = h_buf + ((silu_buf * (h_buf @ w_up)) @ w_down)

    outs = [out_buf[cu_seqlens[i] : cu_seqlens[i + 1]].copy() for i in range(len(xs))]
    return outs, attn_pairs, token_bucket


def verify_fp64_ragged_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 parity (<1e-13) of SymGraph-RaggedDP vs reference."""
    rng = np.random.default_rng(seed)
    seq_lens = [7, 19, 3, 64, 11, 29]
    d, d_ffn = 32, 64
    xs = [rng.standard_normal((L, d)) * 0.2 for L in seq_lens]
    w_q = rng.standard_normal((d, d)) * 0.15
    w_k = rng.standard_normal((d, d)) * 0.15
    w_v = rng.standard_normal((d, d)) * 0.15
    w_o = rng.standard_normal((d, d)) * 0.15
    w_up = rng.standard_normal((d, d_ffn)) * 0.15
    w_gate = rng.standard_normal((d, d_ffn)) * 0.15
    w_down = rng.standard_normal((d_ffn, d)) * 0.15

    ref_outs = fp64_reference_ragged_block(xs, w_q, w_k, w_v, w_o, w_up, w_gate, w_down)
    t_active = sum(seq_lens)
    bucket = 160
    rag_outs, attn_pairs, padded_lin = fp64_ragged_varlen_bucketed_block(
        xs, bucket, w_q, w_k, w_v, w_o, w_up, w_gate, w_down
    )

    max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(ref_outs, rag_outs))
    exact_attn_pairs = sum(L * L for L in seq_lens)
    padded_2d_attn_pairs = len(seq_lens) * (max(seq_lens) ** 2)
    return {
        "max_abs_err": max_err,
        "exact_attn_pairs": float(exact_attn_pairs),
        "varlen_attn_pairs": float(attn_pairs),
        "padded_2d_attn_pairs": float(padded_2d_attn_pairs),
        "attn_2d_waste_ratio": float(padded_2d_attn_pairs / exact_attn_pairs),
        "linear_bucket_tokens": float(padded_lin),
        "active_tokens": float(t_active),
    }


# ---------------------------------------------------------------------------
# Exact DP-Optimal Bucket Synthesis: O(K N^2) Reference & O(K N log N) D&C
# ---------------------------------------------------------------------------

def _build_prefix_sums(xs: np.ndarray, ws: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(xs)
    pref_w = np.zeros(n + 1, dtype=np.float64)
    pref_wx = np.zeros(n + 1, dtype=np.float64)
    pref_w[1:] = np.cumsum(ws)
    pref_wx[1:] = np.cumsum(ws * xs)
    return pref_w, pref_wx


def bucket_interval_cost(
    l: int, r: int, xs: np.ndarray, pref_w: np.ndarray, pref_wx: np.ndarray
) -> float:
    """Exact 1D padding cost for assigning indices [l..r] (inclusive) to bucket xs[r]."""
    w_sum = pref_w[r + 1] - pref_w[l]
    wx_sum = pref_wx[r + 1] - pref_wx[l]
    return float(xs[r] * w_sum - wx_sum)


def solve_dp_buckets_exact(
    xs: Sequence[int], ws: Sequence[float], k: int
) -> Tuple[float, List[int]]:
    """Reference O(K * N^2) exact dynamic programming for 1D bucket synthesis."""
    x_arr = np.asarray(xs, dtype=np.float64)
    w_arr = np.asarray(ws, dtype=np.float64)
    n = len(x_arr)
    if n == 0:
        return 0.0, []
    k = min(max(1, k), n)
    pref_w, pref_wx = _build_prefix_sums(x_arr, w_arr)

    inf = float("inf")
    dp = np.full((k + 1, n), inf, dtype=np.float64)
    parent = np.full((k + 1, n), -1, dtype=np.int64)

    for j in range(n):
        dp[1, j] = bucket_interval_cost(0, j, x_arr, pref_w, pref_wx)

    for b in range(2, k + 1):
        for j in range(b - 1, n):
            best_val = inf
            best_p = -1
            for p in range(b - 2, j):
                val = dp[b - 1, p] + bucket_interval_cost(p + 1, j, x_arr, pref_w, pref_wx)
                if val < best_val:
                    best_val = val
                    best_p = p
            dp[b, j] = best_val
            parent[b, j] = best_p

    indices: List[int] = []
    cur = n - 1
    for b in range(k, 0, -1):
        indices.append(cur)
        cur = int(parent[b, cur])
    indices.reverse()
    return float(dp[k, n - 1]), [int(xs[i]) for i in indices]


def solve_dp_buckets_dnc(
    xs: Sequence[int], ws: Sequence[float], k: int
) -> Tuple[float, List[int]]:
    """Accelerated O(K * N log N) Divide-and-Conquer DP exploiting the Monge /
    Quadrangle Inequality of 1D padding cost C(l, r).
    """
    x_arr = np.asarray(xs, dtype=np.float64)
    w_arr = np.asarray(ws, dtype=np.float64)
    n = len(x_arr)
    if n == 0:
        return 0.0, []
    k = min(max(1, k), n)
    pref_w, pref_wx = _build_prefix_sums(x_arr, w_arr)

    inf = float("inf")
    dp = np.full((k + 1, n), inf, dtype=np.float64)
    parent = np.full((k + 1, n), -1, dtype=np.int64)

    for j in range(n):
        dp[1, j] = bucket_interval_cost(0, j, x_arr, pref_w, pref_wx)

    for b in range(2, k + 1):
        prev_dp = dp[b - 1]
        cur_dp = dp[b]
        cur_par = parent[b]

        def compute(lo: int, hi: int, opt_lo: int, opt_hi: int) -> None:
            if lo > hi:
                return
            mid = (lo + hi) // 2
            best_val = inf
            best_p = opt_lo
            upper_p = min(mid - 1, opt_hi)
            lower_p = max(b - 2, opt_lo)
            for p in range(lower_p, upper_p + 1):
                val = prev_dp[p] + bucket_interval_cost(p + 1, mid, x_arr, pref_w, pref_wx)
                if val < best_val:
                    best_val = val
                    best_p = p
            cur_dp[mid] = best_val
            cur_par[mid] = best_p
            compute(lo, mid - 1, opt_lo, best_p)
            compute(mid + 1, hi, best_p, opt_hi)

        compute(b - 1, n - 1, b - 2, n - 2)

    indices: List[int] = []
    cur = n - 1
    for b in range(k, 0, -1):
        indices.append(cur)
        cur = int(parent[b, cur])
    indices.reverse()
    return float(dp[k, n - 1]), [int(xs[i]) for i in indices]


def _histogram_from_tokens(token_counts: Sequence[int]) -> Tuple[List[int], List[float]]:
    counts: Dict[int, int] = {}
    for t in token_counts:
        counts[t] = counts.get(t, 0) + 1
    xs = sorted(counts.keys())
    ws = [float(counts[x]) for x in xs]
    return xs, ws


def _lookup_bucket(val: int, buckets: Sequence[int]) -> int | None:
    lo, hi = 0, len(buckets) - 1
    ans = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if buckets[mid] >= val:
            ans = buckets[mid]
            hi = mid - 1
        else:
            lo = mid + 1
    return ans


def _pow2_ceil(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


# ---------------------------------------------------------------------------
# Policy Evaluation & Simulation Results
# ---------------------------------------------------------------------------

@dataclass
class PolicyResult:
    policy: str
    trace: str
    hardware: str
    total_time_ms: float
    launch_time_ms: float
    compute_and_pad_ms: float
    jit_compile_ms: float
    useful_flops: float
    executed_flops: float
    padding_waste_pct: float
    launch_overhead_pct: float
    jit_stall_pct: float
    hbm_graph_gb: float
    hbm_budget_gb: float
    oom_violation: bool
    num_graphs_captured: int
    num_recompiles: int
    symbolic_fallback_pct: float


def _useful_step_flops(hw: HardwareProfile, batch: ServingBatch) -> float:
    _, lin_f = linear_step_ms(hw, batch.total_active_tokens)
    _, attn_f = attention_step_ms(hw, batch.active_tokens, batch.kv_lengths, padded_2d_shape=None)
    return lin_f + attn_f


def evaluate_eager_ungraphed(
    hw: HardwareProfile, trace_name: str, batches: Sequence[ServingBatch]
) -> PolicyResult:
    """Dead End 1: Pure eager Python/CUDA dispatch (ragged varlen kernels, no CUDA Graphs)."""
    launch_ms = 0.0
    comp_ms = 0.0
    useful_f = 0.0
    exec_f = 0.0
    for b in batches:
        l_ms, lf = linear_step_ms(hw, b.total_active_tokens)
        a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
        gpu_ms = l_ms + a_ms
        step_launch_stall = max(0.0, hw.eager_launch_ms - gpu_ms * 0.25)
        launch_ms += step_launch_stall
        comp_ms += gpu_ms
        useful_f += lf + af
        exec_f += lf + af

    total_ms = launch_ms + comp_ms
    return PolicyResult(
        policy="Eager-Ungraphed",
        trace=trace_name,
        hardware=hw.name,
        total_time_ms=total_ms,
        launch_time_ms=launch_ms,
        compute_and_pad_ms=comp_ms,
        jit_compile_ms=0.0,
        useful_flops=useful_f,
        executed_flops=exec_f,
        padding_waste_pct=0.0,
        launch_overhead_pct=100.0 * launch_ms / total_ms,
        jit_stall_pct=0.0,
        hbm_graph_gb=0.0,
        hbm_budget_gb=hw.graph_hbm_budget_gb,
        oom_violation=False,
        num_graphs_captured=0,
        num_recompiles=0,
        symbolic_fallback_pct=0.0,
    )


def evaluate_static_2d_padded(
    hw: HardwareProfile, trace_name: str, batches: Sequence[ServingBatch]
) -> PolicyResult:
    """Dead End 2a: Static 2D rectangular padding (pow2 B_bucket x pow2 L_max) with CUDA Graphs."""
    launch_ms = 0.0
    comp_ms = 0.0
    useful_f = 0.0
    exec_f = 0.0
    shapes_seen = set()

    for b in batches:
        b_pad = _pow2_ceil(b.batch_size)
        l_pad = max(128, _pow2_ceil(b.max_kv_len))
        q_pad = _pow2_ceil(b.max_active_len) if b.max_active_len > 1 else 1
        shapes_seen.add((b_pad, q_pad, l_pad))

        lin_toks = b_pad * q_pad
        l_ms, lf = linear_step_ms(hw, lin_toks)
        a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=(b_pad, l_pad))
        launch_ms += hw.graph_launch_ms
        comp_ms += l_ms + a_ms
        useful_f += _useful_step_flops(hw, b)
        exec_f += lf + af

    n_graphs = len(shapes_seen)
    hbm_gb = hw.graph_shared_pool_base_gb + (n_graphs * hw.graph_meta_mb_per_graph) / 1024.0
    total_ms = launch_ms + comp_ms
    pad_pct = 100.0 * max(0.0, exec_f - useful_f) / max(1.0, exec_f)
    return PolicyResult(
        policy="Static-2D-Padded",
        trace=trace_name,
        hardware=hw.name,
        total_time_ms=total_ms,
        launch_time_ms=launch_ms,
        compute_and_pad_ms=comp_ms,
        jit_compile_ms=0.0,
        useful_flops=useful_f,
        executed_flops=exec_f,
        padding_waste_pct=pad_pct,
        launch_overhead_pct=100.0 * launch_ms / total_ms,
        jit_stall_pct=0.0,
        hbm_graph_gb=hbm_gb,
        hbm_budget_gb=hw.graph_hbm_budget_gb,
        oom_violation=(hbm_gb > hw.graph_hbm_budget_gb),
        num_graphs_captured=n_graphs,
        num_recompiles=0,
        symbolic_fallback_pct=0.0,
    )


def evaluate_static_pow2_1d(
    hw: HardwareProfile, trace_name: str, batches: Sequence[ServingBatch]
) -> PolicyResult:
    """Dead End 2b: Naive power-of-2 1D token bucketing + ragged varlen attention."""
    launch_ms = 0.0
    comp_ms = 0.0
    useful_f = 0.0
    exec_f = 0.0
    buckets_used = set()
    active_tok_sum = 0
    padded_tok_sum = 0

    for b in batches:
        t_act = b.total_active_tokens
        t_pad = _pow2_ceil(t_act)
        buckets_used.add(t_pad)
        active_tok_sum += t_act
        padded_tok_sum += t_pad

        l_ms, lf = linear_step_ms(hw, t_pad)
        a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
        launch_ms += hw.graph_launch_ms
        comp_ms += l_ms + a_ms
        useful_f += _useful_step_flops(hw, b)
        exec_f += lf + af

    n_graphs = len(buckets_used)
    hbm_gb = hw.graph_shared_pool_base_gb + (n_graphs * hw.graph_meta_mb_per_graph) / 1024.0
    total_ms = launch_ms + comp_ms
    tok_pad_pct = 100.0 * (padded_tok_sum - active_tok_sum) / max(1, padded_tok_sum)
    return PolicyResult(
        policy="Static-Pow2-1D",
        trace=trace_name,
        hardware=hw.name,
        total_time_ms=total_ms,
        launch_time_ms=launch_ms,
        compute_and_pad_ms=comp_ms,
        jit_compile_ms=0.0,
        useful_flops=useful_f,
        executed_flops=exec_f,
        padding_waste_pct=tok_pad_pct,
        launch_overhead_pct=100.0 * launch_ms / total_ms,
        jit_stall_pct=0.0,
        hbm_graph_gb=hbm_gb,
        hbm_budget_gb=hw.graph_hbm_budget_gb,
        oom_violation=(hbm_gb > hw.graph_hbm_budget_gb),
        num_graphs_captured=n_graphs,
        num_recompiles=0,
        symbolic_fallback_pct=0.0,
    )


def evaluate_unguarded_shapespec_jit(
    hw: HardwareProfile, trace_name: str, batches: Sequence[ServingBatch]
) -> PolicyResult:
    """Dead End 3: Unguarded shape-specialized JIT (`torch.compile(dynamic=False)`)."""
    launch_ms = 0.0
    comp_ms = 0.0
    useful_f = 0.0
    exec_f = 0.0
    compiled_shapes = set()

    for b in batches:
        sig = (b.batch_size, b.total_active_tokens)
        if sig not in compiled_shapes:
            compiled_shapes.add(sig)
        l_ms, lf = linear_step_ms(hw, b.total_active_tokens)
        a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
        gpu_ms = l_ms + a_ms
        launch_ms += hw.graph_launch_ms * 2.0
        comp_ms += gpu_ms
        useful_f += lf + af
        exec_f += lf + af

    recompiles = len(compiled_shapes)
    jit_ms = recompiles * hw.jit_compile_sec_per_shape * 1000.0
    total_ms = launch_ms + comp_ms + jit_ms
    return PolicyResult(
        policy="Unguarded-ShapeSpec-JIT",
        trace=trace_name,
        hardware=hw.name,
        total_time_ms=total_ms,
        launch_time_ms=launch_ms,
        compute_and_pad_ms=comp_ms,
        jit_compile_ms=jit_ms,
        useful_flops=useful_f,
        executed_flops=exec_f,
        padding_waste_pct=0.0,
        launch_overhead_pct=100.0 * launch_ms / total_ms,
        jit_stall_pct=100.0 * jit_ms / total_ms,
        hbm_graph_gb=0.0,
        hbm_budget_gb=hw.graph_hbm_budget_gb,
        oom_violation=False,
        num_graphs_captured=0,
        num_recompiles=recompiles,
        symbolic_fallback_pct=0.0,
    )


def evaluate_unbounded_cudagraph_pool(
    hw: HardwareProfile, trace_name: str, batches: Sequence[ServingBatch]
) -> PolicyResult:
    """Dead End 4: Capturing an unaliased CUDA Graph for every distinct token count
    without an HBM cap -> exhausts HBM graph budget!
    """
    launch_ms = 0.0
    comp_ms = 0.0
    useful_f = 0.0
    exec_f = 0.0
    graphs = set()

    for b in batches:
        graphs.add(b.total_active_tokens)
        l_ms, lf = linear_step_ms(hw, b.total_active_tokens)
        a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
        launch_ms += hw.graph_launch_ms
        comp_ms += l_ms + a_ms
        useful_f += lf + af
        exec_f += lf + af

    n_graphs = len(graphs)
    hbm_gb = (n_graphs * hw.unaliased_graph_mb_per_graph) / 1024.0
    total_ms = launch_ms + comp_ms
    return PolicyResult(
        policy="Unbounded-CUDAGraph-Pool",
        trace=trace_name,
        hardware=hw.name,
        total_time_ms=total_ms,
        launch_time_ms=launch_ms,
        compute_and_pad_ms=comp_ms,
        jit_compile_ms=0.0,
        useful_flops=useful_f,
        executed_flops=exec_f,
        padding_waste_pct=0.0,
        launch_overhead_pct=100.0 * launch_ms / total_ms,
        jit_stall_pct=0.0,
        hbm_graph_gb=hbm_gb,
        hbm_budget_gb=hw.graph_hbm_budget_gb,
        oom_violation=(hbm_gb > hw.graph_hbm_budget_gb),
        num_graphs_captured=n_graphs,
        num_recompiles=0,
        symbolic_fallback_pct=0.0,
    )


def evaluate_symbolic_varlen_only(
    hw: HardwareProfile, trace_name: str, batches: Sequence[ServingBatch]
) -> PolicyResult:
    """Strong Baseline: Pure symbolic-shape JIT (`dynamic=True`) + ragged varlen attention."""
    launch_ms = 0.0
    comp_ms = 0.0
    useful_f = 0.0
    exec_f = 0.0

    for b in batches:
        l_ms, lf = linear_step_ms(hw, b.total_active_tokens)
        a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
        gpu_ms = l_ms + a_ms
        step_launch = max(0.0, hw.sym_launch_ms - gpu_ms * 0.25)
        launch_ms += step_launch
        comp_ms += gpu_ms
        useful_f += lf + af
        exec_f += lf + af

    jit_ms = hw.sym_jit_compile_sec * 1000.0
    total_ms = launch_ms + comp_ms + jit_ms
    return PolicyResult(
        policy="Symbolic-Varlen-Only",
        trace=trace_name,
        hardware=hw.name,
        total_time_ms=total_ms,
        launch_time_ms=launch_ms,
        compute_and_pad_ms=comp_ms,
        jit_compile_ms=jit_ms,
        useful_flops=useful_f,
        executed_flops=exec_f,
        padding_waste_pct=0.0,
        launch_overhead_pct=100.0 * launch_ms / total_ms,
        jit_stall_pct=100.0 * jit_ms / total_ms,
        hbm_graph_gb=0.0,
        hbm_budget_gb=hw.graph_hbm_budget_gb,
        oom_violation=False,
        num_graphs_captured=0,
        num_recompiles=1,
        symbolic_fallback_pct=100.0,
    )


def evaluate_symgraph_ragged_dp(
    hw: HardwareProfile,
    trace_name: str,
    batches: Sequence[ServingBatch],
    k_buckets: int = 16,
    tail_quantile: float = 0.96,
) -> PolicyResult:
    """Novel Algorithm 1: `SymGraph-RaggedDP` (Roofline-Cutoff Hybrid Ragged Varlen +
    Exact O(KN log N) D&C DP CUDA-Graph Bucket Synthesis + Shared-Pool HBM Cap).

    1. Ragged CSR-packed varlen attention -> 0% intra-batch sequence-length padding.
    2. Roofline launch-sensitive cutoff T_cutoff*: only batches with T <= T_cutoff*
       (where CPU launch overhead is not hidden by GPU compute) are eligible for
       CUDA Graph capture. Compute-bound large prefills (T > T_cutoff*) route directly
       to the 1-time compiled symbolic varlen kernel with 0% padding and 0 unhidden launch!
    3. Over the launch-sensitive head mass, synthesize exact DP-optimal buckets
       (K <= min(k_buckets, hw.max_shared_pool_graphs)) via O(K N log N) D&C DP.
    """
    t_cutoff = roofline_launch_cutoff_tokens(hw)
    all_toks = [b.total_active_tokens for b in batches]
    launch_sensitive_toks = [t for t in all_toks if t <= t_cutoff]

    buckets: List[int] = []
    if launch_sensitive_toks:
        q_cut = int(np.quantile(launch_sensitive_toks, tail_quantile))
        head_toks = [t for t in launch_sensitive_toks if t <= q_cut] or launch_sensitive_toks
        xs, ws = _histogram_from_tokens(head_toks)
        k_eff = min(k_buckets, hw.max_shared_pool_graphs, len(xs))
        _, buckets = solve_dp_buckets_dnc(xs, ws, k_eff)

    launch_ms = 0.0
    comp_ms = 0.0
    useful_f = 0.0
    exec_f = 0.0
    active_tok_sum = 0
    padded_tok_sum = 0
    sym_count = 0

    for b in batches:
        t_act = b.total_active_tokens
        bkt = _lookup_bucket(t_act, buckets) if (buckets and t_act <= t_cutoff) else None
        if bkt is not None:
            l_ms, lf = linear_step_ms(hw, bkt)
            a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
            launch_ms += hw.graph_launch_ms
            comp_ms += l_ms + a_ms
            active_tok_sum += t_act
            padded_tok_sum += bkt
        else:
            sym_count += 1
            l_ms, lf = linear_step_ms(hw, t_act)
            a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
            gpu_ms = l_ms + a_ms
            launch_ms += max(0.0, hw.sym_launch_ms - gpu_ms * 0.25)
            comp_ms += gpu_ms
            active_tok_sum += t_act
            padded_tok_sum += t_act

        useful_f += _useful_step_flops(hw, b)
        exec_f += lf + af

    n_graphs = len(buckets)
    hbm_gb = (
        hw.graph_shared_pool_base_gb + (n_graphs * hw.graph_meta_mb_per_graph) / 1024.0
        if n_graphs > 0
        else 0.0
    )
    jit_ms = hw.sym_jit_compile_sec * 1000.0 if sym_count > 0 else 0.0
    total_ms = launch_ms + comp_ms + jit_ms
    tok_pad_pct = 100.0 * (padded_tok_sum - active_tok_sum) / max(1, padded_tok_sum)

    return PolicyResult(
        policy="SymGraph-RaggedDP",
        trace=trace_name,
        hardware=hw.name,
        total_time_ms=total_ms,
        launch_time_ms=launch_ms,
        compute_and_pad_ms=comp_ms,
        jit_compile_ms=jit_ms,
        useful_flops=useful_f,
        executed_flops=exec_f,
        padding_waste_pct=tok_pad_pct,
        launch_overhead_pct=100.0 * launch_ms / total_ms,
        jit_stall_pct=100.0 * jit_ms / total_ms,
        hbm_graph_gb=hbm_gb,
        hbm_budget_gb=hw.graph_hbm_budget_gb,
        oom_violation=(hbm_gb > hw.graph_hbm_budget_gb),
        num_graphs_captured=n_graphs,
        num_recompiles=1 if sym_count > 0 else 0,
        symbolic_fallback_pct=100.0 * sym_count / max(1, len(batches)),
    )


def evaluate_guardbudget_symjit(
    hw: HardwareProfile,
    trace_name: str,
    batches: Sequence[ServingBatch],
    k_buckets: int = 16,
    recompile_budget: int = 2,
    warmup_window: int = 128,
    tail_quantile: float = 0.96,
) -> PolicyResult:
    """Novel Algorithm 2: `GuardBudget-SymJIT` (Online Bounded-Recompile Controller
    with Roofline Launch-Sensitive Cutoff & Symbolic Promotion).

    Guarantees:
      - Total recompilations <= 1 + `recompile_budget` on ANY adversarial stream.
      - Total graph HBM footprint <= `hw.graph_hbm_budget_gb` invariantly.
      - Zero offline histogram required: learns online during warmup and updates
        at most `recompile_budget` times.
    """
    t_cutoff = roofline_launch_cutoff_tokens(hw)
    k_cap = min(k_buckets, hw.max_shared_pool_graphs)
    observed_ls_toks: List[int] = []
    buckets: List[int] = []
    recompiles_used = 0
    recheck_interval = max(warmup_window, len(batches) // max(1, recompile_budget + 1))

    launch_ms = 0.0
    comp_ms = 0.0
    useful_f = 0.0
    exec_f = 0.0
    active_tok_sum = 0
    padded_tok_sum = 0
    sym_count = 0

    for idx, b in enumerate(batches):
        t_act = b.total_active_tokens
        if t_act <= t_cutoff:
            observed_ls_toks.append(t_act)

        if (idx == warmup_window - 1 or (idx > warmup_window and idx % recheck_interval == 0)) and (
            recompiles_used < recompile_budget
        ) and observed_ls_toks:
            q_cut = int(np.quantile(observed_ls_toks, tail_quantile))
            head = [t for t in observed_ls_toks if t <= q_cut] or observed_ls_toks
            xs, ws = _histogram_from_tokens(head)
            k_eff = min(k_cap, len(xs))
            _, new_buckets = solve_dp_buckets_dnc(xs, ws, k_eff)
            if new_buckets != buckets:
                buckets = new_buckets
                recompiles_used += 1

        bkt = _lookup_bucket(t_act, buckets) if (buckets and t_act <= t_cutoff) else None
        if bkt is not None:
            l_ms, lf = linear_step_ms(hw, bkt)
            a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
            launch_ms += hw.graph_launch_ms
            comp_ms += l_ms + a_ms
            active_tok_sum += t_act
            padded_tok_sum += bkt
        else:
            sym_count += 1
            l_ms, lf = linear_step_ms(hw, t_act)
            a_ms, af = attention_step_ms(hw, b.active_tokens, b.kv_lengths, padded_2d_shape=None)
            gpu_ms = l_ms + a_ms
            launch_ms += max(0.0, hw.sym_launch_ms - gpu_ms * 0.25)
            comp_ms += gpu_ms
            active_tok_sum += t_act
            padded_tok_sum += t_act

        useful_f += _useful_step_flops(hw, b)
        exec_f += lf + af

    n_graphs = len(buckets)
    hbm_gb = (
        hw.graph_shared_pool_base_gb + (n_graphs * hw.graph_meta_mb_per_graph) / 1024.0
        if n_graphs > 0
        else 0.0
    )
    jit_ms = (hw.sym_jit_compile_sec + recompiles_used * 0.35) * 1000.0
    total_ms = launch_ms + comp_ms + jit_ms
    tok_pad_pct = 100.0 * (padded_tok_sum - active_tok_sum) / max(1, padded_tok_sum)

    return PolicyResult(
        policy="GuardBudget-SymJIT",
        trace=trace_name,
        hardware=hw.name,
        total_time_ms=total_ms,
        launch_time_ms=launch_ms,
        compute_and_pad_ms=comp_ms,
        jit_compile_ms=jit_ms,
        useful_flops=useful_f,
        executed_flops=exec_f,
        padding_waste_pct=tok_pad_pct,
        launch_overhead_pct=100.0 * launch_ms / total_ms,
        jit_stall_pct=100.0 * jit_ms / total_ms,
        hbm_graph_gb=hbm_gb,
        hbm_budget_gb=hw.graph_hbm_budget_gb,
        oom_violation=(hbm_gb > hw.graph_hbm_budget_gb),
        num_graphs_captured=n_graphs,
        num_recompiles=1 + recompiles_used,
        symbolic_fallback_pct=100.0 * sym_count / max(1, len(batches)),
    )
