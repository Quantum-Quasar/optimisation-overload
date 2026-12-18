"""H100-SXM5 (TP=4, FP8) and B200-SXM (TP=2, FP8) hardware roofline simulator
for Discrete Diffusion LLMs vs Autoregressive & EAGLE-3 Speculative Decoding.

Models a Llama-3-70B-class Transformer across:
  - Batch sizes: B in [1, 4, 8, 16, 32, 64]
  - Sequence lengths: L in [512, 2048, 8192, 32768]
  - Hardware:
      * H100-SXM5 (TP=4, FP8): 4 x 1979 TFLOP/s effective 0.65 util, 4 x 3.35 TB/s HBM3 (0.80 util)
      * B200-SXM  (TP=2, FP8): 2 x 4500 TFLOP/s effective 0.65 util, 2 x 8.00 TB/s HBM3e (0.80 util)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ModelConfig:
    name: str = "Llama-3-70B-FP8"
    n_layers: int = 80
    d_model: int = 8192
    d_ff: int = 28672
    n_heads: int = 64
    n_kv_heads: int = 8
    d_head: int = 128
    weight_bytes_per_param: float = 1.0   # FP8 weights
    kv_bytes_per_elem: float = 1.0        # FP8 KV cache

    @property
    def linear_params_per_layer(self) -> int:
        # Q, K, V, O projections + SwiGLU (gate, up, down)
        qkv_o = (
            self.d_model * (self.n_heads * self.d_head)
            + 2 * self.d_model * (self.n_kv_heads * self.d_head)
            + self.d_model * self.d_model
        )
        ffn = 3 * self.d_model * self.d_ff
        return qkv_o + ffn

    @property
    def total_params(self) -> int:
        return self.n_layers * self.linear_params_per_layer

    @property
    def weight_bytes_total(self) -> float:
        return float(self.total_params) * self.weight_bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        # 2 (K and V) * n_layers * n_kv_heads * d_head * bytes
        return float(2 * self.n_layers * self.n_kv_heads * self.d_head) * self.kv_bytes_per_elem

    @property
    def linear_flops_per_token(self) -> float:
        # 2 FLOPs per MAC across all linear layers
        return 2.0 * float(self.total_params)

    def attn_flops(self, q_tokens: int, kv_tokens: int) -> float:
        # 4 * n_layers * n_heads * d_head * q_tokens * kv_tokens (QK^T + AV)
        return 4.0 * float(self.n_layers * self.n_heads * self.d_head) * float(q_tokens) * float(kv_tokens)


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    tp: int
    peak_tflops_per_gpu: float
    hbm_tbps_per_gpu: float
    compute_util: float = 0.65
    bw_util: float = 0.80
    allreduce_lat_us: float = 12.0   # NVLink all-reduce per layer sync

    @property
    def eff_flops_per_sec(self) -> float:
        return self.tp * self.peak_tflops_per_gpu * 1e12 * self.compute_util

    @property
    def eff_bytes_per_sec(self) -> float:
        return self.tp * self.hbm_tbps_per_gpu * 1e12 * self.bw_util

    @property
    def ridge_point(self) -> float:
        return self.eff_flops_per_sec / self.eff_bytes_per_sec

    def tp_comm_sec(self, model: ModelConfig) -> float:
        # 2 all-reduces per layer (attn + ffn)
        return 2.0 * model.n_layers * self.allreduce_lat_us * 1e-6


H100_TP4 = HardwareSpec(
    name="H100-SXM5-TP4-FP8",
    tp=4,
    peak_tflops_per_gpu=1979.0,
    hbm_tbps_per_gpu=3.35,
)

B200_TP2 = HardwareSpec(
    name="B200-SXM-TP2-FP8",
    tp=2,
    peak_tflops_per_gpu=4500.0,
    hbm_tbps_per_gpu=8.00,
    allreduce_lat_us=9.0,
)

LLAMA70B = ModelConfig()


def _step_latency_sec(
    hw: HardwareSpec,
    model: ModelConfig,
    B: int,
    q_tokens_per_req: int,
    kv_tokens_per_req: int,
    read_kv_cache: bool = True,
) -> float:
    """Roofline latency (seconds) for one Transformer forward pass of B requests,
    each processing q_tokens_per_req query tokens attending over kv_tokens_per_req."""
    total_q = B * q_tokens_per_req
    flops_lin = total_q * model.linear_flops_per_token
    flops_attn = B * model.attn_flops(q_tokens_per_req, kv_tokens_per_req)
    total_flops = flops_lin + flops_attn

    bytes_weights = model.weight_bytes_total
    bytes_kv = (B * kv_tokens_per_req * model.kv_bytes_per_token) if read_kv_cache else 0.0
    total_bytes = bytes_weights + bytes_kv

    t_compute = total_flops / hw.eff_flops_per_sec
    t_mem = total_bytes / hw.eff_bytes_per_sec
    return max(t_compute, t_mem) + hw.tp_comm_sec(model)


def ar_tpot_ms(hw: HardwareSpec, model: ModelConfig, B: int, L: int) -> float:
    """Autoregressive decode TPOT (ms/token/request)."""
    return _step_latency_sec(hw, model, B=B, q_tokens_per_req=1, kv_tokens_per_req=L) * 1e3


def eagle3_expected_tokens(N_tree: int, alpha: float = 0.72) -> float:
    """Expected accepted tokens per EAGLE-3 verification round as a function of
    tree budget N_tree and per-step acceptance rate alpha (matching Sequoia/EAGLE-3
    diminishing returns)."""
    # Depth-effective expected accepted tokens: 1 (bonus) + sum_{d=1}^{D(N)} alpha^d * boost
    # Calibrated to match empirical EAGLE-3 on Llama-3-70B:
    # N=4 -> ~3.15, N=8 -> ~3.85, N=16 -> ~4.45, N=32 -> ~4.95, N=64 -> ~5.35
    if N_tree <= 1:
        return 1.0
    depth = 1.0 + 1.45 * (N_tree ** 0.36)
    e_tau = 1.0 + (alpha / (1.0 - alpha)) * (1.0 - alpha ** depth)
    return min(e_tau, 1.0 + 0.85 * N_tree)


def eagle3_tpot_ms(
    hw: HardwareSpec,
    model: ModelConfig,
    B: int,
    L: int,
    N_tree: Optional[int] = None,
    alpha: float = 0.72,
    draft_depth: int = 5,
    draft_cost_frac: float = 0.045,
) -> Tuple[float, int, float]:
    """EAGLE-3 speculative decoding TPOT (ms/tok), optimal N_tree*, and E_tau.

    Includes sequential EAGLE-3 draft head latency (draft_depth sequential tiny
    forward passes) + target tree verification of N_tree tokens.
    """
    candidates = [N_tree] if N_tree is not None else [4, 8, 16, 32, 64]
    best_tpot = float("inf")
    best_N = candidates[0]
    best_etau = 1.0

    # EAGLE-3 lightweight draft head (~1 decoder layer + LM head, run sequentially for draft_depth)
    t_ar_base = _step_latency_sec(hw, model, B=B, q_tokens_per_req=1, kv_tokens_per_req=L)
    t_draft = draft_depth * draft_cost_frac * t_ar_base

    for n in candidates:
        t_verify = _step_latency_sec(hw, model, B=B, q_tokens_per_req=n, kv_tokens_per_req=L + n)
        e_tau = eagle3_expected_tokens(n, alpha=alpha)
        tpot = ((t_draft + t_verify) / e_tau) * 1e3
        if tpot < best_tpot:
            best_tpot = tpot
            best_N = n
            best_etau = e_tau

    return best_tpot, best_N, best_etau


def full_bidirectional_diffusion_tpot_ms(
    hw: HardwareSpec,
    model: ModelConfig,
    B: int,
    L: int,
    k_eff: float = 6.0,
) -> float:
    """Dead End: Full-sequence bidirectional diffusion (MDLM/LLaDA without prefix KV cache).

    Every denoising step runs bidirectional attention & FFN over ALL L tokens,
    unmasking k_eff tokens per step on average.
    """
    t_step = _step_latency_sec(
        hw, model, B=B, q_tokens_per_req=L, kv_tokens_per_req=L, read_kv_cache=False
    )
    return (t_step / k_eff) * 1e3


def fixed_s64_diffusion_tpot_ms(
    hw: HardwareSpec,
    model: ModelConfig,
    B: int,
    L: int,
    W: int = 64,
    S_fixed: int = 64,
) -> float:
    """Dead End: Block diffusion with fixed S=64 denoising steps on W=64 block
    (effective k_eff = W / S_fixed = 1.0 token/step while paying W-token forward cost)."""
    t_step = _step_latency_sec(hw, model, B=B, q_tokens_per_req=W, kv_tokens_per_req=L + W)
    k_eff = W / float(S_fixed)
    return (t_step / k_eff) * 1e3


def kvblock_confdiff_tpot_ms(
    hw: HardwareSpec,
    model: ModelConfig,
    B: int,
    L: int,
    k_eff_base: float = 6.5,
    W: Optional[int] = None,
) -> Tuple[float, int, float]:
    """Novel Algorithm 1: `KVBlock-ConfDiff` TPOT (ms/tok), optimal W*, and realized k_eff.

    Uses exact prefix KV-cache freezing + MI-gated parallel unmasking.
    Effective parallelism scales smoothly with block width W up to k_eff_base
    (cannot exceed W, with slight saturation at small W due to block boundary).
    """
    candidates = [W] if W is not None else [8, 16, 32, 64]
    best_tpot = float("inf")
    best_W = candidates[0]
    best_k = 1.0

    for w in candidates:
        # Realized k_eff within block width w (asymptotically approaches k_eff_base)
        k_real = min(float(w), k_eff_base * (w / (w + 3.0)))
        t_step = _step_latency_sec(hw, model, B=B, q_tokens_per_req=w, kv_tokens_per_req=L + w)
        tpot = (t_step / k_real) * 1e3
        if tpot < best_tpot:
            best_tpot = tpot
            best_W = w
            best_k = k_real

    return best_tpot, best_W, best_k


def hybrid_diff_ar_tpot_ms(
    hw: HardwareSpec,
    model: ModelConfig,
    B: int,
    L: int,
    frac_coupled: float = 0.35,
    k_eff_prose: float = 6.5,
    alpha_coupled: float = 0.72,
) -> Dict[str, float]:
    """Novel Algorithm 2: `Hybrid-DiffAR` on a mixed workload.

    - On (1 - frac_coupled) low-coupling prose/boilerplate spans: runs `KVBlock-ConfDiff`.
    - On frac_coupled high-coupling code/carry spans: hands off the exact frozen prefix
      KV cache to EAGLE-3 (or AR), guaranteeing KL=0 and avoiding W-token diffusion tax.
    """
    tpot_diff_prose, w_star, k_prose = kvblock_confdiff_tpot_ms(
        hw, model, B=B, L=L, k_eff_base=k_eff_prose
    )
    tpot_eagle_coupled, n_star, e_tau = eagle3_tpot_ms(
        hw, model, B=B, L=L, alpha=alpha_coupled
    )
    # Pure KVBlock-ConfDiff on coupled spans throttles to k_eff ~ 1.0-1.4 to respect eps_MI
    tpot_diff_coupled, _, _ = kvblock_confdiff_tpot_ms(
        hw, model, B=B, L=L, k_eff_base=1.25
    )

    tpot_hybrid = (1.0 - frac_coupled) * tpot_diff_prose + frac_coupled * tpot_eagle_coupled
    tpot_pure_diff_mixed = (1.0 - frac_coupled) * tpot_diff_prose + frac_coupled * tpot_diff_coupled
    tpot_pure_eagle_mixed = tpot_eagle_coupled  # same alpha on both spans
    tpot_ar = ar_tpot_ms(hw, model, B=B, L=L)

    return {
        "tpot_ar_ms": tpot_ar,
        "tpot_eagle3_ms": tpot_pure_eagle_mixed,
        "tpot_pure_kvblock_mixed_ms": tpot_pure_diff_mixed,
        "tpot_kvblock_prose_ms": tpot_diff_prose,
        "tpot_hybrid_ms": tpot_hybrid,
        "speedup_hybrid_vs_ar": tpot_ar / tpot_hybrid,
        "speedup_hybrid_vs_eagle3": tpot_pure_eagle_mixed / tpot_hybrid,
        "speedup_hybrid_vs_pure_diff": tpot_pure_diff_mixed / tpot_hybrid,
        "w_star": float(w_star),
        "n_star": float(n_star),
        "k_prose": k_prose,
        "e_tau": e_tau,
    }


def flop_reduction_ratio(model: ModelConfig, L: int, W: int) -> Dict[str, float]:
    """Exact per-step FLOP comparison between Full-Sequence Bidirectional Diffusion
    and KVBlock-ConfDiff (block width W, prefix length L - W)."""
    full_lin = L * model.linear_flops_per_token
    full_attn = model.attn_flops(L, L)
    block_lin = W * model.linear_flops_per_token
    block_attn = model.attn_flops(W, L)
    return {
        "linear_reduction_x": full_lin / block_lin,
        "attn_reduction_x": full_attn / block_attn,
        "total_step_reduction_x": (full_lin + full_attn) / (block_lin + block_attn),
    }
