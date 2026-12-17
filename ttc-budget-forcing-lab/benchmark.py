"""
Calibrated Problem-Difficulty & Reasoning-Tree Benchmark + Roofline Compute/Latency Model.

Models multi-step reasoning tasks across Easy, Medium, and Hard difficulty tiers with:
  - Step-level success probabilities q_s (including mid-chain bottleneck steps on Hard tasks)
    calibrated to exact base pass@1 p_0 = prod_s q_s
  - Zipf-concentrated distractor answers (modeling systematic misconceptions on hard tasks)
  - Calibrated / noisy Process Reward Model (PRM) with exact analytical ROC-AUC and
    optional Goodhart / reward-hacking verbosity bias
  - Exact KV-cache-shared FLOP accounting and H100-SXM5 FP8 batched vs. sequential latency model
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import math
import numpy as np


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass(frozen=True)
class HardwareProfile:
    """H100-SXM5 FP8 single-GPU serving profile for a 32B dense reasoning model (e.g. s1-32B)."""
    name: str = "H100-SXM5-FP8-32B"
    params_b: float = 32.0                 # 32B parameters
    n_layers: int = 64
    d_model: int = 5120
    n_kv_heads: int = 8                    # GQA-8
    head_dim: int = 128
    bytes_per_weight: float = 1.0          # FP8 weights
    bytes_per_kv: float = 1.0              # FP8 KV cache
    peak_tflops: float = 1979.0            # H100 SXM5 FP8 dense TFLOP/s
    achievable_mfu: float = 0.60
    hbm_bw_tb_s: float = 3.35              # 3.35 TB/s HBM3
    prm_params_b: float = 7.0              # 7B Process Reward Model (e.g., Qwen2.5-Math-PRM-7B)

    @property
    def effective_tflops(self) -> float:
        return self.peak_tflops * self.achievable_mfu

    @property
    def weight_bytes(self) -> float:
        return self.params_b * 1e9 * self.bytes_per_weight

    @property
    def kv_bytes_per_token(self) -> float:
        # 2 (K, V) * n_layers * n_kv_heads * head_dim * bytes_per_kv
        return 2.0 * self.n_layers * self.n_kv_heads * self.head_dim * self.bytes_per_kv

    @property
    def batch_ridge_point(self) -> float:
        """Token batch size where decode transitions from HBM-bandwidth-bound to compute-bound."""
        flops_per_tok = 2.0 * self.params_b * 1e9
        t_hbm_weights = self.weight_bytes / (self.hbm_bw_tb_s * 1e12)
        t_compute_per_tok = flops_per_tok / (self.effective_tflops * 1e12)
        return t_hbm_weights / t_compute_per_tok

    def prefill_flops(self, n_tokens: int, ctx_offset: int = 0) -> float:
        """Total FLOPs to prefill n_tokens given ctx_offset cached prefix tokens."""
        dense_flops = 2.0 * self.params_b * 1e9 * n_tokens
        avg_ctx = ctx_offset + 0.5 * (n_tokens + 1)
        attn_flops = 4.0 * self.n_layers * self.d_model * n_tokens * avg_ctx
        return dense_flops + attn_flops

    def decode_step_flops(self, batch_size: int, avg_ctx_len: float) -> float:
        """Total FLOPs for one parallel decode step across batch_size active sequences."""
        dense_flops = 2.0 * self.params_b * 1e9 * batch_size
        attn_flops = 4.0 * self.n_layers * self.d_model * batch_size * avg_ctx_len
        return dense_flops + attn_flops

    def decode_step_latency_s(
        self,
        batch_size: int,
        avg_ctx_len: float,
        shared_prefix_len: float = 0.0,
    ) -> float:
        """
        Roofline wall-clock latency (seconds) for 1 decode step of `batch_size` parallel sequences.
        Accounts for KV-cache prefix sharing (PagedAttention/CascadeAttention).
        """
        flops = self.decode_step_flops(batch_size, avg_ctx_len)
        t_compute = flops / (self.effective_tflops * 1e12)

        unique_ctx = max(0.0, avg_ctx_len - shared_prefix_len)
        kv_read_bytes = (shared_prefix_len + batch_size * unique_ctx) * self.kv_bytes_per_token
        total_bytes = self.weight_bytes + kv_read_bytes
        t_mem = total_bytes / (self.hbm_bw_tb_s * 1e12)
        return max(t_compute, t_mem)

    def prm_step_flops(self, n_candidates: int, step_tokens: int, avg_ctx_len: float) -> float:
        """FLOPs for scoring n_candidates steps of length step_tokens with the 7B PRM."""
        dense = 2.0 * self.prm_params_b * 1e9 * n_candidates * step_tokens
        attn = 4.0 * 28 * 3584 * n_candidates * step_tokens * avg_ctx_len
        return dense + attn

    def prm_step_latency_s(self, n_candidates: int, step_tokens: int, avg_ctx_len: float) -> float:
        """Roofline latency (seconds) for batched PRM scoring of n_candidates steps."""
        flops = self.prm_step_flops(n_candidates, step_tokens, avg_ctx_len)
        t_compute = flops / (self.effective_tflops * 1e12)
        prm_weights = self.prm_params_b * 1e9 * self.bytes_per_weight
        t_mem = prm_weights / (self.hbm_bw_tb_s * 1e12)
        return max(t_compute, t_mem)


@dataclass(frozen=True)
class DifficultyTier:
    """Calibrated specification of a reasoning difficulty tier."""
    name: str
    target_p0: float                 # Exact base pass@1 without revision: prod(step_probs) == target_p0
    n_steps: int = 6                 # Reasoning steps per chain
    step_tokens: int = 96            # Tokens per reasoning step (576 tokens base chain)
    prompt_tokens: int = 256         # Shared prompt prefix
    n_distractors: int = 6           # Number of distinct wrong answer attractors
    distractor_zipf_s: float = 1.15  # Concentration of wrong answers (higher = stronger misconception)
    accidental_recovery: float = 0.005
    step_weights: Tuple[float, ...] | None = None  # Relative step error weights (for bottleneck steps)
    # s1 Budget Forcing revision parameters
    rev_tokens: int = 192            # Tokens generated per forced "Wait" revision round
    alpha_fix_0: float = 0.25        # Round-1 self-correction probability (wrong -> right)
    gamma_fix: float = 0.65          # Geometric decay of self-correction per extra forced round
    beta_doubt_0: float = 0.04       # Round-1 overthinking/self-doubt flip probability (right -> wrong)
    kappa_doubt: float = 0.45        # Linear growth of self-doubt per extra forced round

    @property
    def step_success_probs(self) -> np.ndarray:
        """
        Exact per-step success probabilities q_1..q_S such that prod_{s=1}^S q_s == target_p0.
        Uses log-space weighting so bottleneck steps (higher weight) carry larger failure mass.
        """
        if self.step_weights is None:
            q = self.target_p0 ** (1.0 / self.n_steps)
            return np.full(self.n_steps, q, dtype=np.float64)
        w = np.asarray(self.step_weights, dtype=np.float64)
        assert len(w) == self.n_steps
        w = w / np.sum(w)
        # q_s = target_p0 ** w_s  =>  prod_s q_s = target_p0 ** (sum w_s) = target_p0
        return self.target_p0 ** w

    @property
    def distractor_probs(self) -> np.ndarray:
        """Normalized Zipf probability distribution over wrong answer IDs 1..K."""
        ranks = np.arange(1, self.n_distractors + 1, dtype=np.float64)
        w = 1.0 / (ranks ** self.distractor_zipf_s)
        return w / w.sum()

    @property
    def max_distractor_prob(self) -> float:
        """Single-sample probability of the most common wrong answer."""
        return (1.0 - self.target_p0) * float(self.distractor_probs[0])

    def s1_alpha(self, round_idx: int) -> float:
        """Self-correction probability (0 -> 1) at forced revision round r >= 1."""
        return min(0.95, self.alpha_fix_0 * (self.gamma_fix ** (round_idx - 1)))

    def s1_beta(self, round_idx: int) -> float:
        """Overthinking / self-doubt regression probability (1 -> 0) at forced revision round r >= 1."""
        return min(0.85, self.beta_doubt_0 * (1.0 + self.kappa_doubt * (round_idx - 1)))


@dataclass(frozen=True)
class PRMConfig:
    """Process Reward Model signal, calibration noise, and reward-hacking parameters."""
    mu_signal: float = 1.0           # True step logit separation (+mu valid, -mu error)
    sigma_prm: float = 1.15          # Observation noise std; AUC = Phi(sqrt(2)*mu / sigma) ~ 0.8906
    hack_bias: float = 0.0           # Spurious reward-hacking bias on confident wrong steps
    hack_prob: float = 0.30          # Fraction of wrong steps exhibiting reward-hackable style
    aggregation: str = "min"         # "min" (weakest-link), "mean", or "last"
    temperature: float = 1.0         # Weighting temperature for PRM-weighted voting

    @property
    def analytical_step_auc(self) -> float:
        """Exact ROC-AUC separating a valid step (+mu) from an error step (-mu) when hack_bias=0."""
        if self.sigma_prm <= 0.0:
            return 1.0
        return normal_cdf(math.sqrt(2.0) * self.mu_signal / self.sigma_prm)

    def score_step(self, is_valid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Vectorized PRM step scoring returning logits for boolean array is_valid."""
        n = is_valid.shape[0]
        mean = np.where(is_valid, self.mu_signal, -self.mu_signal)
        if self.hack_bias != 0.0:
            hacked = (~is_valid) & (rng.random(n) < self.hack_prob)
            mean = mean + np.where(hacked, self.hack_bias, 0.0)
        noise = rng.normal(0.0, self.sigma_prm, size=n)
        return mean + noise

    def aggregate_scores(self, step_scores: np.ndarray) -> np.ndarray:
        """Aggregate (N, S) step logits into (N,) trajectory score."""
        if self.aggregation == "min":
            return np.min(step_scores, axis=1)
        elif self.aggregation == "mean":
            return np.mean(step_scores, axis=1)
        elif self.aggregation == "last":
            return step_scores[:, -1]
        raise ValueError(f"Unknown aggregation: {self.aggregation}")


# Standard calibrated benchmark suite (Easy / Medium / Hard)
DEFAULT_TIERS: Dict[str, DifficultyTier] = {
    "easy": DifficultyTier(
        name="easy",
        target_p0=0.85,
        n_steps=6,
        step_tokens=96,
        prompt_tokens=256,
        n_distractors=6,
        distractor_zipf_s=1.0,
        alpha_fix_0=0.22,
        gamma_fix=0.60,
        beta_doubt_0=0.055,
        kappa_doubt=0.55,
    ),
    "medium": DifficultyTier(
        name="medium",
        target_p0=0.40,
        n_steps=6,
        step_tokens=96,
        prompt_tokens=256,
        n_distractors=6,
        distractor_zipf_s=1.15,
        step_weights=(0.8, 1.0, 1.4, 1.4, 0.8, 0.6),  # Moderate mid-chain reasoning core
        alpha_fix_0=0.28,
        gamma_fix=0.62,
        beta_doubt_0=0.045,
        kappa_doubt=0.50,
    ),
    "hard": DifficultyTier(
        name="hard",
        target_p0=0.08,
        n_steps=6,
        step_tokens=96,
        prompt_tokens=256,
        n_distractors=5,
        distractor_zipf_s=1.45,  # Dominant distractor p_d1 ~ 0.42 >> p_0 = 0.08
        step_weights=(0.5, 0.8, 2.2, 2.0, 0.4, 0.3),  # Sharp mid-chain insight bottleneck (q_3 ~ 0.41)
        alpha_fix_0=0.14,
        gamma_fix=0.68,
        beta_doubt_0=0.040,
        kappa_doubt=0.55,
    ),
}

# Realistic mixed production workload distribution (50% Easy, 30% Medium, 20% Hard)
MIXED_WORKLOAD_WEIGHTS: Dict[str, float] = {
    "easy": 0.50,
    "medium": 0.30,
    "hard": 0.20,
}

# Calibrated 7B PRM (~0.891 step AUC) vs. Uncalibrated/Noisy Reward-Hacking PRM (~0.722 AUC + Goodhart bias)
CALIBRATED_PRM = PRMConfig(mu_signal=1.0, sigma_prm=1.15, hack_bias=0.0, aggregation="min", temperature=1.0)
NOISY_HACKING_PRM = PRMConfig(mu_signal=1.0, sigma_prm=2.40, hack_bias=2.8, hack_prob=0.35, aggregation="min", temperature=1.0)
DEFAULT_HW = HardwareProfile()


def compute_parallel_decode_cost(
    hw: HardwareProfile,
    prompt_tokens: int,
    n_chains: int,
    n_steps: int,
    step_tokens: int,
    shared_prefix_tokens: int = 0,
    prm_scored_steps: int = 0,
    prm_candidates_per_step: int = 0,
) -> Tuple[float, float]:
    """
    Compute exact (total_tflops, wall_latency_s) for generating n_chains in parallel
    for n_steps * step_tokens each, with prompt prefix shared once.
    """
    prefill_f = hw.prefill_flops(prompt_tokens, ctx_offset=0)
    prefill_lat = max(
        prefill_f / (hw.effective_tflops * 1e12),
        hw.weight_bytes / (hw.hbm_bw_tb_s * 1e12),
    )

    decode_f = 0.0
    decode_lat = 0.0
    shared_ctx = prompt_tokens + shared_prefix_tokens
    for s in range(n_steps):
        avg_ctx = prompt_tokens + s * step_tokens + 0.5 * (step_tokens + 1)
        decode_f += step_tokens * hw.decode_step_flops(n_chains, avg_ctx)
        decode_lat += step_tokens * hw.decode_step_latency_s(
            n_chains, avg_ctx, shared_prefix_len=min(shared_ctx, avg_ctx)
        )

    prm_f = 0.0
    prm_lat = 0.0
    if prm_scored_steps > 0 and prm_candidates_per_step > 0:
        for s in range(prm_scored_steps):
            avg_ctx = prompt_tokens + (s + 1) * step_tokens
            prm_f += hw.prm_step_flops(prm_candidates_per_step, step_tokens, avg_ctx)
            prm_lat += hw.prm_step_latency_s(prm_candidates_per_step, step_tokens, avg_ctx)

    return (prefill_f + decode_f + prm_f) / 1e12, (prefill_lat + decode_lat + prm_lat)


def compute_beam_search_cost(
    hw: HardwareProfile,
    prompt_tokens: int,
    beam_width: int,
    branch_factor: int,
    n_steps: int,
    step_tokens: int,
) -> Tuple[float, float, float]:
    """
    Exact (total_tflops, wall_latency_s, kv_savings_ratio) for KV-cache-shared PRM Beam Search.
    """
    n_active = beam_width * branch_factor
    prefill_f = hw.prefill_flops(prompt_tokens, ctx_offset=0)
    prefill_lat = max(
        prefill_f / (hw.effective_tflops * 1e12),
        hw.weight_bytes / (hw.hbm_bw_tb_s * 1e12),
    )

    decode_f = 0.0
    decode_lat = 0.0
    prm_f = 0.0
    prm_lat = 0.0

    kv_shared_tokens = prompt_tokens + (n_steps - 1) * beam_width * step_tokens + n_active * step_tokens
    kv_unshared_tokens = prompt_tokens + n_active * n_steps * step_tokens
    kv_savings_ratio = kv_unshared_tokens / kv_shared_tokens

    for s in range(n_steps):
        avg_ctx = prompt_tokens + s * step_tokens + 0.5 * (step_tokens + 1)
        decode_f += step_tokens * hw.decode_step_flops(n_active, avg_ctx)

        flops_tok = hw.decode_step_flops(n_active, avg_ctx)
        t_comp = flops_tok / (hw.effective_tflops * 1e12)
        kv_toks_read = (
            prompt_tokens
            + beam_width * s * step_tokens
            + n_active * 0.5 * (step_tokens + 1)
        )
        t_mem = (hw.weight_bytes + kv_toks_read * hw.kv_bytes_per_token) / (hw.hbm_bw_tb_s * 1e12)
        decode_lat += step_tokens * max(t_comp, t_mem)

        prm_ctx = prompt_tokens + (s + 1) * step_tokens
        prm_f += hw.prm_step_flops(n_active, step_tokens, prm_ctx)
        prm_lat += hw.prm_step_latency_s(n_active, step_tokens, prm_ctx)

    return (prefill_f + decode_f + prm_f) / 1e12, (prefill_lat + decode_lat + prm_lat), kv_savings_ratio


def compute_s1_sequential_cost(
    hw: HardwareProfile,
    prompt_tokens: int,
    base_tokens: int,
    n_revisions: int,
    rev_tokens: int,
) -> Tuple[float, float]:
    """
    Exact (total_tflops, wall_latency_s) for strictly sequential s1 Budget Forcing (batch_size=1).
    """
    prefill_f = hw.prefill_flops(prompt_tokens, ctx_offset=0)
    prefill_lat = max(
        prefill_f / (hw.effective_tflops * 1e12),
        hw.weight_bytes / (hw.hbm_bw_tb_s * 1e12),
    )

    total_seq_tokens = base_tokens + n_revisions * rev_tokens
    decode_f = 0.0
    decode_lat = 0.0
    chunk = 64
    pos = 0
    while pos < total_seq_tokens:
        c = min(chunk, total_seq_tokens - pos)
        avg_ctx = prompt_tokens + pos + 0.5 * (c + 1)
        decode_f += c * hw.decode_step_flops(1, avg_ctx)
        decode_lat += c * hw.decode_step_latency_s(1, avg_ctx, shared_prefix_len=0.0)
        pos += c

    return (prefill_f + decode_f) / 1e12, (prefill_lat + decode_lat)
