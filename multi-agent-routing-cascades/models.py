"""Model tier specifications, latency distributions, and heterogeneous workload generator
for multi-agent routing, cascades, conformal deferral, and MoA ensembles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm


@dataclass(frozen=True)
class ModelTier:
    """Pricing, latency, and accuracy profile for an LLM serving tier."""

    name: str
    params_b: float
    input_cost_per_1m: float   # USD per 1M input tokens
    output_cost_per_1m: float  # USD per 1M output tokens
    ttft_ms: float             # Median time-to-first-token (ms)
    tpot_ms: float             # Median time-per-output-token (ms)
    latency_sigma: float       # Log-normal tail jitter sigma (for p95/p99 modeling)
    tier_accuracy: Tuple[float, float, float, float]  # (Easy, Medium, Hard, OOD)

    def query_cost(self, input_tokens: float, output_tokens: float) -> float:
        """Exact USD cost for a single query."""
        return (
            input_tokens * self.input_cost_per_1m
            + output_tokens * self.output_cost_per_1m
        ) / 1e6

    def median_latency_ms(self, input_tokens: float, output_tokens: float) -> float:
        """Median end-to-end latency in ms (TTFT scales mildly with prompt length)."""
        prefill_scale = 1.0 + 0.00025 * max(0.0, input_tokens - 256.0)
        return self.ttft_ms * prefill_scale + output_tokens * self.tpot_ms

    def sample_latency_ms(
        self,
        rng: np.random.Generator,
        n: int,
        input_tokens: np.ndarray | float,
        output_tokens: np.ndarray | float,
    ) -> np.ndarray:
        """Sample realistic right-skewed serving latencies (log-normal jitter)."""
        prefill_scale = 1.0 + 0.00025 * np.maximum(0.0, np.asarray(input_tokens) - 256.0)
        base_ttft = self.ttft_ms * prefill_scale
        base_decode = np.asarray(output_tokens) * self.tpot_ms
        # Right-skewed queueing/batching jitter on TTFT and decode
        ttft_jitter = rng.lognormal(mean=0.0, sigma=self.latency_sigma, size=n)
        decode_jitter = rng.lognormal(mean=0.0, sigma=0.5 * self.latency_sigma, size=n)
        return base_ttft * ttft_jitter + base_decode * decode_jitter


# Standard 3-tier catalog matching realistic 2026 serving economics
TIER_NAMES = ("Easy", "Medium", "Hard", "Adversarial-OOD")

MODEL_SMALL_8B = ModelTier(
    name="small_8b",
    params_b=8.0,
    input_cost_per_1m=0.10,
    output_cost_per_1m=0.10,
    ttft_ms=45.0,
    tpot_ms=7.0,        # ~143 tok/s
    latency_sigma=0.28,
    tier_accuracy=(0.93, 0.64, 0.22, 0.14),
)

MODEL_MID_70B = ModelTier(
    name="mid_70b",
    params_b=70.0,
    input_cost_per_1m=0.80,
    output_cost_per_1m=0.80,
    ttft_ms=140.0,
    tpot_ms=15.0,       # ~67 tok/s
    latency_sigma=0.32,
    tier_accuracy=(0.97, 0.87, 0.56, 0.44),
)

MODEL_FRONTIER_400B = ModelTier(
    name="frontier_400b",
    params_b=400.0,
    input_cost_per_1m=10.00,
    output_cost_per_1m=10.00,
    ttft_ms=420.0,
    tpot_ms=30.0,       # ~33 tok/s
    latency_sigma=0.36,
    tier_accuracy=(0.99, 0.95, 0.85, 0.78),
)

# Extra intermediate tiers for testing >3-tier multi-hop cascades (4-tier and 5-tier)
MODEL_TINY_3B = ModelTier(
    name="tiny_3b",
    params_b=3.0,
    input_cost_per_1m=0.04,
    output_cost_per_1m=0.04,
    ttft_ms=30.0,
    tpot_ms=4.5,        # ~222 tok/s
    latency_sigma=0.25,
    tier_accuracy=(0.86, 0.46, 0.12, 0.08),
)

MODEL_UPPER_MID_120B = ModelTier(
    name="upper_mid_120b",
    params_b=120.0,
    input_cost_per_1m=2.40,
    output_cost_per_1m=2.40,
    ttft_ms=220.0,
    tpot_ms=21.0,       # ~48 tok/s
    latency_sigma=0.34,
    tier_accuracy=(0.98, 0.91, 0.71, 0.61),
)

STANDARD_3_TIERS: Tuple[ModelTier, ModelTier, ModelTier] = (
    MODEL_SMALL_8B,
    MODEL_MID_70B,
    MODEL_FRONTIER_400B,
)

EXTENDED_5_TIERS: Tuple[ModelTier, ...] = (
    MODEL_TINY_3B,
    MODEL_SMALL_8B,
    MODEL_MID_70B,
    MODEL_UPPER_MID_120B,
    MODEL_FRONTIER_400B,
)


@dataclass(frozen=True)
class RouterProfile:
    """Cost and latency overhead of a pre-generation router."""

    name: str
    fixed_cost_usd: float         # Fixed compute cost per routed query (e.g. embedding/MF)
    input_cost_per_1m: float      # Token-proportional cost (0 for tiny classifier, >0 for LLM router)
    output_cost_per_1m: float
    rubric_input_tokens: float    # Extra system prompt tokens for LLM-as-a-router
    router_output_tokens: float   # Tokens emitted by LLM router (e.g. JSON classification)
    ttft_ms: float
    tpot_ms: float
    latency_sigma: float

    def query_cost(self, prompt_tokens: np.ndarray | float) -> np.ndarray:
        in_toks = np.asarray(prompt_tokens, dtype=float) + self.rubric_input_tokens
        return (
            self.fixed_cost_usd
            + (in_toks * self.input_cost_per_1m + self.router_output_tokens * self.output_cost_per_1m) / 1e6
        )

    def sample_latency_ms(
        self,
        rng: np.random.Generator,
        n: int,
        prompt_tokens: np.ndarray | float,
    ) -> np.ndarray:
        in_toks = np.asarray(prompt_tokens, dtype=float) + self.rubric_input_tokens
        prefill_scale = 1.0 + 0.00025 * np.maximum(0.0, in_toks - 256.0)
        base = self.ttft_ms * prefill_scale + self.router_output_tokens * self.tpot_ms
        return base * rng.lognormal(mean=0.0, sigma=self.latency_sigma, size=n)


# RouteLLM-style Matrix Factorization / DeBERTa-small classifier (~6ms, negligible cost)
LIGHTWEIGHT_MF_ROUTER = RouterProfile(
    name="lightweight_mf_router",
    fixed_cost_usd=2.0e-6,        # $0.002 per 1K queries
    input_cost_per_1m=0.0,
    output_cost_per_1m=0.0,
    rubric_input_tokens=0.0,
    router_output_tokens=0.0,
    ttft_ms=6.0,
    tpot_ms=0.0,
    latency_sigma=0.15,
)

# Dead-end Heavyweight 70B LLM-as-a-router (prompt + 250-tok rubric -> 35-tok JSON decision)
HEAVY_LLM_ROUTER_70B = RouterProfile(
    name="heavy_llm_router_70b",
    fixed_cost_usd=0.0,
    input_cost_per_1m=0.80,
    output_cost_per_1m=0.80,
    rubric_input_tokens=250.0,
    router_output_tokens=35.0,
    ttft_ms=140.0,
    tpot_ms=15.0,
    latency_sigma=0.32,
)


@dataclass
class WorkloadDataset:
    """Deterministic multi-tier evaluation dataset with pre-gen & post-gen signals."""

    n_queries: int
    tiers: np.ndarray                   # int in {0: Easy, 1: Medium, 2: Hard, 3: OOD}
    input_tokens: np.ndarray            # float array (n,)
    output_tokens: np.ndarray           # float array (n,)
    correct: Dict[str, np.ndarray]      # model_name -> bool/int {0, 1} array (n,)
    true_prob: Dict[str, np.ndarray]    # model_name -> true P(y_m=1 | x_i) (n,)
    latency_ms: Dict[str, np.ndarray]   # model_name -> sampled latency in ms (n,)
    cost_usd: Dict[str, np.ndarray]     # model_name -> exact USD cost (n,)
    # Pre-generation router posterior estimates P_hat(y_m=1 | x_i)
    pre_router_prob: Dict[str, np.ndarray]
    # Post-generation calibrated confidence P_hat(y_m=1 | x_i, y_m, verifier)
    post_conf_calibrated: Dict[str, np.ndarray]
    # Post-generation UNCALIBRATED small-model self-confidence (sycophantic on OOD)
    post_conf_uncalibrated: Dict[str, np.ndarray]


def generate_workload(
    n_queries: int = 20_000,
    tier_weights: Tuple[float, float, float, float] = (0.50, 0.30, 0.15, 0.05),
    mean_input_tokens: float = 600.0,
    mean_output_tokens: float = 250.0,
    pre_router_noise: float = 1.10,
    post_verifier_noise: float = 0.65,
    ood_sycophancy_shift: float = 3.40,
    models: Tuple[ModelTier, ...] = EXTENDED_5_TIERS,
    seed: int = 42,
) -> WorkloadDataset:
    """Generate a deterministic, mathematically consistent multi-tier query dataset.

    Each query has a continuous latent difficulty z_i drawn within its tier.
    All models share this latent difficulty plus independent capability noise,
    producing realistic positive accuracy correlation across tiers while matching
    exact marginal tier accuracies.
    """
    rng = np.random.default_rng(seed)
    weights = np.asarray(tier_weights, dtype=float)
    weights = weights / weights.sum()
    tiers = rng.choice(4, size=n_queries, p=weights)

    # Token lengths (positive, mildly right-skewed around target means)
    in_scale = rng.lognormal(mean=-0.045, sigma=0.30, size=n_queries)
    out_scale = rng.lognormal(mean=-0.045, sigma=0.30, size=n_queries)
    input_tokens = np.maximum(16.0, mean_input_tokens * in_scale)
    output_tokens = np.maximum(8.0, mean_output_tokens * out_scale)

    # Shared latent query hardness z_i ~ N(0, 1) within each tier
    # Higher z_i = easier query within the tier
    z_shared = rng.standard_normal(n_queries)
    rho_latent = 0.72  # Shared query-level hardness variance fraction

    correct: Dict[str, np.ndarray] = {}
    true_prob: Dict[str, np.ndarray] = {}
    latency_ms: Dict[str, np.ndarray] = {}
    cost_usd: Dict[str, np.ndarray] = {}
    pre_router_prob: Dict[str, np.ndarray] = {}
    post_conf_calibrated: Dict[str, np.ndarray] = {}
    post_conf_uncalibrated: Dict[str, np.ndarray] = {}

    # Shared pre-generation feature observation (noisy view of tier + z_shared)
    # Pre-router observes a noisy version of the query's true latent difficulty
    z_pre_obs = z_shared + rng.normal(0.0, pre_router_noise, size=n_queries)
    # Shrinkage factor for Bayes-optimal Gaussian posterior given noisy observation
    pre_shrink = 1.0 / (1.0 + pre_router_noise ** 2)

    # Pre-router also has imperfect tier identification (confusion between adjacent tiers)
    tier_logits_obs = rng.normal(0.0, 0.85, size=(n_queries, 4))
    tier_logits_obs[np.arange(n_queries), tiers] += 2.2
    tier_logits_obs -= tier_logits_obs.max(axis=1, keepdims=True)
    tier_post = np.exp(tier_logits_obs)
    tier_post /= tier_post.sum(axis=1, keepdims=True)

    for model in models:
        tier_acc = np.array(model.tier_accuracy, dtype=float)
        # Probit threshold so E[Phi(thresh + sqrt(rho)*z_shared)] == tier_acc exactly
        # Since sqrt(rho)*z_shared + sqrt(1-rho)*eps ~ N(0, 1), threshold is simply norm.ppf(tier_acc)
        thresh_by_tier = norm.ppf(np.clip(tier_acc, 1e-4, 1.0 - 1e-4))
        thresh = thresh_by_tier[tiers]

        # True query-conditional probability P(y_m = 1 | tier, z_shared)
        p_true = norm.cdf((thresh + np.sqrt(rho_latent) * z_shared) / np.sqrt(1.0 - rho_latent))
        eps_m = rng.standard_normal(n_queries)
        y_m = ((thresh + np.sqrt(rho_latent) * z_shared + np.sqrt(1.0 - rho_latent) * eps_m) > 0.0).astype(np.int8)

        correct[model.name] = y_m
        true_prob[model.name] = p_true
        cost_usd[model.name] = np.array(
            [model.query_cost(i_t, o_t) for i_t, o_t in zip(input_tokens, output_tokens)],
            dtype=float,
        )
        latency_ms[model.name] = model.sample_latency_ms(rng, n_queries, input_tokens, output_tokens)

        # Pre-generation router probability: marginalize over noisy tier posterior + shrunk z_pre_obs
        var_pre_rem = 1.0 - rho_latent * pre_shrink
        p_pre = np.zeros(n_queries, dtype=float)
        for t in range(4):
            p_t = norm.cdf(
                (thresh_by_tier[t] + np.sqrt(rho_latent) * pre_shrink * z_pre_obs)
                / np.sqrt(var_pre_rem)
            )
            p_pre += tier_post[:, t] * p_t
        pre_router_prob[model.name] = np.clip(p_pre, 1e-4, 1.0 - 1e-4)

        # Post-generation calibrated verifier / sequence log-prob score:
        # Observes actual generation outcome signal (latent correctness + verifier noise)
        # Construct exact Bayes-calibrated posterior P(y_m=1 | s_ver) via Gaussian likelihood ratio
        mu_ver = 1.15 / max(post_verifier_noise, 0.15)  # Higher separation than pre-router
        ver_signal = np.where(y_m == 1, mu_ver, -mu_ver) + rng.normal(0.0, 1.0, size=n_queries)
        # Exact Bayes update from prior p_pre using ver_signal ~ N(+/- mu_ver, 1):
        # log-odds_post = log-odds_prior + 2 * mu_ver * ver_signal
        log_odds_prior = logit(np.clip(p_pre, 1e-4, 1.0 - 1e-4))
        log_odds_post = log_odds_prior + 2.0 * mu_ver * ver_signal
        post_conf_calibrated[model.name] = np.clip(expit(log_odds_post), 1e-5, 1.0 - 1e-5)

        # Uncalibrated small-model self-confidence:
        # Mildly overconfident in-distribution (T=0.65) and severely sycophantic/overconfident
        # on Adversarial-OOD queries (tier == 3), where wrong answers still get high self-confidence.
        raw_logit = np.where(
            tiers == 3,
            # On OOD, small model hallucinates confidently regardless of correctness
            ood_sycophancy_shift + rng.normal(0.0, 0.7, size=n_queries) + 0.35 * (2 * y_m - 1),
            # In-distribution: sharp uncalibrated softmax (temperature < 1) + noise
            1.45 * (log_odds_prior + 1.15 * ver_signal) + 0.45,
        )
        post_conf_uncalibrated[model.name] = np.clip(expit(raw_logit), 1e-5, 1.0 - 1e-5)

    return WorkloadDataset(
        n_queries=n_queries,
        tiers=tiers,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        correct=correct,
        true_prob=true_prob,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        pre_router_prob=pre_router_prob,
        post_conf_calibrated=post_conf_calibrated,
        post_conf_uncalibrated=post_conf_uncalibrated,
    )
