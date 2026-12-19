"""Online Weibull and Exponential hazard survival estimators for KV-block reuse.

Given observed inter-reuse intervals (and right-censored ages of blocks that
have not yet been reused), estimates the conditional reuse probability within
a lookahead horizon `H`:

    P(T_reuse <= a + H | T_reuse > a) = 1 - exp( -[(a+H)/lam]^k + [a/lam]^k )

where:
- `k > 0` is the Weibull shape parameter:
  - `k < 1`: decreasing hazard (bursty early reuse, heavy tail — typical of RAG/Zipf KV).
  - `k = 1`: memoryless exponential hazard (constant reuse rate).
  - `k > 1`: increasing hazard (periodic reuse).
- `lam > 0` is the Weibull scale parameter.

All updates are strictly causal and O(1) per block access.
"""

from dataclasses import dataclass
import math


@dataclass
class BlockSurvivalStats:
    """Lightweight per-block online reuse telemetry."""

    last_access_step: int
    access_count: int = 1
    mean_gap: float = 0.0
    m2_gap: float = 0.0       # Sum of squared deviations for Welford variance
    gap_count: int = 0
    ewma_gap: float = 0.0
    ewma_alpha: float = 0.35

    def record_access(self, step: int) -> None:
        gap = max(1.0, float(step - self.last_access_step))
        self.last_access_step = step
        self.access_count += 1
        self.gap_count += 1
        # Welford online mean/variance update
        delta = gap - self.mean_gap
        self.mean_gap += delta / self.gap_count
        delta2 = gap - self.mean_gap
        self.m2_gap += delta * delta2
        if self.gap_count == 1:
            self.ewma_gap = gap
        else:
            self.ewma_gap = self.ewma_alpha * gap + (1.0 - self.ewma_alpha) * self.ewma_gap

    @property
    def gap_std(self) -> float:
        if self.gap_count < 2:
            return self.mean_gap
        return math.sqrt(max(0.0, self.m2_gap / (self.gap_count - 1)))

    @property
    def cv(self) -> float:
        """Coefficient of variation (std / mean) of inter-reuse gap."""
        if self.mean_gap <= 1e-9:
            return 1.0
        return self.gap_std / self.mean_gap


class OnlineSurvivalEstimator:
    """Causal online Weibull / Exponential hazard survival estimator.

    Supports two modes:
    - `mode="weibull"`: adapts shape `k` from observed coefficient of variation
      (bursty reuse lowers `k` < 1, capturing heavy-tailed early reuse).
    - `mode="exponential"`: memoryless constant-hazard baseline (`k = 1.0`).
    """

    def __init__(
        self,
        mode: str = "weibull",
        default_scale: float = 48.0,
        default_shape: float = 0.72,
        horizon: float = 24.0,
        prior_strength: float = 2.0,
        adversarial_noise: float = 0.0,
        noise_seed: int = 1234,
    ) -> None:
        if mode not in ("weibull", "exponential"):
            raise ValueError(f"Unsupported survival mode: {mode}")
        self.mode = mode
        self.default_scale = default_scale
        self.default_shape = 1.0 if mode == "exponential" else default_shape
        self.horizon = horizon
        self.prior_strength = prior_strength
        self.adversarial_noise = adversarial_noise  # 0.0 = clean, 1.0 = fully inverted
        self._noise_state = noise_seed & 0xFFFFFFFF

        self.stats: dict[int, BlockSurvivalStats] = {}
        # Global online hazard calibration (total reuse gaps observed)
        self.global_gap_sum: float = 0.0
        self.global_gap_count: int = 0
        self.global_gap_sq_sum: float = 0.0
        self.total_accesses: int = 0
        self.total_hits_predicted: int = 0
        self.total_predictions: int = 0

    def _next_rand(self) -> float:
        """Deterministic LCG uniform [0, 1) without external RNG coupling."""
        self._noise_state = (1664525 * self._noise_state + 1013904223) & 0xFFFFFFFF
        return self._noise_state / 4294967296.0

    def observe(self, block_id: int, step: int) -> None:
        """Record an observed access to `block_id` at logical time `step`."""
        self.total_accesses += 1
        st = self.stats.get(block_id)
        if st is None:
            self.stats[block_id] = BlockSurvivalStats(last_access_step=step)
            return
        gap = max(1.0, float(step - st.last_access_step))
        st.record_access(step)
        self.global_gap_sum += gap
        self.global_gap_sq_sum += gap * gap
        self.global_gap_count += 1

    def _global_shape_scale(self) -> tuple[float, float]:
        if self.global_gap_count < 4:
            return self.default_shape, self.default_scale
        mean = self.global_gap_sum / self.global_gap_count
        var = max(0.0, (self.global_gap_sq_sum / self.global_gap_count) - mean * mean)
        if self.mode == "exponential":
            return 1.0, max(1.0, mean)
        cv = math.sqrt(var) / max(mean, 1e-6)
        # Moment-matching approximation for Weibull shape k from CV:
        # CV > 1 => k < 1 (decreasing hazard / bursty); CV = 1 => k = 1.
        # k ≈ cv^(-1.086) clamped to [0.35, 2.5].
        k = max(0.35, min(2.5, (max(cv, 0.25)) ** (-1.086)))
        lam = max(1.0, mean / max(0.5, math.gamma(1.0 + 1.0 / k)))
        return k, lam

    def conditional_reuse_prob(
        self,
        block_id: int,
        current_step: int,
        horizon: float | None = None,
    ) -> float:
        """Estimate P(next reuse in (step, step + H] | survived to current age a)."""
        h = self.horizon if horizon is None else horizon
        st = self.stats.get(block_id)
        gk, glam = self._global_shape_scale()

        if st is None:
            prob = 0.05
        else:
            age = max(0.0, float(current_step - st.last_access_step))
            if st.gap_count == 0:
                # Single observation: use global hazard with Bayesian shrinkage
                # Newly seen blocks have low prior reuse unless global reuse rate is high.
                k = min(0.72, gk)
                lam = glam * 1.35
                base = self._weibull_cond_prob(age, h, k, lam)
                # Adjust for zero-reuse streaming: if almost no repeats seen globally,
                # decay probability toward 0.
                repeat_ratio = self.global_gap_count / max(1.0, float(self.total_accesses))
                prob = base * min(1.0, 2.2 * repeat_ratio)
            else:
                # Blend block-specific EWMA gap with global prior
                w = st.gap_count / (st.gap_count + self.prior_strength)
                eff_mean = w * st.ewma_gap + (1.0 - w) * glam
                if self.mode == "exponential":
                    k = 1.0
                    lam = max(1.0, eff_mean)
                else:
                    if st.gap_count >= 2:
                        k_blk = max(0.35, min(2.5, max(st.cv, 0.25) ** (-1.086)))
                        k = w * k_blk + (1.0 - w) * gk
                    else:
                        k = gk
                    lam = max(1.0, eff_mean / max(0.5, math.gamma(1.0 + 1.0 / k)))
                # Mild frequency boost for repeat hitters within burst windows
                base = self._weibull_cond_prob(age, h, k, lam)
                repeat_ratio = self.global_gap_count / max(1.0, float(self.total_accesses))
                prob = min(0.99, base * (0.4 + 0.6 * min(1.0, 1.8 * repeat_ratio)))

        if self.adversarial_noise > 0.0:
            # Flip / corrupt prediction with probability `adversarial_noise`
            r = self._next_rand()
            if r < self.adversarial_noise:
                prob = 1.0 - prob

        return max(0.0, min(1.0, prob))

    @staticmethod
    def _weibull_cond_prob(age: float, horizon: float, k: float, lam: float) -> float:
        """Exact Weibull conditional CDF: 1 - exp( -[(a+H)/lam]^k + [a/lam]^k )."""
        if horizon <= 0.0 or lam <= 0.0 or k <= 0.0:
            return 0.0
        h0 = (max(0.0, age) / lam) ** k
        h1 = ((max(0.0, age) + horizon) / lam) ** k
        delta_h = max(0.0, h1 - h0)
        # Prevent overflow in exp(-delta_h)
        if delta_h > 60.0:
            return 1.0
        return 1.0 - math.exp(-delta_h)

    def global_repeat_rate(self) -> float:
        """Fraction of accesses that were repeats of previously observed blocks."""
        if self.total_accesses == 0:
            return 0.0
        return self.global_gap_count / float(self.total_accesses)

    def estimate_empirical_precision(self, recent_hits: int, recent_issued: int) -> float:
        """Bayesian-smoothed online prefetch precision estimate."""
        # Beta(2, 2) weakly informative prior so cold-start doesn't falsely trip gate
        return (recent_hits + 2.0) / (recent_issued + 4.0)
