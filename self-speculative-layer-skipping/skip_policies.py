"""Layer-skipping schedules, logit perturbation model, KV-backfill coherence simulation,
and dynamic skip-depth controller d*(B) for `self-speculative-layer-skipping`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from model_roofline import (
    Llama70BHWConfig,
    build_layer_sensitivity_profile,
    exact_speculative_marginal,
    expected_accepted_tokens_chain,
    total_variation_distance,
)


@dataclass
class SkipEvalResult:
    """Complete evaluation metrics for a decoding policy at batch size B."""

    policy_name: str
    batch_size: int
    gamma: int
    skip_fraction: float
    num_skipped_layers: int
    extra_weights_gb: float
    max_batch_h100_4k: int
    alpha: float
    exact_rej_tvd: float       # TVD(p_spec, p_target) -- MUST be ~0.0
    kv_backfill_enabled: bool
    missing_kv_layers_per_tok: int
    kv_drift_tvd_32steps: float  # Target distribution drift after 32 decode steps
    expected_tokens: float
    t_ar_ms: float
    t_draft_ms: float
    t_verify_ms: float
    t_step_ms: float
    sys_tok_per_s: float       # Total system throughput B * E[tau] / t_step
    speedup_vs_ar: float


def _softmax(logits: np.ndarray, beta: float = 1.0) -> np.ndarray:
    scaled = beta * (logits - np.max(logits))
    ex = np.exp(scaled)
    return ex / np.sum(ex)


class LayerSkipLogitModel:
    """Deterministic 80-layer residual-stream logit model for layer skipping & KV backfill.

    Target logits are sum_{l=0..79} sens[l] * delta_z[l].
    Skipping a subset of layers omits their delta_z[l] during drafting, producing
    exact next-token distributions p_target, q_draft, acceptance rate alpha, and
    exact rejection-sampling parity TVD(p_spec, p_target) == 0.
    """

    def __init__(
        self,
        num_layers: int = 80,
        vocab_size: int = 64,
        num_trials: int = 32,
        seed: int = 42,
    ):
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.num_trials = num_trials
        self.seed = seed
        self.sensitivity = build_layer_sensitivity_profile(num_layers=num_layers, seed=seed)

        rng = np.random.default_rng(seed + 4099)
        # Per-layer residual logit increments [T, L, V]
        raw = rng.normal(0.0, 1.0, size=(num_trials, num_layers, vocab_size))
        self.layer_logits = raw * self.sensitivity[None, :, None]
        self.target_logits = np.sum(self.layer_logits, axis=1)  # [T, V]

        # Temperature calibrated so target distributions are realistically peaked
        # and skipping 50% lowest-sensitivity middle layers yields alpha ~ 0.78..0.81
        self.beta = 0.24

        self.target_probs = np.empty_like(self.target_logits)
        for t in range(num_trials):
            self.target_probs[t] = _softmax(self.target_logits[t], beta=self.beta)

        # EAGLE-3 dedicated external draft head noise (calibrated to alpha ~ 0.84)
        self.eagle3_noise = rng.normal(0.0, 1.38, size=(num_trials, vocab_size))

        # Per-step KV-drift noise for skipped layers when KV backfill is omitted
        self.kv_drift_unit = rng.normal(0.0, 1.0, size=(num_trials, num_layers, vocab_size))

    def evaluate_skip_mask(self, skip_mask: np.ndarray) -> Tuple[float, float]:
        """Evaluate mean acceptance rate alpha and max exact rejection-sampling TVD."""
        keep = ~skip_mask
        draft_logits = np.sum(self.layer_logits[:, keep, :], axis=1)

        alphas = []
        rej_tvds = []
        for t in range(self.num_trials):
            q_t = _softmax(draft_logits[t], beta=self.beta)
            _, alpha_t, tvd_t = exact_speculative_marginal(self.target_probs[t], q_t)
            alphas.append(alpha_t)
            rej_tvds.append(tvd_t)
        return float(np.mean(alphas)), float(np.max(rej_tvds))

    def evaluate_eagle3_alpha(self) -> Tuple[float, float]:
        """Evaluate EAGLE-3 external draft head alpha and exact rejection-sampling TVD."""
        draft_logits = self.target_logits + self.eagle3_noise
        alphas = []
        rej_tvds = []
        for t in range(self.num_trials):
            q_t = _softmax(draft_logits[t], beta=self.beta)
            _, alpha_t, tvd_t = exact_speculative_marginal(self.target_probs[t], q_t)
            alphas.append(alpha_t)
            rej_tvds.append(tvd_t)
        return float(np.mean(alphas)), float(np.max(rej_tvds))

    def simulate_kv_backfill_drift(
        self, skip_mask: np.ndarray, steps: int = 32, backfill_enabled: bool = True
    ) -> float:
        """Measure target-distribution TVD drift after `steps` decode steps.

        With fused verification KV backfill (`backfill_enabled=True`), every skipped
        layer's KV cache is populated during the full-model verification pass, so
        drift is identically 0.0. Without backfill, missing/stale KV entries in
        skipped layers accumulate error proportional to sqrt(steps) per skipped layer.
        """
        if backfill_enabled or not np.any(skip_mask):
            return 0.0

        # Cumulative attention perturbation from stale/missing KV in skipped layers
        # Scales with sqrt(steps) * per-layer sensitivity
        skipped_weights = self.sensitivity[skip_mask]
        drift_scale = 0.55 * np.sqrt(float(steps))
        drift_logits = self.target_logits + drift_scale * np.sum(
            self.kv_drift_unit[:, skip_mask, :] * skipped_weights[None, :, None], axis=1
        )
        tvds = []
        for t in range(self.num_trials):
            p_drifted = _softmax(drift_logits[t], beta=self.beta)
            tvds.append(total_variation_distance(p_drifted, self.target_probs[t]))
        return float(np.mean(tvds))


def make_uniform_skip_mask(num_layers: int, skip_fraction: float) -> np.ndarray:
    """Naive uniform layer-skipping across ALL layers (hits critical early/late layers)."""
    k_skip = int(round(num_layers * skip_fraction))
    mask = np.zeros(num_layers, dtype=bool)
    if k_skip <= 0:
        return mask
    idx = np.linspace(0, num_layers - 1, k_skip, dtype=int)
    mask[idx] = True
    return mask


def make_sensitivity_skip_mask(
    sensitivity: np.ndarray,
    skip_fraction: float,
    protect_boundary: int = 4,
) -> np.ndarray:
    """Sensitivity-weighted middle-layer skip schedule (`SensSkip-KVSync`).

    Strictly protects the first `protect_boundary` and last `protect_boundary` layers,
    and skips the `k_skip` lowest-sensitivity interior layers.
    """
    n = len(sensitivity)
    k_skip = int(round(n * skip_fraction))
    mask = np.zeros(n, dtype=bool)
    if k_skip <= 0:
        return mask

    eligible = np.arange(protect_boundary, n - protect_boundary)
    order_int = eligible[np.argsort(sensitivity[eligible], kind="mergesort")]
    if k_skip <= len(order_int):
        mask[order_int[:k_skip]] = True
    else:
        mask[order_int] = True
        rem = k_skip - len(order_int)
        boundary = np.concatenate([np.arange(0, protect_boundary), np.arange(n - protect_boundary, n)])
        order_b = boundary[np.argsort(sensitivity[boundary], kind="mergesort")]
        mask[order_b[: min(rem, len(order_b))]] = True
    return mask


def make_boundary_skip_mask(num_layers: int, num_boundary_each_side: int) -> np.ndarray:
    """Graveyard ablation: skip `num_boundary_each_side` early & late boundary layers."""
    mask = np.zeros(num_layers, dtype=bool)
    if num_boundary_each_side <= 0:
        return mask
    mask[:num_boundary_each_side] = True
    mask[num_layers - num_boundary_each_side :] = True
    return mask


def _eval_self_spec_latency(
    hw: Llama70BHWConfig,
    batch_size: int,
    gamma: int,
    skip_fraction: float,
    alpha: float,
    fused_backfill: bool,
) -> Tuple[float, float, float, float, float, float, float]:
    """Compute (expected_tokens, t_ar, t_draft, t_verify, t_step, sys_tok_s, speedup)."""
    t_ar = hw.forward_pass_ms(
        num_tokens_total=batch_size,
        batch_size=batch_size,
        active_layer_ratio=1.0,
    )
    if gamma <= 0:
        sys_tok_s = 1000.0 * batch_size / t_ar
        return 1.0, t_ar, 0.0, t_ar, t_ar, sys_tok_s, 1.0

    active_ratio = 1.0 - skip_fraction
    t_draft_one = hw.forward_pass_ms(
        num_tokens_total=batch_size,
        batch_size=batch_size,
        active_layer_ratio=active_ratio,
    )
    t_draft = gamma * t_draft_one

    t_verify = hw.forward_pass_ms(
        num_tokens_total=batch_size * (gamma + 1),
        batch_size=batch_size,
        active_layer_ratio=1.0,
    )
    if fused_backfill:
        t_verify += hw.fused_backfill_overhead_ms

    t_step = t_draft + t_verify
    exp_tok = expected_accepted_tokens_chain(alpha, gamma)
    sys_tok_s = 1000.0 * (batch_size * exp_tok) / t_step
    speedup = (exp_tok * t_ar) / t_step
    return exp_tok, t_ar, t_draft, t_verify, t_step, sys_tok_s, speedup


def evaluate_autoregressive(
    hw: Llama70BHWConfig, batch_size: int
) -> SkipEvalResult:
    """(1) Autoregressive decode baseline (all 80 layers, gamma=0, 0 extra weights)."""
    exp_tok, t_ar, t_d, t_v, t_s, tok_s, spd = _eval_self_spec_latency(
        hw, batch_size, gamma=0, skip_fraction=0.0, alpha=1.0, fused_backfill=True
    )
    return SkipEvalResult(
        policy_name="Autoregressive (70B FP8)",
        batch_size=batch_size,
        gamma=0,
        skip_fraction=0.0,
        num_skipped_layers=0,
        extra_weights_gb=0.0,
        max_batch_h100_4k=hw.max_batch_size(0.0),
        alpha=1.0,
        exact_rej_tvd=0.0,
        kv_backfill_enabled=True,
        missing_kv_layers_per_tok=0,
        kv_drift_tvd_32steps=0.0,
        expected_tokens=exp_tok,
        t_ar_ms=t_ar,
        t_draft_ms=t_d,
        t_verify_ms=t_v,
        t_step_ms=t_s,
        sys_tok_per_s=tok_s,
        speedup_vs_ar=spd,
    )


def evaluate_naive_uniform_skip(
    hw: Llama70BHWConfig,
    lm: LayerSkipLogitModel,
    batch_size: int,
    gamma: int = 5,
    skip_fraction: float = 0.50,
) -> SkipEvalResult:
    """(2) Naive uniform layer-skipping (hits critical early/late layers -> alpha collapse)."""
    mask = make_uniform_skip_mask(hw.num_layers, skip_fraction)
    alpha, rej_tvd = lm.evaluate_skip_mask(mask)
    exp_tok, t_ar, t_d, t_v, t_s, tok_s, spd = _eval_self_spec_latency(
        hw, batch_size, gamma=gamma, skip_fraction=float(np.mean(mask)), alpha=alpha, fused_backfill=True
    )
    return SkipEvalResult(
        policy_name="Naive Uniform Skip (s=0.50)",
        batch_size=batch_size,
        gamma=gamma,
        skip_fraction=float(np.mean(mask)),
        num_skipped_layers=int(np.sum(mask)),
        extra_weights_gb=0.0,
        max_batch_h100_4k=hw.max_batch_size(0.0),
        alpha=alpha,
        exact_rej_tvd=rej_tvd,
        kv_backfill_enabled=True,
        missing_kv_layers_per_tok=0,
        kv_drift_tvd_32steps=0.0,
        expected_tokens=exp_tok,
        t_ar_ms=t_ar,
        t_draft_ms=t_d,
        t_verify_ms=t_v,
        t_step_ms=t_s,
        sys_tok_per_s=tok_s,
        speedup_vs_ar=spd,
    )


def evaluate_eagle3_external(
    hw: Llama70BHWConfig,
    lm: LayerSkipLogitModel,
    batch_size: int,
    gamma: int = 5,
) -> SkipEvalResult:
    """(3) Dedicated EAGLE-3 external draft head (+3.8 GB HBM weights, static gamma=5)."""
    alpha, rej_tvd = lm.evaluate_eagle3_alpha()
    t_ar = hw.forward_pass_ms(batch_size, batch_size, active_layer_ratio=1.0)
    t_draft_one = hw.forward_pass_ms(
        num_tokens_total=batch_size,
        batch_size=batch_size,
        active_layer_ratio=0.06,
        weight_gb_override=hw.eagle3_draft_weights_gb,
        flops_ratio_override=hw.eagle3_draft_flops_ratio,
    )
    t_draft = gamma * t_draft_one
    t_verify = hw.forward_pass_ms(batch_size * (gamma + 1), batch_size, active_layer_ratio=1.0)
    t_step = t_draft + t_verify
    exp_tok = expected_accepted_tokens_chain(alpha, gamma)
    sys_tok_s = 1000.0 * (batch_size * exp_tok) / t_step
    speedup = (exp_tok * t_ar) / t_step

    return SkipEvalResult(
        policy_name="EAGLE-3 External Draft (+3.8GB)",
        batch_size=batch_size,
        gamma=gamma,
        skip_fraction=0.0,
        num_skipped_layers=0,
        extra_weights_gb=hw.eagle3_draft_weights_gb,
        max_batch_h100_4k=hw.max_batch_size(hw.eagle3_draft_weights_gb),
        alpha=alpha,
        exact_rej_tvd=rej_tvd,
        kv_backfill_enabled=True,
        missing_kv_layers_per_tok=0,
        kv_drift_tvd_32steps=0.0,
        expected_tokens=exp_tok,
        t_ar_ms=t_ar,
        t_draft_ms=t_draft,
        t_verify_ms=t_verify,
        t_step_ms=t_step,
        sys_tok_per_s=sys_tok_s,
        speedup_vs_ar=speedup,
    )


def evaluate_static_sens_skip(
    hw: Llama70BHWConfig,
    lm: LayerSkipLogitModel,
    batch_size: int,
    gamma: int = 5,
    skip_fraction: float = 0.50,
    backfill_enabled: bool = True,
    policy_name: Optional[str] = None,
) -> SkipEvalResult:
    """Static sensitivity-weighted middle-layer skipping (no dynamic batch controller)."""
    mask = make_sensitivity_skip_mask(lm.sensitivity, skip_fraction, protect_boundary=4)
    alpha, rej_tvd = lm.evaluate_skip_mask(mask)
    drift_tvd = lm.simulate_kv_backfill_drift(mask, steps=32, backfill_enabled=backfill_enabled)
    exp_tok, t_ar, t_d, t_v, t_s, tok_s, spd = _eval_self_spec_latency(
        hw,
        batch_size,
        gamma=gamma,
        skip_fraction=float(np.mean(mask)),
        alpha=alpha,
        fused_backfill=backfill_enabled,
    )
    k_skip = int(np.sum(mask))
    return SkipEvalResult(
        policy_name=policy_name or f"Static SensSkip (g={gamma}, s={skip_fraction:.2f})",
        batch_size=batch_size,
        gamma=gamma,
        skip_fraction=float(np.mean(mask)),
        num_skipped_layers=k_skip,
        extra_weights_gb=0.0,
        max_batch_h100_4k=hw.max_batch_size(0.0),
        alpha=alpha,
        exact_rej_tvd=rej_tvd,
        kv_backfill_enabled=backfill_enabled,
        missing_kv_layers_per_tok=0 if backfill_enabled else k_skip,
        kv_drift_tvd_32steps=drift_tvd,
        expected_tokens=exp_tok,
        t_ar_ms=t_ar,
        t_draft_ms=t_d,
        t_verify_ms=t_v,
        t_step_ms=t_s,
        sys_tok_per_s=tok_s,
        speedup_vs_ar=spd,
    )


def evaluate_sens_skip_kvsync(
    hw: Llama70BHWConfig,
    lm: LayerSkipLogitModel,
    batch_size: int,
    candidate_gammas: Tuple[int, ...] = (0, 2, 3, 4, 5, 6),
    candidate_skips: Tuple[float, ...] = (0.50, 0.60, 0.70, 0.75),
) -> SkipEvalResult:
    """(4) Novel SensSkip-KVSync:
    - Sensitivity-weighted middle-layer skip schedule (protects early 0..3 & late 76..79).
    - Fused verification KV backfill for skipped layers (0 missing KV, 0.000 drift).
    - Dynamic skip-depth controller d*(B) maximizing throughput across (gamma, s)
      including exact AR fallback (gamma=0) above B* so speedup >= 1.00x always.
    """
    # Precompute alpha(s) once per skip fraction
    alpha_by_s = {}
    for s in candidate_skips:
        mask = make_sensitivity_skip_mask(lm.sensitivity, s, protect_boundary=4)
        alpha_by_s[s] = (mask, *lm.evaluate_skip_mask(mask))

    best_res = evaluate_autoregressive(hw, batch_size)
    best_res.policy_name = "SensSkip-KVSync (Novel)"

    for s, (mask, alpha, rej_tvd) in alpha_by_s.items():
        actual_s = float(np.mean(mask))
        k_skip = int(np.sum(mask))
        for g in candidate_gammas:
            if g == 0:
                continue
            exp_tok, t_ar, t_d, t_v, t_s, tok_s, spd = _eval_self_spec_latency(
                hw, batch_size, gamma=g, skip_fraction=actual_s, alpha=alpha, fused_backfill=True
            )
            if spd > best_res.speedup_vs_ar + 1e-9:
                best_res = SkipEvalResult(
                    policy_name="SensSkip-KVSync (Novel)",
                    batch_size=batch_size,
                    gamma=g,
                    skip_fraction=actual_s,
                    num_skipped_layers=k_skip,
                    extra_weights_gb=0.0,
                    max_batch_h100_4k=hw.max_batch_size(0.0),
                    alpha=alpha,
                    exact_rej_tvd=rej_tvd,
                    kv_backfill_enabled=True,
                    missing_kv_layers_per_tok=0,
                    kv_drift_tvd_32steps=0.0,
                    expected_tokens=exp_tok,
                    t_ar_ms=t_ar,
                    t_draft_ms=t_d,
                    t_verify_ms=t_v,
                    t_step_ms=t_s,
                    sys_tok_per_s=tok_s,
                    speedup_vs_ar=spd,
                )
    return best_res
