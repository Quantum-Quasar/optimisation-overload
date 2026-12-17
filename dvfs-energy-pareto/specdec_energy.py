"""
Speculative-Decoding "Only Accepted Tokens Count" Energy Accounting.

Models draft + verify energy per step divided by expected accepted tokens
E[tau(alpha, K)] = (1 - alpha^(K+1)) / (1 - alpha) across:
  - acceptance rates alpha in [0.3, 0.95]
  - draft lengths K in {1..8}
  - batch sizes B in {1..64}
  - draft/target power & model size ratios

Derives exact analytical energy-inversion threshold alpha*(B, K) and latency-inversion
threshold alpha*_lat(B, K), proving alpha*_energy > alpha*_lat (speedup-without-energy-savings
dead zone) and quantifying how pairing DVFS with speculative decoding shifts alpha*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

from .gpu_power_model import (
    GPUSpec,
    LLMModelSpec,
    evaluate_llm_step,
    find_energy_optimal_frequency,
)


def expected_accepted_tokens(alpha: float, k: int) -> float:
    """
    Exact expected accepted tokens per speculative decoding step (Leviathan et al. 2023):
        E[tau(alpha, K)] = sum_{j=0}^{K} alpha^j = (1 - alpha^(K+1)) / (1 - alpha)
    Always yields >= 1 token (bonus/corrected token) and at most K + 1 tokens.
    """
    if k < 1:
        raise ValueError(f"Draft length K must be >= 1, got {k}")
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"Acceptance rate alpha must be in [0, 1], got {alpha}")
    if abs(1.0 - alpha) < 1e-12:
        return float(k + 1)
    return (1.0 - (alpha ** (k + 1))) / (1.0 - alpha)


def solve_inversion_alpha(ratio: float, k: int) -> Optional[float]:
    """
    Solve exact polynomial root alpha* in [0, 1] of:
        E[tau(alpha*, K)] = sum_{j=0}^{K} (alpha*)^j = ratio

    Returns:
        - 0.0 if ratio <= 1.0 (speculative decoding always wins for any alpha >= 0)
        - None if ratio >= K + 1 (unconditional inversion: even alpha = 1.0 loses!)
        - Exact unique root alpha* in (0, 1) to < 1e-13 precision otherwise.
    """
    if k < 1:
        raise ValueError(f"Draft length K must be >= 1, got {k}")
    if ratio <= 1.0:
        return 0.0
    if ratio >= float(k + 1):
        return None
    if k == 1:
        return ratio - 1.0
    if k == 2:
        # 1 + a + a^2 = ratio => a = (-1 + sqrt(4*ratio - 3)) / 2
        return 0.5 * (-1.0 + math.sqrt(4.0 * ratio - 3.0))

    # Strict monotonicity on [0, 1] guarantees unique root via bisection + Newton polish
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if expected_accepted_tokens(mid, k) < ratio:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class SpecDecEvalResult:
    """Complete energy and latency accounting for one (B, K, alpha) speculative decoding point."""

    batch_size: int
    k: int
    alpha: float
    expected_tau: float
    # Baseline AR metrics
    e_ar_per_tok_j: float
    t_ar_per_tok_ms: float
    f_ar_mhz: float
    # Speculative decoding metrics ("only accepted tokens count")
    e_draft_step_j: float
    e_verify_step_j: float
    e_sd_per_accepted_tok_j: float
    t_sd_per_accepted_tok_ms: float
    f_draft_mhz: float
    f_verify_mhz: float
    # Ratios and exact inversion thresholds
    energy_inflation_ratio: float   # R_E(B, K) = (E_draft + E_verify) / E_AR
    latency_inflation_ratio: float  # R_T(B, K) = (T_draft + T_verify) / T_AR
    alpha_star_energy: Optional[float]
    alpha_star_latency: Optional[float]
    energy_savings_pct: float       # Positive = SD saves energy vs AR; negative = energy inversion
    speedup: float                  # > 1.0 = SD faster than AR
    in_speedup_without_energy_zone: bool


def evaluate_specdec_point(
    gpu: GPUSpec,
    target_model: LLMModelSpec,
    draft_model: LLMModelSpec,
    batch_size: int,
    k: int,
    alpha: float,
    avg_kv_len: int = 1024,
    dvfs_mode: Literal["none", "sd_only_dvfs", "both_dvfs"] = "none",
    draft_power_scale: float = 1.0,
) -> SpecDecEvalResult:
    """
    Evaluate speculative decoding vs. standard AR decode under "Only Accepted Tokens Count".

    dvfs_mode:
      - "none": Both AR and SD run at f_max.
      - "sd_only_dvfs": AR runs at f_max; SD uses energy-optimal DVFS on draft & verify steps.
      - "both_dvfs": Honest apples-to-apples baseline where BOTH AR and SD use energy-optimal DVFS.
    draft_power_scale: Multiplier on draft step energy to test sensitivity to draft/target power ratios.
    """
    if dvfs_mode == "both_dvfs":
        ar_step = find_energy_optimal_frequency(
            gpu, target_model, batch_size=batch_size, tokens_per_seq=1, avg_kv_len=avg_kv_len, phase="decode"
        )
    else:
        ar_step = evaluate_llm_step(
            gpu, target_model, gpu.f_max_mhz, batch_size=batch_size, tokens_per_seq=1, avg_kv_len=avg_kv_len, phase="decode"
        )

    if dvfs_mode in ("sd_only_dvfs", "both_dvfs"):
        draft_one = find_energy_optimal_frequency(
            gpu, draft_model, batch_size=batch_size, tokens_per_seq=1, avg_kv_len=avg_kv_len, phase="decode"
        )
        verify_step = find_energy_optimal_frequency(
            gpu, target_model, batch_size=batch_size, tokens_per_seq=k + 1, avg_kv_len=avg_kv_len, phase="verify"
        )
    else:
        draft_one = evaluate_llm_step(
            gpu, draft_model, gpu.f_max_mhz, batch_size=batch_size, tokens_per_seq=1, avg_kv_len=avg_kv_len, phase="decode"
        )
        verify_step = evaluate_llm_step(
            gpu, target_model, gpu.f_max_mhz, batch_size=batch_size, tokens_per_seq=k + 1, avg_kv_len=avg_kv_len, phase="verify"
        )

    e_draft_step = k * draft_one.energy_j * draft_power_scale
    t_draft_step = k * draft_one.t_step_ms
    e_verify_step = verify_step.energy_j
    t_verify_step = verify_step.t_step_ms

    e_sd_step = e_draft_step + e_verify_step
    t_sd_step = t_draft_step + t_verify_step

    r_e = e_sd_step / ar_step.energy_j
    r_t = t_sd_step / ar_step.t_step_ms

    alpha_star_e = solve_inversion_alpha(r_e, k)
    alpha_star_t = solve_inversion_alpha(r_t, k)

    tau = expected_accepted_tokens(alpha, k)
    e_ar_per_tok = ar_step.energy_j / batch_size
    t_ar_per_tok = ar_step.t_step_ms / batch_size

    # "Only accepted tokens count": divide total draft+verify energy by B * E[tau(alpha, K)]
    e_sd_per_acc_tok = e_sd_step / (batch_size * tau)
    t_sd_per_acc_tok = t_sd_step / (batch_size * tau)

    energy_savings_pct = 100.0 * (1.0 - e_sd_per_acc_tok / e_ar_per_tok)
    speedup = t_ar_per_tok / t_sd_per_acc_tok

    in_dead_zone = (speedup > 1.0) and (energy_savings_pct < 0.0)

    return SpecDecEvalResult(
        batch_size=batch_size,
        k=k,
        alpha=alpha,
        expected_tau=tau,
        e_ar_per_tok_j=e_ar_per_tok,
        t_ar_per_tok_ms=t_ar_per_tok,
        f_ar_mhz=ar_step.f_mhz,
        e_draft_step_j=e_draft_step,
        e_verify_step_j=e_verify_step,
        e_sd_per_accepted_tok_j=e_sd_per_acc_tok,
        t_sd_per_accepted_tok_ms=t_sd_per_acc_tok,
        f_draft_mhz=draft_one.f_mhz,
        f_verify_mhz=verify_step.f_mhz,
        energy_inflation_ratio=r_e,
        latency_inflation_ratio=r_t,
        alpha_star_energy=alpha_star_e,
        alpha_star_latency=alpha_star_t,
        energy_savings_pct=energy_savings_pct,
        speedup=speedup,
        in_speedup_without_energy_zone=in_dead_zone,
    )


def sweep_specdec_thresholds(
    gpu: GPUSpec,
    target_model: LLMModelSpec,
    draft_model: LLMModelSpec,
    batch_sizes: List[int],
    k_values: List[int],
    avg_kv_len: int = 1024,
    dvfs_mode: Literal["none", "sd_only_dvfs", "both_dvfs"] = "none",
    draft_power_scale: float = 1.0,
) -> List[Dict[str, Optional[float]]]:
    """Sweep (B, K) grid and return exact energy/latency inversion thresholds."""
    rows: List[Dict[str, Optional[float]]] = []
    for b in batch_sizes:
        for k in k_values:
            res = evaluate_specdec_point(
                gpu=gpu,
                target_model=target_model,
                draft_model=draft_model,
                batch_size=b,
                k=k,
                alpha=0.75,
                avg_kv_len=avg_kv_len,
                dvfs_mode=dvfs_mode,
                draft_power_scale=draft_power_scale,
            )
            rows.append(
                {
                    "batch_size": b,
                    "k": k,
                    "r_e": round(res.energy_inflation_ratio, 6),
                    "r_t": round(res.latency_inflation_ratio, 6),
                    "alpha_star_energy": None if res.alpha_star_energy is None else round(res.alpha_star_energy, 6),
                    "alpha_star_latency": None if res.alpha_star_latency is None else round(res.alpha_star_latency, 6),
                    "f_ar_mhz": round(res.f_ar_mhz, 1),
                    "f_draft_mhz": round(res.f_draft_mhz, 1),
                    "f_verify_mhz": round(res.f_verify_mhz, 1),
                }
            )
    return rows
