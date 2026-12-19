"""Deterministic Zipfian and Code->Math->Multilingual domain-shift burst workloads."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from cluster_model import ClusterConfig


@dataclass(frozen=True)
class WorkloadStep:
    """Single step routing demand across all logical experts."""

    step_idx: int
    phase: str
    zipf_s: float
    expert_loads: np.ndarray  # shape (num_experts,), int64, sums to total_token_assignments


def _zipf_probs(num_experts: int, s: float, perm: np.ndarray) -> np.ndarray:
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    if s <= 0.0:
        weights = np.ones(num_experts, dtype=np.float64)
    else:
        weights = 1.0 / np.power(ranks, s)
    weights /= weights.sum()
    probs = np.empty(num_experts, dtype=np.float64)
    probs[perm] = weights
    return probs


def _sample_loads(total_tokens: int, probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    counts = rng.multinomial(total_tokens, probs)
    return counts.astype(np.int64)


def generate_zipf_burst_trace(
    cfg: ClusterConfig,
    s_start: float = 0.0,
    s_burst: float = 1.6,
    warmup_steps: int = 10,
    burst_steps: int = 30,
    seed: int = 42,
) -> list[WorkloadStep]:
    """Sudden Zipfian burst from uniform (s=0.0) to heavy skew (s=1.6)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(cfg.num_experts)
    steps: list[WorkloadStep] = []
    for t in range(warmup_steps + burst_steps):
        if t < warmup_steps:
            s = s_start
            phase = "uniform_warmup"
        else:
            s = s_burst
            phase = f"zipf_burst_s{s_burst:.1f}"
        probs = _zipf_probs(cfg.num_experts, s, perm)
        loads = _sample_loads(cfg.total_token_assignments, probs, rng)
        steps.append(WorkloadStep(step_idx=t, phase=phase, zipf_s=s, expert_loads=loads))
    return steps


def generate_domain_shift_trace(
    cfg: ClusterConfig,
    steps_per_phase: int = 18,
    seed: int = 42,
) -> list[WorkloadStep]:
    """Multi-phase domain shift: Uniform -> Code (s=1.35) -> Math (s=1.50) -> Multilingual (s=1.60).

    Each domain concentrates hot experts on a disjoint subset of GPUs/experts to stress
    both static EPLB staleness and live elastic replica migration.
    """
    rng = np.random.default_rng(seed)
    E = cfg.num_experts
    base_idx = np.arange(E)
    perm_uniform = rng.permutation(E)
    perm_code = np.roll(base_idx, 0)
    perm_math = np.roll(base_idx, E // 3)
    perm_multi = np.roll(base_idx, (2 * E) // 3)

    phases = [
        ("uniform", 0.0, perm_uniform, 8),
        ("code", 1.35, perm_code, steps_per_phase),
        ("math", 1.50, perm_math, steps_per_phase),
        ("multilingual", 1.60, perm_multi, steps_per_phase),
    ]

    steps: list[WorkloadStep] = []
    t = 0
    for phase_name, s, perm, n_steps in phases:
        probs = _zipf_probs(E, s, perm)
        for _ in range(n_steps):
            loads = _sample_loads(cfg.total_token_assignments, probs, rng)
            steps.append(WorkloadStep(step_idx=t, phase=phase_name, zipf_s=s, expert_loads=loads))
            t += 1
    return steps


def generate_noisy_oscillation_trace(
    cfg: ClusterConfig,
    num_steps: int = 48,
    seed: int = 42,
) -> list[WorkloadStep]:
    """Adversarial noisy micro-burst trace oscillating every step between two disjoint expert subsets.

    Uses moderate skew (s=0.65) alternating every 1 step so dwell time R = 1 < R_breakeven,
    exposing zero-hysteresis migration thrashing while ElasticEP-ShadowMig stays calm.
    """
    rng = np.random.default_rng(seed)
    E = cfg.num_experts
    perm_a = np.arange(E)
    perm_b = np.roll(np.arange(E), E // 2)

    steps: list[WorkloadStep] = []
    for t in range(num_steps):
        if t % 2 == 0:
            probs = _zipf_probs(E, 0.65, perm_a)
            phase = "microburst_A"
        else:
            probs = _zipf_probs(E, 0.65, perm_b)
            phase = "microburst_B"
        loads = _sample_loads(cfg.total_token_assignments, probs, rng)
        steps.append(WorkloadStep(step_idx=t, phase=phase, zipf_s=0.65, expert_loads=loads))
    return steps


def generate_zipf_sweep_step(
    cfg: ClusterConfig,
    s: float,
    seed: int = 42,
) -> list[WorkloadStep]:
    """Short stationary trace at a fixed Zipf exponent s for sweeping s in [0.0, 1.6]."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(cfg.num_experts)
    probs = _zipf_probs(cfg.num_experts, s, perm)
    return [
        WorkloadStep(
            step_idx=t,
            phase=f"zipf_s{s:.2f}",
            zipf_s=s,
            expert_loads=_sample_loads(cfg.total_token_assignments, probs, rng),
        )
        for t in range(16)
    ]
