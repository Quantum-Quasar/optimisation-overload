"""Compute/latency model and deterministic math/code reasoning tree environment."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ComputeConfig:
    """Hardware compute & latency parameters for test-time tree search."""

    depth: int = 8  # Reasoning steps per trajectory
    t_gen_ms: float = 12.0  # Wall-clock ms to generate 1 reasoning step (128 tokens, 32B/70B model)
    c_gen_flops: float = 1.0  # Normalized FLOPs per generated step
    t_prm_ms: float = 0.8  # Cheap 7B neural PRM scoring latency per step (batched)
    c_prm_flops: float = 0.06  # Normalized FLOPs per PRM evaluation
    t_sym_ms: float = 60.0  # Heavy symbolic/unit-test verifier latency per synchronous call
    t_final_ms: float = 25.0  # Final-answer verifier latency per leaf
    async_overlap_frac: float = 0.75  # Fraction of batched async symbolic latency hidden behind GPU gen
    batch_amort_floor: float = 0.25  # Batched symbolic verifier scales as t_sym * (0.25 + 0.75 / B)

    def batched_sym_ms(self, batch_size: int, async_overlap: bool = False) -> float:
        """Wall-clock latency (ms) for verifying `batch_size` steps in one symbolic batch."""
        if batch_size <= 0:
            return 0.0
        # Sublinear batching across multi-core CPU worker pool (e.g., 16-32 Lean/Python workers)
        raw_ms = self.t_sym_ms * (self.batch_amort_floor * math.ceil(batch_size / 8.0) + (1.0 - self.batch_amort_floor))
        if async_overlap:
            return raw_ms * (1.0 - self.async_overlap_frac)
        return raw_ms

    def theoretical_latency_wall_ms(self, survival_rate: float, remaining_steps: float) -> float:
        """Exact analytical crossover t_v* = (1 - p) * R * t_gen (matching Lean 4 Theorem 4/5)."""
        return (1.0 - survival_rate) * remaining_steps * self.t_gen_ms


@dataclass(frozen=True)
class ProblemConfig:
    """Distribution parameters for math/code reasoning trees."""

    p_step_valid: float = 0.45  # Probability a generated child of a valid node is formally valid
    prm_sigma: float = 0.20  # Neural PRM Gaussian score noise std
    ood_hack_rate: float = 0.0  # Fraction of invalid steps that are fluent reward-hacking traps
    ood_hack_bias: float = 0.65  # Spurious PRM score boost on reward-hacking traps
    domain: str = "math_code_id"


@dataclass
class StepNode:
    """Single node in a reasoning search tree."""

    depth: int
    is_valid: bool  # Ground-truth formal validity of the prefix up to this node
    is_hack_trap: bool  # Fluent invalid step that fools neural PRM
    prm_score: float  # Noisy neural PRM step score
    cum_prm_score: float  # Cumulative PRM score along path
    sym_verified: bool = False  # Whether sound symbolic verifier has checked this node
    sym_passed: bool = True  # Result of symbolic verifier (always True if is_valid, by soundness)


def expand_node(
    parent: StepNode,
    branching_k: int,
    p_cfg: ProblemConfig,
    rng: np.random.Generator,
) -> list[StepNode]:
    """Generate `branching_k` child reasoning steps from `parent`."""
    children: list[StepNode] = []
    # Draw valid/invalid outcomes: if parent is invalid, all children remain formally invalid
    if parent.is_valid:
        valid_flags = rng.random(branching_k) < p_cfg.p_step_valid
    else:
        valid_flags = np.zeros(branching_k, dtype=bool)

    hack_draws = rng.random(branching_k) < p_cfg.ood_hack_rate
    noise = rng.normal(0.0, p_cfg.prm_sigma, size=branching_k)

    for i in range(branching_k):
        is_val = bool(valid_flags[i])
        is_hack = (not is_val) and bool(hack_draws[i])
        # Ground-truth mean PRM score: valid ~ 0.72, normal invalid ~ 0.35, reward-hack trap ~ 0.35 + bias
        base_mu = 0.72 if is_val else (0.35 + (p_cfg.ood_hack_bias if is_hack else 0.0))
        score = float(base_mu + noise[i])
        children.append(
            StepNode(
                depth=parent.depth + 1,
                is_valid=is_val,
                is_hack_trap=is_hack,
                prm_score=score,
                cum_prm_score=parent.cum_prm_score + score,
            )
        )
    return children


def symbolic_verify_node(node: StepNode) -> bool:
    """Sound formal/symbolic verifier: 0 false negatives (if node.is_valid -> always True)."""
    node.sym_verified = True
    node.sym_passed = node.is_valid
    return node.sym_passed
