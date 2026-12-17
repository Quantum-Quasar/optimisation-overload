"""Deterministic benchmarks for Continuous Latent Reasoning vs. Explicit CoT.

Implements two complementary reasoning benchmarks:
1. ProsQA-style DAG Reachability with Branching Distractors:
   - Directed acyclic graph with N nodes, source s, depth D, branching factor b.
   - Contains (b-1) deceptive distractor subtrees that match valid local transitions
     for D-1 hops before hitting dead ends, plus a unique valid path to one of two
     candidate leaf targets (t_pos vs t_neg).
   - Tests BFS superposition (Coconut latent state holding multiple frontier nodes)
     vs. greedy single-path explicit CoT (which must commit at hop 1 before seeing
     dead ends) and DFS-backtracking CoT (accurate but O(b^D) tokens).

2. Multi-Step Modular Arithmetic & Carry-Chain Propagation:
   - Sequential state update x_{t+1} = (a_t * x_t + b_t + carry_t) mod M across
     horizons K in {1, 2, 4, 8, 16, 32}, plus binary/base-B multi-digit carry chains.
   - Tests error-correction of discrete quantization (CoT argmax snaps noisy states
     to exact symbols) vs. continuous latent drift (uncorrected perturbations grow
     exponentially with positive Lyapunov exponent).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class DAGInstance:
    """Single ProsQA-style DAG reachability instance."""

    num_nodes: int
    depth: int
    branching: int
    source: int
    target_pos: int
    target_neg: int
    # Adjacency matrix A[u, v] = 1 iff directed edge u -> v exists
    adj: np.ndarray
    # Unique ground-truth path from source to target_pos (length depth + 1)
    true_path: Tuple[int, ...]
    # Dead-end distractor paths branching off the source (each length depth)
    distractor_paths: Tuple[Tuple[int, ...], ...]
    # Binary label: 0 if candidate_0 is reachable, 1 if candidate_1 is reachable
    candidates: Tuple[int, int]
    label: int


def generate_prosqa_dag_dataset(
    num_samples: int = 400,
    num_nodes: int = 16,
    depth: int = 4,
    branching: int = 3,
    seed: int = 42,
) -> List[DAGInstance]:
    """Generate deterministic ProsQA-style DAGs with deceptive branching distractors.

    Every graph has:
    - A source node s.
    - `branching` disjoint branches leaving s.
    - Exactly 1 branch reaches `target_pos` at hop `depth`.
    - The other `branching - 1` branches are deceptive distractors of length `depth - 1`
      (they look locally identical to the valid branch until the final hop, where they
      terminate at dead ends instead of reaching `target_pos` or `target_neg`).
    - `target_neg` is an unreachable distractor leaf (or attached to an unrelated root)
      so the model must determine which of `(cand_0, cand_1)` is reachable from `s`.
    """
    rng = np.random.default_rng(seed)
    min_nodes_needed = 1 + branching * (depth - 1) + 2  # source + intermediates + pos + neg
    if num_nodes < min_nodes_needed:
        raise ValueError(
            f"num_nodes={num_nodes} too small for depth={depth}, branching={branching} "
            f"(need >= {min_nodes_needed})"
        )

    instances: List[DAGInstance] = []
    for _ in range(num_samples):
        perm = rng.permutation(num_nodes)
        ptr = 0
        source = int(perm[ptr])
        ptr += 1

        adj = np.zeros((num_nodes, num_nodes), dtype=np.float64)

        # Build `branching` branches of intermediate nodes of length (depth - 1)
        # Branch 0 will connect to target_pos at the final hop; others stop at dead ends.
        branches: List[List[int]] = []
        for _b in range(branching):
            chain = [source]
            for _h in range(depth - 1):
                nxt = int(perm[ptr])
                ptr += 1
                adj[chain[-1], nxt] = 1.0
                chain.append(nxt)
            branches.append(chain)

        target_pos = int(perm[ptr])
        ptr += 1
        target_neg = int(perm[ptr])
        ptr += 1

        # Connect winning branch (randomly chosen index so position carries no cue)
        win_idx = int(rng.integers(0, branching))
        adj[branches[win_idx][-1], target_pos] = 1.0
        true_path = tuple(branches[win_idx] + [target_pos])
        distractor_paths = tuple(
            tuple(branches[i]) for i in range(branching) if i != win_idx
        )

        # Add an unreachable distractor edge into target_neg from an unused node if available
        if ptr < num_nodes:
            unrelated = int(perm[ptr])
            adj[unrelated, target_neg] = 1.0

        # Randomize candidate order (0 or 1)
        if rng.random() < 0.5:
            candidates = (target_pos, target_neg)
            label = 0
        else:
            candidates = (target_neg, target_pos)
            label = 1

        instances.append(
            DAGInstance(
                num_nodes=num_nodes,
                depth=depth,
                branching=branching,
                source=source,
                target_pos=target_pos,
                target_neg=target_neg,
                adj=adj,
                true_path=true_path,
                distractor_paths=distractor_paths,
                candidates=candidates,
                label=label,
            )
        )
    return instances


def verify_dag_reachability(adj: np.ndarray, source: int, target: int, max_hops: int) -> bool:
    """Exact boolean BFS reachability check up to `max_hops`."""
    frontier = np.zeros(adj.shape[0], dtype=np.float64)
    frontier[source] = 1.0
    for _ in range(max_hops):
        frontier = (frontier @ adj > 0.5).astype(np.float64)
        if frontier[target] > 0.5:
            return True
    return False


@dataclass(frozen=True)
class ModularChainInstance:
    """Multi-step modular arithmetic chain x_{t+1} = (a_t * x_t + b_t) mod M."""

    modulus: int
    horizon: int
    x0: int
    a_seq: np.ndarray  # shape (horizon,)
    b_seq: np.ndarray  # shape (horizon,)
    states: np.ndarray  # shape (horizon + 1,), states[0] = x0, states[horizon] = answer


def generate_modular_chain_dataset(
    num_samples: int = 400,
    modulus: int = 16,
    horizon: int = 8,
    seed: int = 123,
) -> List[ModularChainInstance]:
    """Generate deterministic multi-step modular arithmetic / carry-chain problems.

    Uses odd multipliers a_t (coprime to power-of-2 modulus M=16) so every step is a
    bijective permutation with maximal sensitivity (a single-bit error at step t
    flips the final answer with high probability, mimicking arithmetic carry chains).
    """
    rng = np.random.default_rng(seed)
    odd_multipliers = np.array([a for a in range(1, modulus) if np.gcd(a, modulus) == 1])
    instances: List[ModularChainInstance] = []
    for _ in range(num_samples):
        x0 = int(rng.integers(0, modulus))
        a_seq = rng.choice(odd_multipliers, size=horizon)
        b_seq = rng.integers(0, modulus, size=horizon)
        states = np.zeros(horizon + 1, dtype=np.int64)
        states[0] = x0
        for t in range(horizon):
            states[t + 1] = (int(a_seq[t]) * int(states[t]) + int(b_seq[t])) % modulus
        instances.append(
            ModularChainInstance(
                modulus=modulus,
                horizon=horizon,
                x0=x0,
                a_seq=a_seq,
                b_seq=b_seq,
                states=states,
            )
        )
    return instances
