"""Discrete correlated-token unmasking & coherence simulator for Masked Diffusion LLMs.

Generates a sequence-level ground-truth dependency graph of length `gen_len` (identical
across all block sizes and decoders for apples-to-apples comparison):
  - Low-entropy independent tokens (syntactic/boilerplate spans, p_max in [0.84, 0.98])
  - High-entropy strongly-coupled adjacent token pairs `(i, i+1)` (entity/API/semantic
    choices with uniform 50/50 marginals prior to conditioning, collapsing to p=0.99 once
    either partner unmasks)

Evaluates:
  - `BlockDiff-EntRemask`: Confidence-threshold parallel unmasking (`p >= tau_unmask`),
    non-adjacent independent-set symmetry breaking on high-entropy spans (never unmasking
    both halves of an adjacent coupled pair simultaneously), and bounded low-confidence
    remask guard (`p_cond < tau_remask`, `max_remasks_per_pos = 1`).
  - Greedy unguarded parallel unmasking (Graveyard G2: ~45-50% coherence violation).
  - Too-small block size `B_blk = 4` (Graveyard G3: parallelism capped <= 2.0 tok/step).
  - Unbounded remasking without budget cap (Graveyard G4: oscillation / non-termination).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class BlockTraceStats:
    """Discrete unmasking trajectory statistics over a generated sequence."""

    total_tokens: int
    block_size: int
    total_steps: int
    total_remasks: int
    effective_k: float
    coupled_pairs: int
    coherence_violations: int
    coherence_violation_rate: float
    terminated_cleanly: bool


def _binary_entropy(p: float) -> float:
    p_c = min(max(p, 1e-12), 1.0 - 1e-12)
    return -(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))


def _build_sequence_graph(
    gen_len: int, pair_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Build sequence-level adjacent coupled pairs and base token confidences.

    Independent of `block_size`, ensuring fair apples-to-apples block-size sweeps.
    """
    rng = np.random.default_rng(seed)
    base_conf = rng.uniform(0.84, 0.98, size=gen_len)
    partner = np.full(gen_len, -1, dtype=np.int64)
    pairs: list[tuple[int, int]] = []

    # Place adjacent coupled pairs (2m, 2m+1) uniformly across the sequence
    num_slots = gen_len // 2
    n_pairs = int(round(num_slots * pair_fraction))
    n_pairs = min(max(n_pairs, 0), num_slots)
    chosen_slots = sorted(int(s) for s in rng.choice(num_slots, size=n_pairs, replace=False))
    for s in chosen_slots:
        a, b = 2 * s, 2 * s + 1
        partner[a] = b
        partner[b] = a
        base_conf[a] = 0.50
        base_conf[b] = 0.50
        pairs.append((a, b))
    return partner, base_conf, pairs


def simulate_block_diffusion_trajectory(
    gen_len: int = 512,
    block_size: int = 64,
    pair_fraction: float = 0.25,
    mode: str = "ent_remask",
    fixed_k: int = 8,
    tau_unmask: float = 0.80,
    tau_remask: float = 0.55,
    max_remasks_per_pos: int = 1,
    k_max: int = 16,
    seed: int = 42,
) -> BlockTraceStats:
    """Simulate block-by-block discrete parallel unmasking on a fixed sequence graph."""
    if gen_len % block_size != 0:
        raise ValueError("gen_len must be divisible by block_size")

    partner, base_conf, pairs = _build_sequence_graph(gen_len, pair_fraction, seed)
    rng = np.random.default_rng(seed + 997)
    num_blocks = gen_len // block_size

    state = np.full(gen_len, -1, dtype=np.int64)
    remask_counts = np.zeros(gen_len, dtype=np.int64)

    total_steps = 0
    total_remasks = 0
    terminated_cleanly = True

    for blk in range(num_blocks):
        b0 = blk * block_size
        b1 = b0 + block_size
        max_steps_guard = block_size * 6 if mode == "unbounded_remask" else block_size * 3
        step_in_block = 0

        while np.any(state[b0:b1] == -1):
            step_in_block += 1
            total_steps += 1
            if step_in_block > max_steps_guard:
                terminated_cleanly = False
                for pos in range(b0, b1):
                    if state[pos] == -1:
                        state[pos] = int(rng.integers(0, 2))
                break

            # Compute conditional confidence p_max and preferred value inside active block
            p_max = np.empty(block_size, dtype=np.float64)
            pref = np.zeros(block_size, dtype=np.int64)
            for local_i in range(block_size):
                pos = b0 + local_i
                q = int(partner[pos])
                if q == -1:
                    p_max[local_i] = base_conf[pos]
                    pref[local_i] = 0
                elif state[q] == -1:
                    p_max[local_i] = 0.50
                    pref[local_i] = int(rng.integers(0, 2))
                else:
                    p_max[local_i] = 0.99
                    pref[local_i] = int(state[q])

            masked_local = [i for i in range(block_size) if state[b0 + i] == -1]

            if mode == "greedy_parallel":
                # Blindly unmask fixed_k tokens simultaneously (ignoring entropy coupling)
                order = sorted(masked_local, key=lambda i: (-p_max[i], i))
                chosen_local = order[: min(fixed_k, len(order))]
                # Simultaneous parallel sampling from current marginals (before updating state)
                sampled: list[tuple[int, int]] = []
                for li in chosen_local:
                    pos = b0 + li
                    q = int(partner[pos])
                    if q != -1 and state[q] == -1:
                        val = int(rng.integers(0, 2))
                    else:
                        val = int(pref[li]) if rng.random() < p_max[li] else 1 - int(pref[li])
                    sampled.append((pos, val))
                for pos, val in sampled:
                    state[pos] = val

            elif mode == "ent_remask":
                # Guard 1: Confidence-gated parallel unmasking (p >= tau_unmask)
                confident = [i for i in masked_local if p_max[i] >= tau_unmask]
                confident.sort(key=lambda i: (-p_max[i], i))
                if confident:
                    chosen_local = confident[:k_max]
                else:
                    # Symmetry breaker: select non-adjacent independent anchors
                    # (stride >= 2, capped so high-entropy spans stay conservative)
                    chosen_local = []
                    # Cap parallel anchors on high-entropy spans to preserve long-range coherence
                    anchor_cap = max(1, min(4, block_size // 16))
                    for li in sorted(masked_local, key=lambda i: (_binary_entropy(p_max[i]), i)):
                        if all(abs(li - prev) >= 2 for prev in chosen_local):
                            chosen_local.append(li)
                            if len(chosen_local) >= anchor_cap:
                                break

                sampled_er: list[tuple[int, int]] = []
                for li in chosen_local:
                    pos = b0 + li
                    q = int(partner[pos])
                    if q != -1 and state[q] == -1:
                        val = int(rng.integers(0, 2))
                    else:
                        val = int(pref[li]) if rng.random() < p_max[li] else 1 - int(pref[li])
                    sampled_er.append((pos, val))
                for pos, val in sampled_er:
                    state[pos] = val

                # Guard 2: Bounded low-confidence remask guard
                for li in range(block_size):
                    pos = b0 + li
                    if state[pos] == -1 or remask_counts[pos] >= max_remasks_per_pos:
                        continue
                    q = int(partner[pos])
                    if q != -1 and state[q] != -1:
                        cond_p = 0.99 if state[pos] == state[q] else 0.01
                        if cond_p < tau_remask:
                            state[pos] = -1
                            remask_counts[pos] += 1
                            total_remasks += 1
                            break

            elif mode == "unbounded_remask":
                confident = [i for i in masked_local if p_max[i] >= tau_unmask]
                chosen_local = confident[:k_max] if confident else [masked_local[0]]
                for li in chosen_local:
                    state[b0 + li] = int(rng.integers(0, 2))
                for li in range(block_size):
                    pos = b0 + li
                    if state[pos] != -1 and base_conf[pos] < tau_remask:
                        state[pos] = -1
                        total_remasks += 1
            else:
                raise ValueError(f"Unknown mode: {mode}")

    total_violations = sum(1 for a, b in pairs if state[a] != state[b])
    viol_rate = float(total_violations) / float(max(1, len(pairs)))
    eff_k = float(gen_len) / float(max(1, total_steps))
    return BlockTraceStats(
        total_tokens=gen_len,
        block_size=block_size,
        total_steps=total_steps,
        total_remasks=total_remasks,
        effective_k=eff_k,
        coupled_pairs=len(pairs),
        coherence_violations=total_violations,
        coherence_violation_rate=viol_rate,
        terminated_cleanly=terminated_cleanly,
    )
