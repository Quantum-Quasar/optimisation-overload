"""Deterministic collective workload generators for 100K-GPU cluster evaluation.

Provides:
  1. Dense AllReduce message-size sweeps (`0.25 MB` .. `512 MB`).
  2. Mixed 100K-GPU LLM training collective streams combining latency-bound small
     AllReduces (`0.25..4 MB`: grad-norm, loss, router metadata) and bandwidth-bound
     large DP/FSDP AllReduces (`64..512 MB`).
  3. Sparse MoE Expert-Parallel AllToAll demand matrices with controllable Zipfian
     expert skew (`alpha in [0.0, 1.6]`) and epoch-level demand locality.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CollectiveOp:
    """Single collective operation in a training stream."""

    op_id: int
    epoch_id: int
    step_in_epoch: int
    collective_type: str  # "allreduce" or "alltoall"
    message_mb: float
    regime_tag: str  # "small_latency", "medium_bucket", "large_bw", "moe_alltoall"


@dataclass(frozen=True)
class MoEEpochWorkload:
    """Sparse MoE AllToAll traffic matrix for one epoch of `steps_in_epoch` steps."""

    epoch_id: int
    steps_in_epoch: int
    num_ep_pods: int
    message_mb_per_gpu: float
    skew_alpha: float
    demand_matrix_mb: np.ndarray  # shape (num_ep_pods, num_ep_pods), zero diagonal


def generate_mixed_training_stream(
    num_epochs: int = 10,
    steps_per_epoch: int = 20,
    seed: int = 42,
) -> list[CollectiveOp]:
    """Generate a deterministic 100K-GPU LLM training collective stream.

    Each training step emits:
      - 3 small latency-bound AllReduces (grad-norm, loss sync, router aux): 0.25..2.0 MB
      - 1 medium AllReduce bucket (embedding/norm/aux): 8.0..16.0 MB
      - 2 large bandwidth-bound DP/FSDP gradient AllReduces: 128.0..384.0 MB
    """
    rng = np.random.default_rng(seed)
    ops: list[CollectiveOp] = []
    op_id = 0
    small_choices = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float64)
    med_choices = np.array([8.0, 12.0, 16.0], dtype=np.float64)
    large_choices = np.array([128.0, 192.0, 256.0, 384.0], dtype=np.float64)

    for epoch in range(num_epochs):
        for step in range(steps_per_epoch):
            for _ in range(3):
                ops.append(
                    CollectiveOp(
                        op_id=op_id,
                        epoch_id=epoch,
                        step_in_epoch=step,
                        collective_type="allreduce",
                        message_mb=float(rng.choice(small_choices)),
                        regime_tag="small_latency",
                    )
                )
                op_id += 1
            ops.append(
                CollectiveOp(
                    op_id=op_id,
                    epoch_id=epoch,
                    step_in_epoch=step,
                    collective_type="allreduce",
                    message_mb=float(rng.choice(med_choices)),
                    regime_tag="medium_bucket",
                )
            )
            op_id += 1
            for _ in range(2):
                ops.append(
                    CollectiveOp(
                        op_id=op_id,
                        epoch_id=epoch,
                        step_in_epoch=step,
                        collective_type="allreduce",
                        message_mb=float(rng.choice(large_choices)),
                        regime_tag="large_bw",
                    )
                )
                op_id += 1
    return ops


def generate_sparse_moe_workload(
    num_ep_pods: int = 64,
    num_epochs: int = 6,
    steps_per_epoch: int = 20,
    message_mb_per_gpu: float = 64.0,
    skew_alpha: float = 1.3,
    seed: int = 101,
) -> list[MoEEpochWorkload]:
    """Generate deterministic Sparse MoE AllToAll traffic matrices across epochs.

    Each source pod sends `message_mb_per_gpu` (per GPU) distributed across destination
    expert pods according to a Zipfian popularity distribution with exponent `skew_alpha`
    plus a per-epoch random permutation of hot expert pods (capturing epoch-level routing
    drift while staying stable within each `steps_per_epoch` window).
    """
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_ep_pods, dtype=np.float64)
    if skew_alpha <= 0.0:
        base_probs = np.ones_like(ranks) / float(len(ranks))
    else:
        weights = 1.0 / np.power(ranks, skew_alpha)
        base_probs = weights / np.sum(weights)

    epochs: list[MoEEpochWorkload] = []
    for epoch in range(num_epochs):
        hot_order = rng.permutation(num_ep_pods)
        mat = np.zeros((num_ep_pods, num_ep_pods), dtype=np.float64)
        for src in range(num_ep_pods):
            # Exclude self from destination list while preserving global hot-expert skew
            dsts = [int(d) for d in hot_order if int(d) != src]
            # Slight source-specific jitter (+/- 10%) for realistic token batching
            jitter = rng.uniform(0.90, 1.10, size=len(dsts))
            probs = base_probs * jitter
            probs /= np.sum(probs)
            mat[src, dsts] = message_mb_per_gpu * probs
        epochs.append(
            MoEEpochWorkload(
                epoch_id=epoch,
                steps_in_epoch=steps_per_epoch,
                num_ep_pods=num_ep_pods,
                message_mb_per_gpu=message_mb_per_gpu,
                skew_alpha=skew_alpha,
                demand_matrix_mb=mat,
            )
        )
    return epochs
