"""DeepSpeed ZeRO-3 Partitioned Parameter Gather-Compute-Release & Reduce-Scatter Simulator.

Implements a full multi-rank (N_d = 4, 8) multi-layer MLP training simulator comparing:
  - Stage 0: Replicated DDP (16 * Psi bytes/rank, 2 * (N_d-1)/N_d * Psi comm)
  - Stage 1: ZeRO-1 Optimizer State Partitioning ((4 + 12/N_d) * Psi bytes/rank, 1.0x DDP comm)
  - Stage 2: ZeRO-2 + Gradient Partitioning ((2 + 14/N_d) * Psi bytes/rank, 1.0x DDP comm)
  - Stage 3: ZeRO-3 Full Parameter + Gradient + Optimizer Partitioning with Layerwise
             AllGather -> Compute -> Release + ReduceScatter ((16/N_d) * Psi persistent
             bytes/rank + transient active-layer buffer, exact 1.5x DDP comm).

Also models:
  - Non-divisible parameter tensor sharding with exact padding & unpadding.
  - Exact FP64 equivalence (< 1e-12) between Replicated DDP and ZeRO-3 across multi-step AdamW.
  - Blocking vs 1-layer async-prefetched AllGather overlap latency model.
  - Graveyard ablation: FP16-only updates without sharded FP32 master weights (precision underflow).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Sharding / Collective Primitives (Exact Simulation with Padding Support)
# ---------------------------------------------------------------------------

def shard_tensor(vec: np.ndarray, world_size: int) -> Tuple[List[np.ndarray], int]:
    """Partition a 1D tensor evenly across `world_size` ranks, zero-padding if needed."""
    n = vec.shape[0]
    shard_size = (n + world_size - 1) // world_size
    padded_len = shard_size * world_size
    if padded_len > n:
        padded = np.zeros(padded_len, dtype=vec.dtype)
        padded[:n] = vec
    else:
        padded = vec.copy()
    shards = [padded[r * shard_size : (r + 1) * shard_size].copy() for r in range(world_size)]
    return shards, n


def all_gather_shards(shards: List[np.ndarray], orig_len: int) -> np.ndarray:
    """Exact Ring AllGather: concatenate shards across all ranks and trim padding."""
    return np.concatenate(shards, axis=0)[:orig_len].copy()


def reduce_scatter_grads(
    per_rank_full_grads: List[np.ndarray],
    world_size: int,
    average: bool = True,
) -> List[np.ndarray]:
    """Exact Ring ReduceScatter: sum (or average) full gradients across ranks and return
    only rank r's shard to rank r."""
    n = per_rank_full_grads[0].shape[0]
    shard_size = (n + world_size - 1) // world_size
    padded_len = shard_size * world_size

    acc = np.zeros(padded_len, dtype=np.float64)
    for g in per_rank_full_grads:
        acc[:n] += g
    if average:
        acc /= float(world_size)

    return [acc[r * shard_size : (r + 1) * shard_size].copy() for r in range(world_size)]


def ring_all_reduce(per_rank_full_grads: List[np.ndarray], average: bool = True) -> np.ndarray:
    """Exact Ring AllReduce across all ranks."""
    acc = np.zeros_like(per_rank_full_grads[0], dtype=np.float64)
    for g in per_rank_full_grads:
        acc += g
    if average:
        acc /= float(len(per_rank_full_grads))
    return acc


def ring_comm_elements(num_elems: int, world_size: int, kind: str) -> float:
    """Exact per-rank ring collective communication volume in elements."""
    factor = (world_size - 1) / float(world_size)
    if kind in ("all_gather", "reduce_scatter"):
        return factor * num_elems
    if kind == "all_reduce":
        return 2.0 * factor * num_elems
    raise ValueError(f"Unknown collective kind: {kind}")


# ---------------------------------------------------------------------------
# Multi-Layer MLP Model Definition
# ---------------------------------------------------------------------------

@dataclass
class LayerSpec:
    in_dim: int
    out_dim: int

    @property
    def num_w(self) -> int:
        return self.in_dim * self.out_dim

    @property
    def num_b(self) -> int:
        return self.out_dim

    @property
    def num_params(self) -> int:
        return self.num_w + self.num_b


def init_mlp_params(layer_specs: List[LayerSpec], seed: int = 42) -> List[np.ndarray]:
    """Initialize flat parameter vectors [vec(W_l) || b_l] per layer deterministically."""
    rng = np.random.default_rng(seed)
    params: List[np.ndarray] = []
    for spec in layer_specs:
        w = rng.standard_normal(spec.num_w).astype(np.float64) * np.sqrt(2.0 / spec.in_dim)
        b = np.zeros(spec.num_b, dtype=np.float64)
        params.append(np.concatenate([w, b]))
    return params


def _unpack_layer(flat_p: np.ndarray, spec: LayerSpec) -> Tuple[np.ndarray, np.ndarray]:
    W = flat_p[: spec.num_w].reshape(spec.in_dim, spec.out_dim)
    b = flat_p[spec.num_w :]
    return W, b


def _layer_forward(x: np.ndarray, flat_p: np.ndarray, spec: LayerSpec, is_last: bool) -> Tuple[np.ndarray, np.ndarray]:
    W, b = _unpack_layer(flat_p, spec)
    z = x @ W + b
    a = z if is_last else np.maximum(z, 0.0)
    return z, a


def _layer_backward(
    dout: np.ndarray,
    x_in: np.ndarray,
    z_pre: np.ndarray,
    flat_p: np.ndarray,
    spec: LayerSpec,
    is_last: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    W, _ = _unpack_layer(flat_p, spec)
    dz = dout if is_last else dout * (z_pre > 0.0)
    dW = x_in.T @ dz
    db = np.sum(dz, axis=0)
    dx = dz @ W.T
    grad_flat = np.concatenate([dW.ravel(), db])
    return dx, grad_flat


def adamw_step_inplace(
    w: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    step: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
) -> None:
    """Exact elementwise AdamW update on a full tensor (DDP) or local shard (ZeRO-3)."""
    m *= beta1
    m += (1.0 - beta1) * g
    v *= beta2
    v += (1.0 - beta2) * (g * g)
    m_hat = m / (1.0 - beta1 ** step)
    v_hat = v / (1.0 - beta2 ** step)
    w *= (1.0 - lr * weight_decay)
    w -= lr * m_hat / (np.sqrt(v_hat) + eps)


# ---------------------------------------------------------------------------
# Replicated DDP vs DeepSpeed ZeRO-3 Training Loops
# ---------------------------------------------------------------------------

@dataclass
class TrainRunResult:
    stage: str
    world_size: int
    total_params: int
    losses: List[float]
    final_params: List[np.ndarray]
    # Mixed-precision (16 B/param model state) analytical + tracked peak memory per rank (bytes)
    persistent_mem_bytes_per_rank: float
    peak_mem_bytes_per_rank: float
    # Ring communication volume per rank per step (elements)
    comm_elems_per_rank_per_step: float
    # Prefetch overlap step time model (ms)
    blocking_step_ms: float
    prefetched_step_ms: float


def run_ddp_training(
    layer_specs: List[LayerSpec],
    init_params: List[np.ndarray],
    batches: List[List[Tuple[np.ndarray, np.ndarray]]],
    world_size: int,
    lr: float = 1e-3,
) -> TrainRunResult:
    """Replicated DDP baseline: every rank holds full params, grads, and AdamW states."""
    L = len(layer_specs)
    total_params = sum(s.num_params for s in layer_specs)

    # Replicated state on rank 0 (identical across all ranks after AllReduce)
    params = [p.copy() for p in init_params]
    m_state = [np.zeros_like(p) for p in init_params]
    v_state = [np.zeros_like(p) for p in init_params]

    losses: List[float] = []
    comm_per_step = 0.0

    for step_idx, step_rank_batches in enumerate(batches, start=1):
        rank_grads: List[List[np.ndarray]] = [[] for _ in range(L)]
        step_loss = 0.0

        for r in range(world_size):
            x, y = step_rank_batches[r]
            # Forward
            xs = [x]
            zs = []
            cur = x
            for l in range(L):
                z, cur = _layer_forward(cur, params[l], layer_specs[l], is_last=(l == L - 1))
                zs.append(z)
                xs.append(cur)
            diff = cur - y
            step_loss += 0.5 * float(np.mean(diff * diff))
            dout = diff / float(diff.size)
            # Backward
            for l in range(L - 1, -1, -1):
                dout, g_l = _layer_backward(
                    dout, xs[l], zs[l], params[l], layer_specs[l], is_last=(l == L - 1)
                )
                rank_grads[l].append(g_l)

        losses.append(step_loss / float(world_size))

        # Global Ring AllReduce + replicated AdamW update
        step_comm = 0.0
        for l in range(L):
            g_avg = ring_all_reduce(rank_grads[l], average=True)
            step_comm += ring_comm_elements(layer_specs[l].num_params, world_size, "all_reduce")
            adamw_step_inplace(params[l], m_state[l], v_state[l], g_avg, step=step_idx, lr=lr)
        comm_per_step = step_comm

    persistent_bytes = 16.0 * total_params
    peak_bytes = persistent_bytes  # All params, grads, and optimizer states stay resident

    # Simple analytical compute + comm step time model (e.g., 50 GB/s ring BW, 2B FP16 comm)
    comm_ms = (comm_per_step * 2.0) / (50e9) * 1e3
    comp_ms = 2.0 * comm_ms  # compute-bound reference baseline
    return TrainRunResult(
        stage="DDP (Stage 0)",
        world_size=world_size,
        total_params=total_params,
        losses=losses,
        final_params=params,
        persistent_mem_bytes_per_rank=persistent_bytes,
        peak_mem_bytes_per_rank=peak_bytes,
        comm_elems_per_rank_per_step=comm_per_step,
        blocking_step_ms=comp_ms + comm_ms,
        prefetched_step_ms=max(comp_ms, comm_ms),
    )


def run_zero3_training(
    layer_specs: List[LayerSpec],
    init_params: List[np.ndarray],
    batches: List[List[Tuple[np.ndarray, np.ndarray]]],
    world_size: int,
    lr: float = 1e-3,
) -> TrainRunResult:
    """DeepSpeed ZeRO-3: full parameter, gradient, and optimizer partitioning with
    layerwise AllGather -> Compute -> Release and ReduceScatter."""
    L = len(layer_specs)
    total_params = sum(s.num_params for s in layer_specs)

    # Partition each layer's FP32 master params and AdamW states across `world_size` ranks
    param_shards: List[List[np.ndarray]] = []
    m_shards: List[List[np.ndarray]] = []
    v_shards: List[List[np.ndarray]] = []
    orig_lens: List[int] = []
    padded_total_elems = 0

    for l in range(L):
        shards, orig_n = shard_tensor(init_params[l], world_size)
        param_shards.append(shards)
        m_shards.append([np.zeros_like(s) for s in shards])
        v_shards.append([np.zeros_like(s) for s in shards])
        orig_lens.append(orig_n)
        padded_total_elems += shards[0].shape[0] * world_size

    # Track exact per-rank live & peak model-state memory (in mixed-precision bytes: 16B/param)
    # Persistent per-rank state:
    #   - sharded FP16 param: 2 B/elem
    #   - sharded FP16 grad:  2 B/elem
    #   - sharded FP32 master + m + v: 12 B/elem
    #   Total persistent = 16 * (padded_total_elems / world_size) bytes per rank.
    persistent_bytes = 16.0 * (padded_total_elems / float(world_size))
    live_bytes = persistent_bytes
    peak_bytes = live_bytes

    losses: List[float] = []
    comm_per_step = 0.0

    for step_idx, step_rank_batches in enumerate(batches, start=1):
        # Per-rank activation caches across layers
        rank_xs: List[List[np.ndarray]] = [[step_rank_batches[r][0]] for r in range(world_size)]
        rank_zs: List[List[np.ndarray]] = [[] for _ in range(world_size)]
        step_comm = 0.0

        # ---- FORWARD PASS: Layerwise AllGather -> Compute -> Release ----
        for l in range(L):
            # 1. AllGather layer l parameters (transient 2 B/param FP16 buffer)
            gathered_p = all_gather_shards(param_shards[l], orig_lens[l])
            step_comm += ring_comm_elements(layer_specs[l].num_params, world_size, "all_gather")
            transient_p_bytes = 2.0 * layer_specs[l].num_params
            live_bytes += transient_p_bytes
            peak_bytes = max(peak_bytes, live_bytes)

            # 2. Compute forward on all ranks using gathered layer l
            for r in range(world_size):
                z, a = _layer_forward(
                    rank_xs[r][-1], gathered_p, layer_specs[l], is_last=(l == L - 1)
                )
                rank_zs[r].append(z)
                rank_xs[r].append(a)

            # 3. Immediately release gathered layer l parameters!
            del gathered_p
            live_bytes -= transient_p_bytes

        # Compute loss & output gradient on each rank
        rank_douts: List[np.ndarray] = []
        step_loss = 0.0
        for r in range(world_size):
            _, y = step_rank_batches[r]
            pred = rank_xs[r][-1]
            diff = pred - y
            step_loss += 0.5 * float(np.mean(diff * diff))
            rank_douts.append(diff / float(diff.size))
        losses.append(step_loss / float(world_size))

        # ---- BACKWARD PASS: Layerwise AllGather -> Compute -> Release -> ReduceScatter ----
        grad_shards_per_layer: List[List[np.ndarray]] = [[] for _ in range(L)]
        for l in range(L - 1, -1, -1):
            # 1. Re-gather layer l parameters for backward
            gathered_p = all_gather_shards(param_shards[l], orig_lens[l])
            step_comm += ring_comm_elements(layer_specs[l].num_params, world_size, "all_gather")
            transient_p_bytes = 2.0 * layer_specs[l].num_params
            transient_g_bytes = 2.0 * layer_specs[l].num_params
            live_bytes += transient_p_bytes + transient_g_bytes
            peak_bytes = max(peak_bytes, live_bytes)

            # 2. Compute per-rank full layer-l gradient
            rank_full_grads_l: List[np.ndarray] = []
            for r in range(world_size):
                dx, g_l = _layer_backward(
                    rank_douts[r],
                    rank_xs[r][l],
                    rank_zs[r][l],
                    gathered_p,
                    layer_specs[l],
                    is_last=(l == L - 1),
                )
                rank_douts[r] = dx
                rank_full_grads_l.append(g_l)

            # 3. Release gathered layer-l parameters immediately
            del gathered_p
            live_bytes -= transient_p_bytes

            # 4. ReduceScatter layer-l gradients -> each rank retains ONLY its 1/N_d shard
            grad_shards_per_layer[l] = reduce_scatter_grads(
                rank_full_grads_l, world_size, average=True
            )
            step_comm += ring_comm_elements(layer_specs[l].num_params, world_size, "reduce_scatter")

            # 5. Release transient full gradient buffer
            del rank_full_grads_l
            live_bytes -= transient_g_bytes

        # ---- LOCAL OPTIMIZER STEP: Each rank updates ONLY its own 1/N_d shard ----
        for l in range(L):
            for r in range(world_size):
                adamw_step_inplace(
                    param_shards[l][r],
                    m_shards[l][r],
                    v_shards[l][r],
                    grad_shards_per_layer[l][r],
                    step=step_idx,
                    lr=lr,
                )
        comm_per_step = step_comm

    # Reconstruct final full parameters via AllGather solely for parity inspection
    final_params = [all_gather_shards(param_shards[l], orig_lens[l]) for l in range(L)]

    # Layerwise blocking vs 1-layer async-prefetched overlap timing model (50 GB/s ring BW)
    # Assume total compute per step = 2x DDP comm time, split proportionally across layers
    ddp_comm_elems = sum(
        ring_comm_elements(s.num_params, world_size, "all_reduce") for s in layer_specs
    )
    ddp_comm_ms = (ddp_comm_elems * 2.0) / (50e9) * 1e3
    total_comp_ms = 2.0 * ddp_comm_ms

    blocking_ms = 0.0
    prefetched_ms = 0.0
    for l in range(L):
        frac = layer_specs[l].num_params / float(total_params)
        t_comp_fwd = (total_comp_ms / 3.0) * frac
        t_comp_bwd = (2.0 * total_comp_ms / 3.0) * frac
        t_ag = (ring_comm_elements(layer_specs[l].num_params, world_size, "all_gather") * 2.0) / 50e9 * 1e3
        t_rs = (ring_comm_elements(layer_specs[l].num_params, world_size, "reduce_scatter") * 2.0) / 50e9 * 1e3
        # Blocking: serialize every AllGather & ReduceScatter with layer compute
        blocking_ms += (t_ag + t_comp_fwd) + (t_ag + t_comp_bwd + t_rs)
        # Prefetched: overlap next-layer AllGather with current compute, and prev ReduceScatter with bwd
        prefetched_ms += max(t_comp_fwd, t_ag) + max(t_comp_bwd, t_ag + t_rs)

    return TrainRunResult(
        stage="ZeRO-3 (Stage 3)",
        world_size=world_size,
        total_params=total_params,
        losses=losses,
        final_params=final_params,
        persistent_mem_bytes_per_rank=persistent_bytes,
        peak_mem_bytes_per_rank=peak_bytes,
        comm_elems_per_rank_per_step=comm_per_step,
        blocking_step_ms=blocking_ms,
        prefetched_step_ms=prefetched_ms,
    )


def analytical_stage_table(total_params: int, world_size: int) -> Dict[str, Tuple[float, float]]:
    """Return exact (persistent_bytes_per_rank, comm_elems_per_rank) for ZeRO Stages 0, 1, 2, 3."""
    psi = float(total_params)
    nd = float(world_size)
    ring_factor = (nd - 1.0) / nd
    return {
        "Stage 0 (DDP)": (16.0 * psi, 2.0 * ring_factor * psi),
        "Stage 1 (ZeRO-1)": ((4.0 + 12.0 / nd) * psi, 2.0 * ring_factor * psi),
        "Stage 2 (ZeRO-2)": ((2.0 + 14.0 / nd) * psi, 2.0 * ring_factor * psi),
        "Stage 3 (ZeRO-3)": ((16.0 / nd) * psi, 3.0 * ring_factor * psi),
    }


def fp16_no_master_underflow_ablation(
    lr: float = 1e-4, steps: int = 100, init_val: float = 1.0, grad_val: float = 0.5
) -> Tuple[float, float]:
    """Graveyard 3 ablation: FP16 weight updates without an FP32 sharded master copy
    completely stall (zero movement) when `lr * grad < eps_fp16 * |w|`, whereas FP32 master
    weights track exact progress."""
    w_fp16 = np.float16(init_val)
    w_fp32 = np.float32(init_val)
    for _ in range(steps):
        delta = lr * grad_val
        w_fp16 = np.float16(w_fp16 - np.float16(delta))
        w_fp32 = np.float32(w_fp32 - np.float32(delta))
    moved_fp16 = abs(float(w_fp16) - init_val)
    moved_fp32 = abs(float(w_fp32) - init_val)
    return moved_fp16, moved_fp32


def build_default_workload(
    world_size: int, num_steps: int = 5, batch_per_rank: int = 8, seed: int = 42
) -> Tuple[List[LayerSpec], List[np.ndarray], List[List[Tuple[np.ndarray, np.ndarray]]]]:
    """6-layer MLP with intentionally non-divisible dimensions to exercise padding/unpadding."""
    specs = [
        LayerSpec(129, 257),
        LayerSpec(257, 257),
        LayerSpec(257, 257),
        LayerSpec(257, 257),
        LayerSpec(257, 131),
        LayerSpec(131, 65),
    ]
    init_p = init_mlp_params(specs, seed=seed)
    rng = np.random.default_rng(seed + 100 + world_size)
    batches: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    for _ in range(num_steps):
        step_b = []
        for _ in range(world_size):
            x = rng.standard_normal((batch_per_rank, specs[0].in_dim)).astype(np.float64)
            y = rng.standard_normal((batch_per_rank, specs[-1].out_dim)).astype(np.float64)
            step_b.append((x, y))
        batches.append(step_b)
    return specs, init_p, batches


def main() -> None:
    print("DeepSpeed ZeRO-3 Partitioned Gather-Compute-Release & Reduce-Scatter Benchmark")
    print("(6-layer MLP with non-divisible widths 129->257->...->65, 5 AdamW steps)")
    print()

    for nd in (4, 8):
        specs, init_p, batches = build_default_workload(world_size=nd, num_steps=5)
        ddp = run_ddp_training(specs, init_p, batches, world_size=nd)
        z3 = run_zero3_training(specs, init_p, batches, world_size=nd)

        max_w_diff = max(
            float(np.max(np.abs(a - b))) for a, b in zip(ddp.final_params, z3.final_params)
        )
        max_loss_diff = max(abs(a - b) for a, b in zip(ddp.losses, z3.losses))
        pers_red = ddp.persistent_mem_bytes_per_rank / z3.persistent_mem_bytes_per_rank
        peak_red = ddp.peak_mem_bytes_per_rank / z3.peak_mem_bytes_per_rank
        comm_ratio = z3.comm_elems_per_rank_per_step / ddp.comm_elems_per_rank_per_step

        print(f"=== World Size N_d = {nd} (Total Params Psi = {ddp.total_params:,}) ===")
        print(
            f"  Exact 5-Step Parity : max_param_diff={max_w_diff:.3e}, "
            f"max_loss_diff={max_loss_diff:.3e}"
        )
        print(
            f"  Persistent Memory   : DDP={ddp.persistent_mem_bytes_per_rank/1e6:.3f} MB/rank -> "
            f"ZeRO-3={z3.persistent_mem_bytes_per_rank/1e6:.3f} MB/rank ({pers_red:.2f}x reduction)"
        )
        print(
            f"  Peak Active Memory  : DDP={ddp.peak_mem_bytes_per_rank/1e6:.3f} MB/rank -> "
            f"ZeRO-3={z3.peak_mem_bytes_per_rank/1e6:.3f} MB/rank ({peak_red:.2f}x reduction)"
        )
        print(
            f"  Comm Volume / Step  : DDP={ddp.comm_elems_per_rank_per_step:,.1f} -> "
            f"ZeRO-3={z3.comm_elems_per_rank_per_step:,.1f} elems ({comm_ratio:.4f}x DDP)"
        )
        print(
            f"  Prefetch Overlap    : blocking={z3.blocking_step_ms:.4f} ms -> "
            f"prefetched={z3.prefetched_step_ms:.4f} ms "
            f"({z3.blocking_step_ms / z3.prefetched_step_ms:.2f}x faster)"
        )
        table = analytical_stage_table(ddp.total_params, nd)
        for name, (mem_b, comm_e) in table.items():
            print(
                f"    {name:<18}: {mem_b/1e6:7.3f} MB/rank "
                f"({(16.0*ddp.total_params)/mem_b:5.2f}x mem), "
                f"comm={comm_e/ddp.comm_elems_per_rank_per_step:.2f}x DDP"
            )
        print()

    moved_fp16, moved_fp32 = fp16_no_master_underflow_ablation()
    print(
        f"Graveyard 3 (FP16 No-Master Underflow, 100 steps @ lr=1e-4, g=0.5): "
        f"FP16 total movement={moved_fp16:.6f} (STALLED!), "
        f"FP32 sharded master movement={moved_fp32:.6f} (exact=0.005000)"
    )


if __name__ == "__main__":
    main()
