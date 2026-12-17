"""
algorithms.py — Low-communication distributed training algorithms:
  1. Synchronous DDP (AdamW AllReduce every step)
  2. DiLoCo (inner AdamW + outer Nesterov momentum, optional INT8/INT4/TopK/DCT outer
     compression, optional 1-step stale streaming overlap, and FedAvg ablation)
  3. DeMo (Decoupled Momentum Optimization: 1D/2D ortho DCT top-k + built-in error feedback)
  4. PowerSGD (warm-started rank-r power iteration + QR + error feedback + 1D bypass toggle)
  5. Hierarchical DeMo + DiLoCo (intra-island DeMo + inter-island DiLoCo)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import dctn, idctn

from model import CausalTransformerLM, StructuredSequenceDataset


# ---------------------------------------------------------------------------
# Utilities: LR schedule, AdamW state, compression primitives, byte accounting
# ---------------------------------------------------------------------------

def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 50, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress)))


def ring_allreduce_bytes(n_payload_bytes: float, n_workers: int) -> float:
    """Exact per-replica bytes transferred (send + recv) in a ring AllReduce."""
    if n_workers <= 1:
        return 0.0
    return 2.0 * ((n_workers - 1.0) / float(n_workers)) * float(n_payload_bytes)


def allgather_bytes(n_local_bytes: float, n_workers: int) -> float:
    """Exact per-replica bytes transferred in a ring AllGather."""
    if n_workers <= 1:
        return 0.0
    return float(n_workers - 1) * float(n_local_bytes)


class AdamWState:
    def __init__(self, params: Dict[str, np.ndarray]):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
    ) -> None:
        self.t += 1
        if grad_clip > 0.0:
            sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
            gnorm = math.sqrt(sq_norm)
            if gnorm > grad_clip:
                scale = grad_clip / (gnorm + 1e-12)
                grads = {k: g * scale for k, g in grads.items()}

        bc1 = 1.0 - beta1 ** self.t
        bc2 = 1.0 - beta2 ** self.t
        for k, p in params.items():
            g = grads[k]
            m = self.m[k]
            v = self.v[k]
            m *= beta1
            m += (1.0 - beta1) * g
            v *= beta2
            v += (1.0 - beta2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            if p.ndim >= 2 and weight_decay > 0.0:
                p *= (1.0 - lr * weight_decay)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)


# ---------------------------------------------------------------------------
# Compression Primitives (Blockwise INT8/INT4, Top-k, 1D/2D Chunked DCT)
# ---------------------------------------------------------------------------

def quantize_blockwise(arr: np.ndarray, bits: int = 8, block_size: int = 64) -> Tuple[np.ndarray, float]:
    """Symmetric blockwise quantization returning dequantized array and payload bytes."""
    flat = arr.reshape(-1)
    n = flat.size
    qmax = (1 << (bits - 1)) - 1  # 127 for int8, 7 for int4
    n_blocks = (n + block_size - 1) // block_size
    padded_len = n_blocks * block_size
    if padded_len != n:
        buf = np.zeros(padded_len, dtype=np.float32)
        buf[:n] = flat
    else:
        buf = flat.astype(np.float32, copy=False)
    blocks = buf.reshape(n_blocks, block_size)
    max_abs = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(max_abs > 1e-12, max_abs / float(qmax), 1.0)
    q = np.clip(np.round(blocks / scales), -qmax, qmax)
    deq = (q * scales).reshape(-1)[:n].reshape(arr.shape).astype(arr.dtype)
    # Payload: n * bits / 8 bytes + 2 bytes (FP16 scale) per block
    payload_bytes = n * (bits / 8.0) + n_blocks * 2.0
    return deq, payload_bytes


def compress_topk(arr: np.ndarray, keep_ratio: float = 0.05) -> Tuple[np.ndarray, float]:
    """Top-k magnitude sparsification returning sparse tensor and payload bytes."""
    flat = arr.reshape(-1)
    n = flat.size
    k = max(1, int(round(n * keep_ratio)))
    if k >= n:
        return arr.copy(), n * 2.0
    idx = np.argpartition(np.abs(flat), -k)[-k:]
    out = np.zeros_like(flat)
    out[idx] = flat[idx]
    # Payload: k * (2B BF16 value + 2B uint16/delta-coded index)
    payload_bytes = k * 4.0
    return out.reshape(arr.shape), payload_bytes


def dct_topk_extract(
    arr: np.ndarray,
    chunk_size: int = 8,
    topk: int = 2,
) -> Tuple[np.ndarray, float]:
    """
    Chunked 1D/2D orthonormal DCT-II top-k frequency extraction (DeMo primitive).
    Returns:
      reconstructed spatial-domain tensor q_t (same shape as arr)
      sparse payload bytes (k * (2B BF16 val + 1B uint8 local freq idx) per chunk)
    """
    if arr.ndim == 1:
        n = arr.shape[0]
        cs = min(chunk_size, n)
        pad = (cs - (n % cs)) % cs
        work = np.pad(arr, (0, pad)) if pad else arr
        n_chunks = work.shape[0] // cs
        chunks = work.reshape(n_chunks, cs)
        freq = dctn(chunks, axes=(1,), norm="ortho")
        k = min(topk, cs)
        # Keep top-k per chunk
        abs_f = np.abs(freq)
        top_idx = np.argpartition(abs_f, -k, axis=1)[:, -k:]
        sparse_f = np.zeros_like(freq)
        rows = np.arange(n_chunks)[:, None]
        sparse_f[rows, top_idx] = freq[rows, top_idx]
        rec = idctn(sparse_f, axes=(1,), norm="ortho").reshape(-1)[:n]
        idx_bytes = 1.0 if cs <= 256 else 2.0
        payload_bytes = float(n_chunks * k) * (2.0 + idx_bytes)
        return rec.astype(arr.dtype), payload_bytes

    # 2D tensor: chunk into (cs_r, cs_c) tiles
    r, c = arr.shape
    cs_r = min(chunk_size, r)
    cs_c = min(chunk_size, c)
    pad_r = (cs_r - (r % cs_r)) % cs_r
    pad_c = (cs_c - (c % cs_c)) % cs_c
    work = np.pad(arr, ((0, pad_r), (0, pad_c))) if (pad_r or pad_c) else arr
    nr = work.shape[0] // cs_r
    nc = work.shape[1] // cs_c
    tiles = work.reshape(nr, cs_r, nc, cs_c).transpose(0, 2, 1, 3).reshape(nr * nc, cs_r, cs_c)
    freq = dctn(tiles, axes=(1, 2), norm="ortho")
    flat_f = freq.reshape(nr * nc, cs_r * cs_c)
    k = min(topk, cs_r * cs_c)
    abs_f = np.abs(flat_f)
    top_idx = np.argpartition(abs_f, -k, axis=1)[:, -k:]
    sparse_f = np.zeros_like(flat_f)
    rows = np.arange(nr * nc)[:, None]
    sparse_f[rows, top_idx] = flat_f[rows, top_idx]
    rec_tiles = idctn(sparse_f.reshape(nr * nc, cs_r, cs_c), axes=(1, 2), norm="ortho")
    rec = rec_tiles.reshape(nr, nc, cs_r, cs_c).transpose(0, 2, 1, 3).reshape(nr * cs_r, nc * cs_c)
    rec = rec[:r, :c]
    idx_bytes = 1.0 if (cs_r * cs_c) <= 256 else 2.0
    payload_bytes = float(nr * nc * k) * (2.0 + idx_bytes)
    return rec.astype(arr.dtype), payload_bytes


# ---------------------------------------------------------------------------
# Evaluation & Result Container
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    name: str
    method: str
    n_workers: int
    total_steps: int
    eval_steps: List[int]
    val_losses: List[float]
    cum_comm_bytes_per_replica: List[float]
    final_val_loss: float
    best_val_loss: float
    total_comm_bytes_per_replica: float
    sync_events: int
    meta: Dict[str, object] = field(default_factory=dict)


def evaluate_val_loss(
    lm: CausalTransformerLM,
    params: Dict[str, np.ndarray],
    val_batches: List[Tuple[np.ndarray, np.ndarray]],
) -> float:
    losses = [lm.loss_and_grad(params, x, y, compute_grad=False)[0] for x, y in val_batches]
    return float(np.mean(losses))


def _make_worker_batches(
    ds: StructuredSequenceDataset,
    n_workers: int,
    local_batch: int,
    rng: np.random.Generator,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    # Draw one global batch so every method sees identical data stream at matched seed
    gx, gy = ds.sample_batch(n_workers * local_batch, rng)
    return [
        (gx[m * local_batch : (m + 1) * local_batch], gy[m * local_batch : (m + 1) * local_batch])
        for m in range(n_workers)
    ]


# ---------------------------------------------------------------------------
# 1. Synchronous DDP (AdamW baseline)
# ---------------------------------------------------------------------------

def run_sync_ddp(
    lm: CausalTransformerLM,
    ds: StructuredSequenceDataset,
    val_batches: List[Tuple[np.ndarray, np.ndarray]],
    n_workers: int = 4,
    global_batch: int = 16,
    total_steps: int = 1000,
    lr: float = 3e-3,
    eval_every: int = 100,
    seed: int = 100,
) -> RunResult:
    assert global_batch % n_workers == 0
    local_batch = global_batch // n_workers
    rng = np.random.default_rng(seed)

    params = lm.clone_params()
    opt = AdamWState(params)
    bytes_per_step = ring_allreduce_bytes(lm.n_params * 2.0, n_workers)  # BF16 grads

    eval_steps, val_losses, comm_hist = [], [], []
    cum_bytes = 0.0

    # Initial eval
    eval_steps.append(0)
    val_losses.append(evaluate_val_loss(lm, params, val_batches))
    comm_hist.append(0.0)

    for step in range(1, total_steps + 1):
        worker_batches = _make_worker_batches(ds, n_workers, local_batch, rng)
        avg_grads = {k: np.zeros_like(v) for k, v in params.items()}
        for m in range(n_workers):
            _, g = lm.loss_and_grad(params, worker_batches[m][0], worker_batches[m][1], compute_grad=True)
            for k in avg_grads:
                avg_grads[k] += g[k] / float(n_workers)

        cum_bytes += bytes_per_step
        cur_lr = cosine_lr(step - 1, total_steps, lr)
        opt.step(params, avg_grads, lr=cur_lr)

        if step % eval_every == 0 or step == total_steps:
            eval_steps.append(step)
            val_losses.append(evaluate_val_loss(lm, params, val_batches))
            comm_hist.append(cum_bytes)

    return RunResult(
        name=f"SyncDDP-M{n_workers}",
        method="sync_ddp",
        n_workers=n_workers,
        total_steps=total_steps,
        eval_steps=eval_steps,
        val_losses=val_losses,
        cum_comm_bytes_per_replica=comm_hist,
        final_val_loss=val_losses[-1],
        best_val_loss=min(val_losses),
        total_comm_bytes_per_replica=cum_bytes,
        sync_events=total_steps,
        meta={"global_batch": global_batch, "lr": lr},
    )


# ---------------------------------------------------------------------------
# 2. DiLoCo (Inner AdamW + Outer Nesterov + Outer Compression / Streaming)
# ---------------------------------------------------------------------------

def run_diloco(
    lm: CausalTransformerLM,
    ds: StructuredSequenceDataset,
    val_batches: List[Tuple[np.ndarray, np.ndarray]],
    n_workers: int = 4,
    H: int = 50,
    global_batch: int = 16,
    total_steps: int = 1000,
    inner_lr: float = 3e-3,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
    outer_comp: str = "none",  # "none", "int8", "int4_ef", "topk_ef", "dct_topk_ef"
    streaming_staleness: int = 0,  # 0 = synchronous barrier; 1 = 1-round stale overlapped
    eval_every: int = 100,
    seed: int = 100,
    name_override: Optional[str] = None,
) -> RunResult:
    assert global_batch % n_workers == 0
    local_batch = global_batch // n_workers
    rng = np.random.default_rng(seed)

    global_params = lm.clone_params()
    outer_vel = {k: np.zeros_like(v) for k, v in global_params.items()}
    island_params = [lm.clone_params(global_params) for _ in range(n_workers)]
    island_opts = [AdamWState(island_params[m]) for m in range(n_workers)]
    outer_ef = [{k: np.zeros_like(v) for k, v in global_params.items()} for _ in range(n_workers)]

    # Queue for streaming staleness
    pending_deltas: List[Dict[str, np.ndarray]] = []

    eval_steps, val_losses, comm_hist = [], [], []
    cum_bytes = 0.0
    sync_events = 0

    eval_steps.append(0)
    val_losses.append(evaluate_val_loss(lm, global_params, val_batches))
    comm_hist.append(0.0)

    for step in range(1, total_steps + 1):
        worker_batches = _make_worker_batches(ds, n_workers, local_batch, rng)
        cur_lr = cosine_lr(step - 1, total_steps, inner_lr)

        # Inner local AdamW step on each island independently
        for m in range(n_workers):
            _, g = lm.loss_and_grad(island_params[m], worker_batches[m][0], worker_batches[m][1], compute_grad=True)
            island_opts[m].step(island_params[m], g, lr=cur_lr)

        # Outer synchronization every H steps
        if step % H == 0:
            sync_events += 1
            avg_delta = {k: np.zeros_like(v) for k, v in global_params.items()}
            round_payload_bytes = 0.0

            for m in range(n_workers):
                m_payload = 0.0
                for k in global_params:
                    raw_delta = global_params[k] - island_params[m][k]
                    if outer_comp == "none":
                        comp_delta = raw_delta
                        m_payload += raw_delta.size * 2.0  # BF16
                    elif outer_comp == "int8":
                        comp_delta, pb = quantize_blockwise(raw_delta, bits=8, block_size=64)
                        m_payload += pb
                    elif outer_comp == "int4_ef":
                        acc = raw_delta + outer_ef[m][k]
                        comp_delta, pb = quantize_blockwise(acc, bits=4, block_size=32)
                        outer_ef[m][k] = acc - comp_delta
                        m_payload += pb
                    elif outer_comp == "topk_ef":
                        acc = raw_delta + outer_ef[m][k]
                        comp_delta, pb = compress_topk(acc, keep_ratio=0.10)
                        outer_ef[m][k] = acc - comp_delta
                        m_payload += pb
                    elif outer_comp == "dct_topk_ef":
                        acc = raw_delta + outer_ef[m][k]
                        comp_delta, pb = dct_topk_extract(acc, chunk_size=8, topk=4)
                        outer_ef[m][k] = acc - comp_delta
                        m_payload += pb
                    else:
                        raise ValueError(f"Unknown outer_comp: {outer_comp}")
                    avg_delta[k] += comp_delta / float(n_workers)
                round_payload_bytes = max(round_payload_bytes, m_payload)

            cum_bytes += ring_allreduce_bytes(round_payload_bytes, n_workers)

            if streaming_staleness > 0:
                pending_deltas.append(avg_delta)
                if len(pending_deltas) > streaming_staleness:
                    apply_delta = pending_deltas.pop(0)
                else:
                    apply_delta = None
            else:
                apply_delta = avg_delta

            if apply_delta is not None:
                for k in global_params:
                    if outer_momentum > 0.0:
                        outer_vel[k] = outer_momentum * outer_vel[k] + apply_delta[k]
                        # Nesterov momentum step
                        global_params[k] -= outer_lr * (apply_delta[k] + outer_momentum * outer_vel[k])
                    else:
                        global_params[k] -= outer_lr * apply_delta[k]

            # Broadcast updated global params to islands
            for m in range(n_workers):
                for k in global_params:
                    island_params[m][k] = global_params[k].copy()

        if step % eval_every == 0 or step == total_steps:
            # Evaluate current global params (or island average if mid-round)
            if step % H == 0:
                eval_p = global_params
            else:
                eval_p = {
                    k: sum(island_params[m][k] for m in range(n_workers)) / float(n_workers)
                    for k in global_params
                }
            eval_steps.append(step)
            val_losses.append(evaluate_val_loss(lm, eval_p, val_batches))
            comm_hist.append(cum_bytes)

    tag = name_override or f"DiLoCo-M{n_workers}-H{H}-{outer_comp}"
    return RunResult(
        name=tag,
        method="diloco",
        n_workers=n_workers,
        total_steps=total_steps,
        eval_steps=eval_steps,
        val_losses=val_losses,
        cum_comm_bytes_per_replica=comm_hist,
        final_val_loss=val_losses[-1],
        best_val_loss=min(val_losses),
        total_comm_bytes_per_replica=cum_bytes,
        sync_events=sync_events,
        meta={
            "H": H,
            "outer_lr": outer_lr,
            "outer_momentum": outer_momentum,
            "outer_comp": outer_comp,
            "streaming_staleness": streaming_staleness,
        },
    )


# ---------------------------------------------------------------------------
# 3. DeMo (Decoupled Momentum Optimization: 1D/2D DCT Top-k + Error Feedback)
# ---------------------------------------------------------------------------

def run_demo(
    lm: CausalTransformerLM,
    ds: StructuredSequenceDataset,
    val_batches: List[Tuple[np.ndarray, np.ndarray]],
    n_workers: int = 4,
    global_batch: int = 16,
    total_steps: int = 1000,
    lr: float = 2.5e-3,
    beta: float = 0.99,
    chunk_size: int = 8,
    topk: int = 2,
    use_error_feedback: bool = True,
    weight_decay: float = 0.01,
    eval_every: int = 100,
    seed: int = 100,
    name_override: Optional[str] = None,
) -> RunResult:
    assert global_batch % n_workers == 0
    local_batch = global_batch // n_workers
    rng = np.random.default_rng(seed)

    params = lm.clone_params()
    # Decoupled per-worker local momentum buffers
    mom = [{k: np.zeros_like(v) for k, v in params.items()} for _ in range(n_workers)]

    eval_steps, val_losses, comm_hist = [], [], []
    cum_bytes = 0.0

    eval_steps.append(0)
    val_losses.append(evaluate_val_loss(lm, params, val_batches))
    comm_hist.append(0.0)

    for step in range(1, total_steps + 1):
        worker_batches = _make_worker_batches(ds, n_workers, local_batch, rng)
        avg_q = {k: np.zeros_like(v) for k, v in params.items()}
        step_local_payload = 0.0

        for m in range(n_workers):
            _, g = lm.loss_and_grad(params, worker_batches[m][0], worker_batches[m][1], compute_grad=True)
            m_payload = 0.0
            for k in params:
                mom[m][k] = beta * mom[m][k] + g[k]
                q_mk, pb = dct_topk_extract(mom[m][k], chunk_size=chunk_size, topk=topk)
                m_payload += pb
                if use_error_feedback:
                    mom[m][k] -= q_mk
                avg_q[k] += q_mk / float(n_workers)
            step_local_payload = m_payload

        # DeMo uses AllGather of sparse top-k DCT frequencies
        cum_bytes += allgather_bytes(step_local_payload, n_workers)

        cur_lr = cosine_lr(step - 1, total_steps, lr)
        for k, p in params.items():
            if p.ndim >= 2 and weight_decay > 0.0:
                p *= (1.0 - cur_lr * weight_decay)
            p -= cur_lr * np.sign(avg_q[k])

        if step % eval_every == 0 or step == total_steps:
            eval_steps.append(step)
            val_losses.append(evaluate_val_loss(lm, params, val_batches))
            comm_hist.append(cum_bytes)

    tag = name_override or f"DeMo-M{n_workers}-s{chunk_size}-k{topk}{'' if use_error_feedback else '-noEF'}"
    return RunResult(
        name=tag,
        method="demo",
        n_workers=n_workers,
        total_steps=total_steps,
        eval_steps=eval_steps,
        val_losses=val_losses,
        cum_comm_bytes_per_replica=comm_hist,
        final_val_loss=val_losses[-1],
        best_val_loss=min(val_losses),
        total_comm_bytes_per_replica=cum_bytes,
        sync_events=total_steps,
        meta={
            "chunk_size": chunk_size,
            "topk": topk,
            "beta": beta,
            "use_error_feedback": use_error_feedback,
        },
    )


# ---------------------------------------------------------------------------
# 4. PowerSGD (Warm-Started Low-Rank Compression + QR + Error Feedback)
# ---------------------------------------------------------------------------

def _orthonormalize_columns(P: np.ndarray) -> np.ndarray:
    """Fast thin QR orthogonalization with zero-column guard."""
    q, _ = np.linalg.qr(P, mode="reduced")
    return q.astype(P.dtype)


def run_powersgd(
    lm: CausalTransformerLM,
    ds: StructuredSequenceDataset,
    val_batches: List[Tuple[np.ndarray, np.ndarray]],
    n_workers: int = 4,
    rank: int = 2,
    global_batch: int = 16,
    total_steps: int = 1000,
    lr: float = 3e-3,
    use_error_feedback: bool = True,
    bypass_1d_and_emb: bool = True,
    eval_every: int = 100,
    seed: int = 100,
    name_override: Optional[str] = None,
) -> RunResult:
    assert global_batch % n_workers == 0
    local_batch = global_batch // n_workers
    rng = np.random.default_rng(seed)

    params = lm.clone_params()
    opt = AdamWState(params)
    ef = [{k: np.zeros_like(v) for k, v in params.items()} for _ in range(n_workers)]

    # Warm-start right factors Q for compressed tensors
    Q_state: Dict[str, np.ndarray] = {}
    q_rng = np.random.default_rng(seed + 777)
    for k, v in params.items():
        if v.ndim == 2:
            if bypass_1d_and_emb and k in ("wte", "wpe", "lm_head"):
                continue
            r_eff = min(rank, v.shape[0], v.shape[1])
            q0 = q_rng.normal(0.0, 1.0, (v.shape[1], r_eff)).astype(v.dtype)
            Q_state[k] = _orthonormalize_columns(q0)
        elif not bypass_1d_and_emb:
            # Failure mode: reshaping 1D norm tensors into 2D (d_row, d_col) and applying rank-r
            n = v.size
            d_row = int(math.isqrt(n))
            while n % d_row != 0:
                d_row -= 1
            d_col = n // d_row
            r_eff = min(rank, d_row, d_col)
            q0 = q_rng.normal(0.0, 1.0, (d_col, r_eff)).astype(v.dtype)
            Q_state[k] = _orthonormalize_columns(q0)

    eval_steps, val_losses, comm_hist = [], [], []
    cum_bytes = 0.0

    eval_steps.append(0)
    val_losses.append(evaluate_val_loss(lm, params, val_batches))
    comm_hist.append(0.0)

    for step in range(1, total_steps + 1):
        worker_batches = _make_worker_batches(ds, n_workers, local_batch, rng)
        local_grads = []
        for m in range(n_workers):
            _, g = lm.loss_and_grad(params, worker_batches[m][0], worker_batches[m][1], compute_grad=True)
            local_grads.append(g)

        avg_grads: Dict[str, np.ndarray] = {}
        step_payload_bytes = 0.0

        for k, v in params.items():
            if k not in Q_state:
                # Full-rank BF16 AllReduce
                avg_grads[k] = sum(local_grads[m][k] for m in range(n_workers)) / float(n_workers)
                step_payload_bytes += v.size * 2.0
                continue

            Q = Q_state[k]
            r_eff = Q.shape[1]
            if v.ndim == 2:
                rows, cols = v.shape
            else:
                cols = Q.shape[0]
                rows = v.size // cols

            # Form M_m = g_m + e_m
            Ms = []
            P_avg = np.zeros((rows, r_eff), dtype=v.dtype)
            for m in range(n_workers):
                g_mat = local_grads[m][k].reshape(rows, cols)
                if use_error_feedback:
                    M_m = g_mat + ef[m][k].reshape(rows, cols)
                else:
                    M_m = g_mat
                Ms.append(M_m)
                P_avg += (M_m @ Q) / float(n_workers)

            # AllReduce P -> orthogonalize
            P_hat = _orthonormalize_columns(P_avg)

            # Local Q_m = M_m^T @ P_hat, AllReduce Q
            Q_avg = np.zeros((cols, r_eff), dtype=v.dtype)
            for m in range(n_workers):
                Q_m = Ms[m].T @ P_hat
                Q_avg += Q_m / float(n_workers)
                if use_error_feedback:
                    rec_m = P_hat @ Q_m.T
                    ef[m][k] = (Ms[m] - rec_m).reshape(v.shape)

            avg_grads[k] = (P_hat @ Q_avg.T).reshape(v.shape)
            # Warm-start Q for next step (keep well-conditioned)
            if float(np.linalg.norm(Q_avg)) > 1e-12:
                Q_state[k] = _orthonormalize_columns(Q_avg)

            # Two BF16 AllReduces: P (rows x r) and Q (cols x r)
            step_payload_bytes += (rows + cols) * r_eff * 2.0

        cum_bytes += ring_allreduce_bytes(step_payload_bytes, n_workers)
        cur_lr = cosine_lr(step - 1, total_steps, lr)
        opt.step(params, avg_grads, lr=cur_lr)

        if step % eval_every == 0 or step == total_steps:
            eval_steps.append(step)
            val_losses.append(evaluate_val_loss(lm, params, val_batches))
            comm_hist.append(cum_bytes)

    tag = name_override or (
        f"PowerSGD-M{n_workers}-r{rank}"
        f"{'' if bypass_1d_and_emb else '-noBypass'}"
        f"{'' if use_error_feedback else '-noEF'}"
    )
    return RunResult(
        name=tag,
        method="powersgd",
        n_workers=n_workers,
        total_steps=total_steps,
        eval_steps=eval_steps,
        val_losses=val_losses,
        cum_comm_bytes_per_replica=comm_hist,
        final_val_loss=val_losses[-1],
        best_val_loss=min(val_losses),
        total_comm_bytes_per_replica=cum_bytes,
        sync_events=total_steps,
        meta={
            "rank": rank,
            "use_error_feedback": use_error_feedback,
            "bypass_1d_and_emb": bypass_1d_and_emb,
        },
    )


# ---------------------------------------------------------------------------
# 5. Hybrid: Hierarchical DeMo (Intra-Island) + DiLoCo (Inter-Island WAN)
# ---------------------------------------------------------------------------

def run_hierarchical_demo_diloco(
    lm: CausalTransformerLM,
    ds: StructuredSequenceDataset,
    val_batches: List[Tuple[np.ndarray, np.ndarray]],
    n_islands: int = 2,
    workers_per_island: int = 2,
    H: int = 50,
    global_batch: int = 16,
    total_steps: int = 1000,
    inner_lr: float = 2.5e-3,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
    demo_beta: float = 0.99,
    demo_chunk_size: int = 8,
    demo_topk: int = 2,
    outer_comp: str = "int8",
    eval_every: int = 100,
    seed: int = 100,
) -> RunResult:
    n_workers = n_islands * workers_per_island
    assert global_batch % n_workers == 0
    local_batch = global_batch // n_workers
    rng = np.random.default_rng(seed)

    global_params = lm.clone_params()
    outer_vel = {k: np.zeros_like(v) for k, v in global_params.items()}
    island_params = [lm.clone_params(global_params) for _ in range(n_islands)]
    # Each worker inside each island keeps its own decoupled DeMo momentum
    worker_mom = [
        [{k: np.zeros_like(v) for k, v in global_params.items()} for _ in range(workers_per_island)]
        for _ in range(n_islands)
    ]

    eval_steps, val_losses, comm_hist = [], [], []
    cum_intra_bytes = 0.0
    cum_wan_bytes = 0.0
    sync_events = 0

    eval_steps.append(0)
    val_losses.append(evaluate_val_loss(lm, global_params, val_batches))
    comm_hist.append(0.0)

    for step in range(1, total_steps + 1):
        all_batches = _make_worker_batches(ds, n_workers, local_batch, rng)
        cur_lr = cosine_lr(step - 1, total_steps, inner_lr)

        # Intra-island DeMo step
        step_intra_payload = 0.0
        for isl in range(n_islands):
            avg_q = {k: np.zeros_like(v) for k, v in global_params.items()}
            for w in range(workers_per_island):
                idx = isl * workers_per_island + w
                _, g = lm.loss_and_grad(island_params[isl], all_batches[idx][0], all_batches[idx][1], compute_grad=True)
                w_payload = 0.0
                for k in global_params:
                    worker_mom[isl][w][k] = demo_beta * worker_mom[isl][w][k] + g[k]
                    q_wk, pb = dct_topk_extract(worker_mom[isl][w][k], chunk_size=demo_chunk_size, topk=demo_topk)
                    w_payload += pb
                    worker_mom[isl][w][k] -= q_wk
                    avg_q[k] += q_wk / float(workers_per_island)
                step_intra_payload = w_payload
            for k, p in island_params[isl].items():
                if p.ndim >= 2:
                    p *= (1.0 - cur_lr * 0.01)
                p -= cur_lr * np.sign(avg_q[k])

        cum_intra_bytes += allgather_bytes(step_intra_payload, workers_per_island)

        # Inter-island WAN DiLoCo outer step every H steps
        if step % H == 0:
            sync_events += 1
            avg_delta = {k: np.zeros_like(v) for k, v in global_params.items()}
            wan_payload = 0.0
            for isl in range(n_islands):
                i_payload = 0.0
                for k in global_params:
                    raw_d = global_params[k] - island_params[isl][k]
                    if outer_comp == "int8":
                        comp_d, pb = quantize_blockwise(raw_d, bits=8, block_size=64)
                    else:
                        comp_d, pb = raw_d, raw_d.size * 2.0
                    i_payload += pb
                    avg_delta[k] += comp_d / float(n_islands)
                wan_payload = max(wan_payload, i_payload)
            cum_wan_bytes += ring_allreduce_bytes(wan_payload, n_islands)

            for k in global_params:
                outer_vel[k] = outer_momentum * outer_vel[k] + avg_delta[k]
                global_params[k] -= outer_lr * (avg_delta[k] + outer_momentum * outer_vel[k])
            for isl in range(n_islands):
                for k in global_params:
                    island_params[isl][k] = global_params[k].copy()

        if step % eval_every == 0 or step == total_steps:
            eval_p = (
                global_params
                if step % H == 0
                else {k: sum(island_params[i][k] for i in range(n_islands)) / float(n_islands) for k in global_params}
            )
            eval_steps.append(step)
            val_losses.append(evaluate_val_loss(lm, eval_p, val_batches))
            comm_hist.append(cum_intra_bytes + cum_wan_bytes)

    return RunResult(
        name=f"Hier-DeMo-DiLoCo-{n_islands}x{workers_per_island}-H{H}-{outer_comp}",
        method="hier_demo_diloco",
        n_workers=n_workers,
        total_steps=total_steps,
        eval_steps=eval_steps,
        val_losses=val_losses,
        cum_comm_bytes_per_replica=comm_hist,
        final_val_loss=val_losses[-1],
        best_val_loss=min(val_losses),
        total_comm_bytes_per_replica=cum_intra_bytes + cum_wan_bytes,
        sync_events=sync_events,
        meta={
            "n_islands": n_islands,
            "workers_per_island": workers_per_island,
            "H": H,
            "outer_comp": outer_comp,
            "cum_intra_bytes": cum_intra_bytes,
            "cum_wan_bytes": cum_wan_bytes,
        },
    )
