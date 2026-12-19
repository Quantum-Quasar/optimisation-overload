"""Deterministic NumPy optimization & distributed AllReduce simulator for EF4-GradComp.

Compares 4 distributed gradient communication methods across P=8 workers:
1. bf16_allreduce      : Full BF16 (16 bits/param) Ring AllReduce baseline
2. ef4_gradcomp        : Blockwise FP4 (E2M1, B=32, 4.25 bits/param) + Local Error Feedback
3. naive_fp4_no_ef     : Blockwise FP4 (E2M1, B=32) WITHOUT Error Feedback
4. topk_sparsification : Top-K sparsification (k=12.5% + 16-bit indices, 4.0 bits/param, no EF)

Workloads:
- Workload A: Ill-conditioned distributed quadratic (d=256, kappa=1000, P=8 workers, T=800 steps)
  with heterogeneous worker bias shifts creating intra-block dynamic range >24x.
- Workload B: Distributed 2-layer ReLU MLP classification (32->64->4, 2372 params, P=8 workers,
  T=500 steps) with Transformer-like outlier input channel (28.6x dynamic range per 32-elem block).
- Diagnostic probes: Tensorwise FP4 outlier collapse & stochastic rounding variance floor.
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, Tuple
import numpy as np

# IEEE / OCP MXFP4 E2M1 representable values (max = 6.0, smallest non-zero = 0.5)
FP4_E2M1_LEVELS = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=np.float64,
)
FP4_MAX_VAL = 6.0

METHODS = [
    "bf16_allreduce",
    "ef4_gradcomp",
    "naive_fp4_no_ef",
    "topk_sparsification",
]


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Simulate BF16 (7-bit mantissa) round-to-nearest-even."""
    f32 = x.astype(np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16_u32 = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_u32.view(np.float32).astype(np.float64)


def quantize_fp4_blockwise(
    x: np.ndarray,
    block_size: int = 32,
    stochastic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Blockwise FP4 (E2M1) quantization with per-block absmax shared scale."""
    orig_shape = x.shape
    flat = x.reshape(-1).astype(np.float64)
    n = flat.size
    pad = (-n) % block_size
    flat_p = np.pad(flat, (0, pad), mode="constant") if pad else flat

    blocks = flat_p.reshape(-1, block_size)
    absmax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scale = np.where(absmax > 0.0, absmax / FP4_MAX_VAL, 1.0)
    scaled = np.clip(blocks / scale, -FP4_MAX_VAL, FP4_MAX_VAL)

    if not stochastic:
        idx = np.argmin(np.abs(scaled[:, :, None] - FP4_E2M1_LEVELS[None, None, :]), axis=-1)
        q_scaled = FP4_E2M1_LEVELS[idx]
    else:
        assert rng is not None
        hi_idx = np.searchsorted(FP4_E2M1_LEVELS, scaled, side="right")
        hi_idx = np.clip(hi_idx, 1, FP4_E2M1_LEVELS.size - 1)
        lo_idx = hi_idx - 1
        lo_v = FP4_E2M1_LEVELS[lo_idx]
        hi_v = FP4_E2M1_LEVELS[hi_idx]
        prob_hi = np.where(hi_v > lo_v, (scaled - lo_v) / (hi_v - lo_v), 0.0)
        u = rng.random(scaled.shape)
        q_scaled = np.where(u < prob_hi, hi_v, lo_v)

    deq = (q_scaled * scale).reshape(-1)[:n]
    return deq.reshape(orig_shape)


def quantize_fp4_tensorwise(x: np.ndarray) -> np.ndarray:
    """Naive tensorwise FP4 (single global scale for entire tensor)."""
    return quantize_fp4_blockwise(x, block_size=max(1, x.size), stochastic=False)


def sparsify_topk(x: np.ndarray, keep_ratio: float = 0.125) -> np.ndarray:
    """Top-K gradient sparsification keeping top `keep_ratio` coordinates by magnitude."""
    flat = x.reshape(-1)
    k = max(1, int(round(flat.size * keep_ratio)))
    if k >= flat.size:
        return x.copy()
    idx = np.argpartition(np.abs(flat), -k)[-k:]
    out = np.zeros_like(flat)
    out[idx] = flat[idx]
    return out.reshape(x.shape)


def bits_per_param(method: str, block_size: int = 32, topk_ratio: float = 0.125) -> float:
    """Exact communication payload + metadata bits per parameter."""
    if method == "bf16_allreduce":
        return 16.0
    if method in ("ef4_gradcomp", "naive_fp4_no_ef"):
        # 4 bits/param + 8-bit shared scale per block
        return 4.0 + (8.0 / block_size)
    if method == "topk_sparsification":
        # k * (16-bit BF16 value + 16-bit index) = 32 * keep_ratio bits/param
        return 32.0 * topk_ratio
    raise ValueError(f"Unknown method: {method}")


def ring_allreduce_comm_stats(
    num_params: int,
    num_workers: int,
    steps: int,
    method: str,
    block_size: int = 32,
    link_bw_gb_s: float = 50.0,  # 400 Gbps RoCE/IB ring link
) -> Dict[str, float]:
    """Ring AllReduce per-worker volume: 2 * (P - 1) / P * payload_bytes per step."""
    bpp = bits_per_param(method, block_size=block_size)
    bytes_per_step_worker = (2.0 * (num_workers - 1) / num_workers) * (num_params * bpp / 8.0)
    total_mb = (bytes_per_step_worker * steps) / (1024.0 * 1024.0)
    ref_7b_bytes = (2.0 * (num_workers - 1) / num_workers) * (7e9 * bpp / 8.0)
    ref_7b_ms = (ref_7b_bytes / (link_bw_gb_s * 1e9)) * 1e3
    return {
        "bits_per_param": bpp,
        "compression_vs_bf16": 16.0 / bpp,
        "total_comm_mb_per_worker": total_mb,
        "ref_7b_allreduce_ms": ref_7b_ms,
    }


def _compress_and_allreduce(
    worker_grads: np.ndarray,
    residuals: np.ndarray,
    method: str,
    block_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compress each worker's gradient, update local residuals, and average via Ring AllReduce."""
    p = worker_grads.shape[0]
    transmitted = np.empty_like(worker_grads)
    new_residuals = residuals.copy()

    for i in range(p):
        g = worker_grads[i]
        if method == "bf16_allreduce":
            q = quantize_bf16(g)
        elif method == "ef4_gradcomp":
            v = g + residuals[i]
            q = quantize_fp4_blockwise(v, block_size=block_size)
            new_residuals[i] = v - q
        elif method == "naive_fp4_no_ef":
            q = quantize_fp4_blockwise(g, block_size=block_size)
        elif method == "topk_sparsification":
            q = sparsify_topk(g, keep_ratio=0.125)
        else:
            raise ValueError(f"Unknown method: {method}")
        transmitted[i] = q

    avg_grad = np.mean(transmitted, axis=0)
    return avg_grad, new_residuals


@dataclass(frozen=True)
class QuadraticResult:
    method: str
    initial_loss: float
    final_loss: float
    loss_ratio_vs_bf16: float
    final_residual_norm: float
    conservation_max_err: float
    bits_per_param: float
    compression_vs_bf16: float
    ref_7b_allreduce_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_ill_conditioned_quadratic(
    d: int = 256,
    kappa: float = 1000.0,
    num_workers: int = 8,
    steps: int = 800,
    block_size: int = 32,
    seed: int = 42,
) -> Dict[str, QuadraticResult]:
    """Workload A: Ill-conditioned quadratic with P=8 heterogeneous workers."""
    rng = np.random.default_rng(seed)
    eigs = np.geomspace(1.0, 50.0, d)
    for b in range(0, d, block_size):
        eigs[b] = kappa
    w_star = rng.standard_normal(d) * 2.0

    shifts = rng.standard_normal((num_workers, d)) * 0.5
    for b in range(0, d, block_size):
        shifts[:, b] = rng.standard_normal(num_workers) * 350.0
    shifts -= np.mean(shifts, axis=0, keepdims=True)

    w0 = np.zeros(d, dtype=np.float64)
    init_loss = 0.5 * float(np.sum(eigs * (w0 - w_star) ** 2))
    lr = 1.0 / kappa

    raw_out: Dict[str, Dict[str, Any]] = {}
    for method in METHODS:
        w = w0.copy()
        residuals = np.zeros((num_workers, d), dtype=np.float64)
        sum_true_g = np.zeros(d, dtype=np.float64)
        sum_tx_g = np.zeros(d, dtype=np.float64)

        for _ in range(steps):
            w_grads = (eigs * (w - w_star))[None, :] + shifts
            avg_q, residuals = _compress_and_allreduce(w_grads, residuals, method, block_size=block_size)
            sum_true_g += np.mean(w_grads, axis=0)
            sum_tx_g += avg_q
            w = w - lr * avg_q

        final_loss = 0.5 * float(np.sum(eigs * (w - w_star) ** 2))
        mean_res = np.mean(residuals, axis=0)
        cons_err = float(np.max(np.abs((sum_tx_g + mean_res) - sum_true_g)))
        comm = ring_allreduce_comm_stats(d, num_workers, steps, method, block_size=block_size)
        raw_out[method] = {
            "final_loss": final_loss,
            "final_residual_norm": float(np.linalg.norm(mean_res)),
            "conservation_max_err": cons_err,
            "comm": comm,
        }

    bf16_loss = raw_out["bf16_allreduce"]["final_loss"]
    results: Dict[str, QuadraticResult] = {}
    for method in METHODS:
        r = raw_out[method]
        results[method] = QuadraticResult(
            method=method,
            initial_loss=init_loss,
            final_loss=r["final_loss"],
            loss_ratio_vs_bf16=r["final_loss"] / max(bf16_loss, 1e-12),
            final_residual_norm=r["final_residual_norm"],
            conservation_max_err=r["conservation_max_err"],
            bits_per_param=r["comm"]["bits_per_param"],
            compression_vs_bf16=r["comm"]["compression_vs_bf16"],
            ref_7b_allreduce_ms=r["comm"]["ref_7b_allreduce_ms"],
        )
    return results


@dataclass(frozen=True)
class MLPResult:
    method: str
    num_params: int
    initial_loss: float
    final_loss: float
    final_accuracy: float
    loss_gap_vs_bf16: float
    conservation_max_err: float
    bits_per_param: float
    compression_vs_bf16: float
    total_comm_mb_per_worker: float
    ref_7b_allreduce_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _mlp_pack(W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    return np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])


def _mlp_unpack(
    vec: np.ndarray, d_in: int, h: int, d_out: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i1 = h * d_in
    i2 = i1 + h
    i3 = i2 + h * d_out
    W1 = vec[:i1].reshape(h, d_in)
    b1 = vec[i1:i2]
    W2 = vec[i2:i3].reshape(h, d_out)
    b2 = vec[i3:].reshape(d_out)
    return W1, b1, W2, b2


def _mlp_loss_and_grad(
    vec: np.ndarray, X: np.ndarray, y: np.ndarray, d_in: int, h: int, d_out: int
) -> Tuple[float, float, np.ndarray]:
    W1, b1, W2, b2 = _mlp_unpack(vec, d_in, h, d_out)
    n = X.shape[0]
    z1 = X @ W1.T + b1
    a1 = np.maximum(0.0, z1)
    logits = a1 @ W2 + b2
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)

    loss = -float(np.mean(np.log(probs[np.arange(n), y] + 1e-12)))
    acc = float(np.mean(np.argmax(probs, axis=1) == y))

    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    dW2 = a1.T @ dlogits
    db2 = np.sum(dlogits, axis=0)
    da1 = dlogits @ W2.T
    dz1 = da1 * (z1 > 0.0)
    dW1 = dz1.T @ X
    db1 = np.sum(dz1, axis=0)
    return loss, acc, _mlp_pack(dW1, db1, dW2, db2)


def run_mlp_training(
    d_in: int = 32,
    h: int = 64,
    d_out: int = 4,
    num_workers: int = 8,
    samples_per_worker: int = 48,
    steps: int = 500,
    lr: float = 0.04,
    block_size: int = 32,
    seed: int = 123,
) -> Dict[str, MLPResult]:
    """Workload B: Distributed 2-layer ReLU MLP classification across P=8 workers.

    Models Transformer-like activation outliers: channel 0 has 10.0x scale while signal-carrying
    channels 1..31 have scale 0.35x (28.6x intra-block dynamic range > 24x FP4 deadzone).
    """
    rng = np.random.default_rng(seed)
    n_total = num_workers * samples_per_worker
    X_raw = rng.standard_normal((n_total, d_in))
    teacher_W1 = rng.standard_normal((d_in - 1, 16)) * 0.6
    teacher_W2 = rng.standard_normal((16, d_out)) * 0.9
    y_all = np.argmax(np.maximum(0.0, X_raw[:, 1:] @ teacher_W1) @ teacher_W2, axis=1)

    feat_scales = np.full(d_in, 0.35, dtype=np.float64)
    feat_scales[0] = 10.0
    X_all = X_raw * feat_scales[None, :]
    X_all[:, 0] -= np.mean(X_all[:, 0])

    W1_0 = rng.standard_normal((h, d_in)) * 0.08
    W1_0[:, 0] = 0.0
    b1_0 = np.zeros(h)
    W2_0 = rng.standard_normal((h, d_out)) * 0.12
    b2_0 = np.zeros(d_out)
    theta0 = _mlp_pack(W1_0, b1_0, W2_0, b2_0)
    num_params = theta0.size

    init_loss, _, _ = _mlp_loss_and_grad(theta0, X_all, y_all, d_in, h, d_out)

    X_shards = [X_all[i * samples_per_worker : (i + 1) * samples_per_worker] for i in range(num_workers)]
    y_shards = [y_all[i * samples_per_worker : (i + 1) * samples_per_worker] for i in range(num_workers)]

    raw_out: Dict[str, Dict[str, Any]] = {}
    for method in METHODS:
        theta = theta0.copy()
        residuals = np.zeros((num_workers, num_params), dtype=np.float64)
        sum_true_g = np.zeros(num_params, dtype=np.float64)
        sum_tx_g = np.zeros(num_params, dtype=np.float64)

        for _ in range(steps):
            w_grads = np.empty((num_workers, num_params), dtype=np.float64)
            for i in range(num_workers):
                _, _, g_i = _mlp_loss_and_grad(theta, X_shards[i], y_shards[i], d_in, h, d_out)
                w_grads[i] = g_i
            avg_q, residuals = _compress_and_allreduce(w_grads, residuals, method, block_size=block_size)
            sum_true_g += np.mean(w_grads, axis=0)
            sum_tx_g += avg_q
            theta = theta - lr * avg_q

        final_loss, final_acc, _ = _mlp_loss_and_grad(theta, X_all, y_all, d_in, h, d_out)
        mean_res = np.mean(residuals, axis=0)
        cons_err = float(np.max(np.abs((sum_tx_g + mean_res) - sum_true_g)))
        comm = ring_allreduce_comm_stats(num_params, num_workers, steps, method, block_size=block_size)
        raw_out[method] = {
            "final_loss": final_loss,
            "final_acc": final_acc,
            "conservation_max_err": cons_err,
            "comm": comm,
        }

    bf16_loss = raw_out["bf16_allreduce"]["final_loss"]
    results: Dict[str, MLPResult] = {}
    for method in METHODS:
        r = raw_out[method]
        results[method] = MLPResult(
            method=method,
            num_params=num_params,
            initial_loss=init_loss,
            final_loss=r["final_loss"],
            final_accuracy=r["final_acc"],
            loss_gap_vs_bf16=r["final_loss"] - bf16_loss,
            conservation_max_err=r["conservation_max_err"],
            bits_per_param=r["comm"]["bits_per_param"],
            compression_vs_bf16=r["comm"]["compression_vs_bf16"],
            total_comm_mb_per_worker=r["comm"]["total_comm_mb_per_worker"],
            ref_7b_allreduce_ms=r["comm"]["ref_7b_allreduce_ms"],
        )
    return results


def run_graveyard_diagnostics(seed: int = 7) -> Dict[str, float]:
    """Quantify failure modes documented in graveyard.md."""
    rng = np.random.default_rng(seed)

    # 1. Tensorwise FP4 vs Blockwise FP4 under a 100x single-coordinate gradient outlier
    g = rng.standard_normal(1024) * 0.1
    g[0] = 10.0  # 100x outlier
    q_tensor = quantize_fp4_tensorwise(g)
    q_block = quantize_fp4_blockwise(g, block_size=32)
    non_out_norm = float(np.linalg.norm(g[1:]))
    tensorwise_non_outlier_rel_err = float(np.linalg.norm(q_tensor[1:] - g[1:]) / non_out_norm)
    blockwise_non_outlier_rel_err = float(np.linalg.norm(q_block[1:] - g[1:]) / non_out_norm)
    tensorwise_zeroed_frac = float(np.mean(q_tensor[1:] == 0.0))

    # 2. Stochastic rounding FP4 (no EF) cumulative-mean error vs EF4-GradComp over T=200 steps
    # on a 32-element block with a 60x outlier coordinate
    g_const = rng.standard_normal(32) * 0.05
    g_const[0] = 3.0  # 60x outlier -> LSB = 3.0/6 * 0.5 = 0.25
    T = 200
    sum_sr = np.zeros(32)
    for _ in range(T):
        sum_sr += quantize_fp4_blockwise(g_const, block_size=32, stochastic=True, rng=rng)
    mean_sr = sum_sr / T
    sr_non_out_rel_err = float(np.linalg.norm(mean_sr[1:] - g_const[1:]) / np.linalg.norm(g_const[1:]))

    sum_ef = np.zeros(32)
    res_ef = np.zeros(32)
    for _ in range(T):
        v = g_const + res_ef
        q = quantize_fp4_blockwise(v, block_size=32, stochastic=False)
        res_ef = v - q
        sum_ef += q
    mean_ef = sum_ef / T
    ef4_non_out_rel_err = float(np.linalg.norm(mean_ef[1:] - g_const[1:]) / np.linalg.norm(g_const[1:]))

    return {
        "tensorwise_non_outlier_rel_err": tensorwise_non_outlier_rel_err,
        "blockwise_non_outlier_rel_err": blockwise_non_outlier_rel_err,
        "tensorwise_zeroed_frac": tensorwise_zeroed_frac,
        "sr_mean_grad_rel_err_T200": sr_non_out_rel_err,
        "ef4_mean_grad_rel_err_T200": ef4_non_out_rel_err,
        "sr_vs_ef4_err_ratio": sr_non_out_rel_err / max(ef4_non_out_rel_err, 1e-12),
    }


def run_all() -> Dict[str, Any]:
    quad = run_ill_conditioned_quadratic()
    mlp = run_mlp_training()
    diag = run_graveyard_diagnostics()
    return {
        "quadratic": {k: v.to_dict() for k, v in quad.items()},
        "mlp": {k: v.to_dict() for k, v in mlp.items()},
        "diagnostics": diag,
    }


if __name__ == "__main__":
    out = run_all()
    print("=== Ill-Conditioned Quadratic (d=256, kappa=1000, P=8, T=800) ===")
    for m, d in out["quadratic"].items():
        print(
            f"{m:<22} | loss={d['final_loss']:9.4f} | ratio={d['loss_ratio_vs_bf16']:6.3f}x "
            f"| bpp={d['bits_per_param']:4.2f} | comp={d['compression_vs_bf16']:4.2f}x "
            f"| 7B_AR={d['ref_7b_allreduce_ms']:6.1f}ms | cons={d['conservation_max_err']:.2e}"
        )
    print("\n=== Distributed 2-Layer MLP (2,372 params, P=8, T=500) ===")
    for m, d in out["mlp"].items():
        print(
            f"{m:<22} | loss={d['final_loss']:7.4f} | acc={d['final_accuracy']*100:5.1f}% "
            f"| gap={d['loss_gap_vs_bf16']:+7.4f} | bpp={d['bits_per_param']:4.2f} "
            f"| comp={d['compression_vs_bf16']:4.2f}x | cons={d['conservation_max_err']:.2e}"
        )
    print("\n=== Graveyard Diagnostics ===")
    for k, v in out["diagnostics"].items():
        print(f"  {k}: {v:.4f}")
