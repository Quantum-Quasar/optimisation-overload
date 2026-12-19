"""SwiGLU Gate-First Early-Exit & Output-Sparsity Column/Row Pruning Simulator.

Eliminates redundant FFN MACs in `y = (act(x W_g) * (x W_u)) W_down`:
  - Standard dense SwiGLU computes `x W_g`, `x W_u`, and `W_down` densely (`3 * d * d_ff` MACs).
  - Gate-first early-exit computes `a = act(x W_g)` first, identifies active indices
    `I = {j : |a_j| > tau}`, and gathers ONLY the active columns of `W_u` (stored row-major
    as `W_u_T[I]`) and active rows of `W_down[I]`, reducing MACs to `(1 + 2(1 - s)) / 3` of dense.

Benchmarks:
  1. Exact Zero-Skipping (ReGLU, `tau = 0`) across exact sparsity `s = 0.0..0.9`:
     verifies machine-precision parity (<1e-12), exact FLOP reduction, and CPU wall-clock speedup.
  2. Bounded-Error SwiGLU (`silu`, `tau > 0`) across sparsity `s = 0.0..0.9`:
     verifies theoretical L2 error bound `||y - y_hat||_2 <= tau * ||u_skipped||_2 * ||W_down_skip||_F`
     and Pareto FLOP-vs-RMSE curve on trained-LLM-like heavy-tailed gate activations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def silu(z: np.ndarray) -> np.ndarray:
    return z * _sigmoid(z)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


class FFNWeights:
    """SwiGLU / ReGLU FFN weights with cache-friendly row-major W_u_T for column pruning."""

    def __init__(self, d: int = 1024, d_ff: int = 4096, gate_gain: float = 1.0, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.d = d
        self.d_ff = d_ff
        scale = 1.0 / math.sqrt(d)
        scale_down = 1.0 / math.sqrt(d_ff)
        self.W_g = np.ascontiguousarray(rng.standard_normal((d, d_ff)) * (scale * gate_gain))
        self.W_u_T = np.ascontiguousarray(rng.standard_normal((d_ff, d)) * scale)
        self.W_u = np.ascontiguousarray(self.W_u_T.T)
        self.W_down = np.ascontiguousarray(rng.standard_normal((d_ff, d)) * scale_down)
        self.w_down_frob = float(np.linalg.norm(self.W_down))


def dense_ffn(x: np.ndarray, w: FFNWeights, bias_g: float = 0.0, act: str = "silu") -> np.ndarray:
    """Standard dense FFN: computes W_g, W_u, and W_down fully (3 * d * d_ff MACs)."""
    g = x @ w.W_g + bias_g
    a = silu(g) if act == "silu" else relu(g)
    u = x @ w.W_u
    return (a * u) @ w.W_down


def gate_first_sparse_ffn(
    x: np.ndarray,
    w: FFNWeights,
    tau: float = 0.0,
    bias_g: float = 0.0,
    act: str = "silu",
) -> tuple[np.ndarray, int]:
    """Gate-first early-exit FFN for a single token vector x of shape (d,).

    Returns (y_out, n_active). Skips both W_u columns and W_down rows where |a_j| <= tau.
    """
    g = x @ w.W_g + bias_g
    a = silu(g) if act == "silu" else relu(g)
    active = np.flatnonzero(np.abs(a) > tau)
    k = int(active.size)
    if k == 0:
        return np.zeros(w.d, dtype=x.dtype), 0
    u_act = w.W_u_T[active] @ x
    y = (a[active] * u_act) @ w.W_down[active]
    return y, k


def _bias_for_target_relu_sparsity(g_raw: np.ndarray, target_s: float) -> float:
    """Choose gate bias so exact fraction `target_s` of ReLU outputs are identically 0."""
    if target_s <= 0.0:
        return float(-np.min(g_raw) + 0.5)
    if target_s >= 1.0:
        return float(-np.max(g_raw) - 0.5)
    q = float(np.quantile(g_raw, target_s))
    return -q


@dataclass(frozen=True)
class ExactReGLURow:
    target_sparsity: float
    actual_sparsity: float
    n_active: int
    max_abs_err: float
    flop_ratio: float
    flop_reduction_x: float
    dense_ms: float
    sparse_ms: float
    wall_speedup: float


def benchmark_exact_reglu_zero_skip(
    sparsities: tuple[float, ...] = (0.0, 0.25, 0.5, 0.7, 0.8, 0.9),
    d: int = 1024,
    d_ff: int = 4096,
    seed: int = 42,
) -> list[ExactReGLURow]:
    """Verify exact machine-precision parity and FLOP/wall speedup for ReGLU zero-skip (tau = 0)."""
    w = FFNWeights(d=d, d_ff=d_ff, gate_gain=1.0, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x = rng.standard_normal(d)
    g_raw = x @ w.W_g
    dense_macs = 3 * d * d_ff
    rows: list[ExactReGLURow] = []

    for s in sparsities:
        bias_g = _bias_for_target_relu_sparsity(g_raw, s)
        y_dense = dense_ffn(x, w, bias_g=bias_g, act="relu")
        y_sparse, k_active = gate_first_sparse_ffn(x, w, tau=0.0, bias_g=bias_g, act="relu")
        err = float(np.max(np.abs(y_dense - y_sparse)))
        actual_s = 1.0 - (k_active / float(d_ff))
        sparse_macs = d * d_ff + 2 * d * k_active
        flop_ratio = sparse_macs / float(dense_macs)

        reps = 15
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = dense_ffn(x, w, bias_g=bias_g, act="relu")
        dense_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = gate_first_sparse_ffn(x, w, tau=0.0, bias_g=bias_g, act="relu")
        sparse_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        rows.append(
            ExactReGLURow(
                target_sparsity=s,
                actual_sparsity=actual_s,
                n_active=k_active,
                max_abs_err=err,
                flop_ratio=flop_ratio,
                flop_reduction_x=1.0 / flop_ratio,
                dense_ms=dense_ms,
                sparse_ms=sparse_ms,
                wall_speedup=dense_ms / max(sparse_ms, 1e-9),
            )
        )
    return rows


@dataclass(frozen=True)
class SwiGLUParetoRow:
    target_sparsity: float
    actual_sparsity: float
    tau: float
    n_active: int
    rel_rmse: float
    actual_l2_err: float
    l2_upper_bound: float
    bound_holds: bool
    flop_ratio: float
    flop_reduction_x: float
    dense_ms: float
    sparse_ms: float
    wall_speedup: float


def benchmark_swiglu_threshold_pareto(
    sparsities: tuple[float, ...] = (0.0, 0.25, 0.5, 0.7, 0.8, 0.9),
    d: int = 1024,
    d_ff: int = 4096,
    gate_gain: float = 3.5,
    bias_g: float = -2.5,
    seed: int = 42,
) -> list[SwiGLUParetoRow]:
    """Sweep SwiGLU gate threshold tau across sparsity 0.0..0.9; check L2 error bound & Pareto curve.

    Uses trained-LLM-like heavy-tailed gate pre-activations (`gate_gain=3.5, bias_g=-2.5`) where
    most neurons sit in the deep negative SiLU tail (`|silu(g)|` tiny) while active neurons fire strongly.
    """
    w = FFNWeights(d=d, d_ff=d_ff, gate_gain=gate_gain, seed=seed)
    rng = np.random.default_rng(seed + 2)
    x = rng.standard_normal(d)
    g = x @ w.W_g + bias_g
    a = silu(g)
    u_full = x @ w.W_u
    y_dense = (a * u_full) @ w.W_down
    y_norm = float(np.linalg.norm(y_dense))
    dense_macs = 3 * d * d_ff

    abs_a = np.abs(a)
    rows: list[SwiGLUParetoRow] = []

    for s in sparsities:
        tau = 0.0 if s == 0.0 else float(np.quantile(abs_a, s))
        y_sparse, k_active = gate_first_sparse_ffn(x, w, tau=tau, bias_g=bias_g, act="silu")
        actual_s = 1.0 - (k_active / float(d_ff))

        diff = y_dense - y_sparse
        l2_err = float(np.linalg.norm(diff))
        rel_rmse = l2_err / max(y_norm, 1e-12)

        skipped_mask = abs_a <= tau
        if np.any(skipped_mask):
            u_skip_norm = float(np.linalg.norm(u_full[skipped_mask]))
            w_skip_frob = float(np.linalg.norm(w.W_down[skipped_mask]))
            l2_bound = tau * u_skip_norm * w_skip_frob
        else:
            l2_bound = 0.0

        sparse_macs = d * d_ff + 2 * d * k_active
        flop_ratio = sparse_macs / float(dense_macs)

        reps = 15
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = dense_ffn(x, w, bias_g=bias_g, act="silu")
        dense_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = gate_first_sparse_ffn(x, w, tau=tau, bias_g=bias_g, act="silu")
        sparse_ms = ((time.perf_counter() - t0) / reps) * 1000.0

        rows.append(
            SwiGLUParetoRow(
                target_sparsity=s,
                actual_sparsity=actual_s,
                tau=tau,
                n_active=k_active,
                rel_rmse=rel_rmse,
                actual_l2_err=l2_err,
                l2_upper_bound=l2_bound,
                bound_holds=(l2_err <= l2_bound + 1e-12),
                flop_ratio=flop_ratio,
                flop_reduction_x=1.0 / flop_ratio,
                dense_ms=dense_ms,
                sparse_ms=sparse_ms,
                wall_speedup=dense_ms / max(sparse_ms, 1e-9),
            )
        )
    return rows


if __name__ == "__main__":
    t0 = time.perf_counter()
    reglu_rows = benchmark_exact_reglu_zero_skip()
    swiglu_rows = benchmark_swiglu_threshold_pareto()
    elapsed = time.perf_counter() - t0
    print(f"SwiGLU Gate-First Early-Exit simulation completed in {elapsed:.2f}s (d=1024, d_ff=4096)")

    print("\n=== 1. Exact Zero-Skipping (ReGLU, tau = 0.0) ===")
    print(" Sparsity | Active | MaxAbsErr | FLOP Ratio | FLOP Red. | Dense(ms) | Sparse(ms) | Wall Speedup")
    print("-" * 96)
    for r in reglu_rows:
        print(
            f"   {r.actual_sparsity:5.1%} | {r.n_active:6d} | {r.max_abs_err:9.2e} | "
            f"{r.flop_ratio:10.4f} | {r.flop_reduction_x:8.2f}x | "
            f"{r.dense_ms:9.3f} | {r.sparse_ms:10.3f} | {r.wall_speedup:11.2f}x"
        )

    print("\n=== 2. Bounded-Error SwiGLU Early-Exit Pareto Curve (tau > 0) ===")
    print(" Sparsity |    tau | RelRMSE | L2 Err  <=  L2 Bound | Holds | FLOP Ratio | FLOP Red. | Wall Speedup")
    print("-" * 104)
    for r in swiglu_rows:
        print(
            f"   {r.actual_sparsity:5.1%} | {r.tau:6.4f} | {r.rel_rmse:7.4f} | "
            f"{r.actual_l2_err:7.4f} <= {r.l2_upper_bound:9.4f} | {str(r.bound_holds):5s} | "
            f"{r.flop_ratio:10.4f} | {r.flop_reduction_x:8.2f}x | {r.wall_speedup:11.2f}x"
        )
