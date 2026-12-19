"""Simulator for Wave 62 Lab 5: Kahan/Neumaier Compensated BF16 Reduction for RMSNorm/LayerNorm
Eliminating Variance Drift Across 128K-Hidden-Dim Models.

Uses exact IEEE-754 BFloat16 round-to-nearest-even arithmetic (7-bit mantissa, 8-bit exponent)
vectorized over 128K (131,072) hidden dimensions.

Compares:
  - Novel Algorithm 1 (`Neumaier-BF16-WarpReduce-RMSNorm`): 256-lane Neumaier compensated
    BF16-pair (s, c) reduction + two-pass centered variance.
  - Novel Algorithm 2 (`Hierarchical-BlockNeumaier-Welford-BF16`): 2-level tree-hierarchical
    Neumaier-compensated BF16-pair reduction with exact compensated pair-merge and guaranteed
    non-negative centered variance across d=128K under shifted means and cancellation spikes.
  - Dead End D1 (`Naive-BF16-Sequential-Sum`): Uncompensated BF16 accumulation hitting stagnation.
  - Dead End D2 (`Naive-OnePass-BF16-E2MinusEsq`): One-pass E[x^2] - E[x]^2 suffering catastrophic
    cancellation and negative/zero variance on shifted hidden states.
  - Dead End D3 (`Classic-Kahan-NoNeumaier-Cancellation`): Classic Kahan without Neumaier's
    |s| >= |x| swap failing when large signed outlier spikes (+M, -M) cancel mid-stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class NormDriftResult:
    method: str
    hidden_dim: int
    mean_abs_err: float
    rms_rel_err: float
    var_rel_err: float
    ln_max_abs_err: float
    negative_var_detected: bool


def to_bf16(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 BFloat16 round-to-nearest-even (returns float32 with exact BF16 bit pattern)."""
    f32 = np.asarray(arr, dtype=np.float32)
    u = f32.view(np.uint32).copy()
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    non_nan = (u & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    u[non_nan] = (u[non_nan] + rounding_bias[non_nan]) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def bf16_scalar(val: float) -> float:
    return float(to_bf16(np.array([val], dtype=np.float32))[0])


def bf16_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return to_bf16(to_bf16(a) + to_bf16(b))


def bf16_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return to_bf16(to_bf16(a) - to_bf16(b))


def bf16_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return to_bf16(to_bf16(a) * to_bf16(b))


def neumaier_step_bf16(s: np.ndarray, c: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Neumaier compensated addition step in pure BF16."""
    t = bf16_add(s, x)
    cond = np.abs(s) >= np.abs(x)
    err_a = bf16_add(bf16_sub(s, t), x)
    err_b = bf16_add(bf16_sub(x, t), s)
    err = np.where(cond, err_a, err_b)
    c_new = bf16_add(c, err)
    return t, c_new


def kahan_step_bf16(s: np.ndarray, c: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized classic Kahan step in pure BF16 (NO Neumaier |s| >= |x| branch)."""
    y = bf16_sub(x, c)
    t = bf16_add(s, y)
    c_new = bf16_sub(bf16_sub(t, s), y)
    return t, c_new


def neumaier_pair_merge_tree_bf16(s_lanes: np.ndarray, c_lanes: np.ndarray) -> Tuple[float, float]:
    """Binary tree reduction of BF16 compensated pairs (s_i, c_i) in O(log L) depth."""
    s = to_bf16(s_lanes).copy()
    c = to_bf16(c_lanes).copy()
    while len(s) > 1:
        half = len(s) // 2
        s_l, s_r = s[:half], s[half : 2 * half]
        c_l, c_r = c[:half], c[half : 2 * half]
        s_m, c_err = neumaier_step_bf16(s_l, c_l, s_r)
        s_m, c_m = neumaier_step_bf16(s_m, c_err, c_r)
        if len(s) % 2 == 1:
            s = np.concatenate([s_m, s[-1:]])
            c = np.concatenate([c_m, c[-1:]])
        else:
            s, c = s_m, c_m
    return float(s[0]), float(c[0])


def neumaier_sum_warp_bf16(x_bf16: np.ndarray, n_lanes: int = 256) -> float:
    """Novel Alg 1 primitive: 256-lane Neumaier BF16 warp/CTA accumulation + sequential merge."""
    d = len(x_bf16)
    assert d % n_lanes == 0
    mat = x_bf16.reshape(-1, n_lanes)
    s = np.zeros(n_lanes, dtype=np.float32)
    c = np.zeros(n_lanes, dtype=np.float32)
    for row in mat:
        s, c = neumaier_step_bf16(s, c, row)
    s_tot = np.array([0.0], dtype=np.float32)
    c_tot = np.array([0.0], dtype=np.float32)
    for i in range(n_lanes):
        s_tot, c_tot = neumaier_step_bf16(s_tot, c_tot, s[i : i + 1])
        s_tot, c_tot = neumaier_step_bf16(s_tot, c_tot, c[i : i + 1])
    return float(s_tot[0]) + float(c_tot[0])


def hierarchical_neumaier_sum_bf16(x_bf16: np.ndarray, n_lanes: int = 512) -> float:
    """Novel Alg 2 primitive: 2-level hierarchical Neumaier BF16 reduction + O(log L) pair-merge tree."""
    d = len(x_bf16)
    assert d % n_lanes == 0
    mat = x_bf16.reshape(-1, n_lanes)
    s = np.zeros(n_lanes, dtype=np.float32)
    c = np.zeros(n_lanes, dtype=np.float32)
    for row in mat:
        s, c = neumaier_step_bf16(s, c, row)
    s_fin, c_fin = neumaier_pair_merge_tree_bf16(s, c)
    return s_fin + c_fin


def naive_bf16_sum(x_bf16: np.ndarray, n_lanes: int = 32) -> float:
    """Dead End D1 primitive: Uncompensated BF16 accumulation."""
    mat = x_bf16.reshape(-1, n_lanes)
    s = np.zeros(n_lanes, dtype=np.float32)
    for row in mat:
        s = bf16_add(s, row)
    tot = np.array([0.0], dtype=np.float32)
    for i in range(n_lanes):
        tot = bf16_add(tot, s[i : i + 1])
    return float(tot[0])


def classic_kahan_bf16_sum(x_bf16: np.ndarray, n_lanes: int = 32) -> float:
    """Dead End D3 primitive: Classic Kahan in BF16 without Neumaier's |s| >= |x| swap."""
    mat = x_bf16.reshape(-1, n_lanes)
    s = np.zeros(n_lanes, dtype=np.float32)
    c = np.zeros(n_lanes, dtype=np.float32)
    for row in mat:
        s, c = kahan_step_bf16(s, c, row)
    tot = np.array([0.0], dtype=np.float32)
    c_tot = np.array([0.0], dtype=np.float32)
    for i in range(n_lanes):
        tot, c_tot = kahan_step_bf16(tot, c_tot, s[i : i + 1])
    return float(tot[0])


def run_kahan_vs_neumaier_cancellation_stress() -> Tuple[float, float, float]:
    """Exact Neumaier counterexample in BF16: [1.0, +4096.0, 1.0, -4096.0] repeated across lanes.

    Returns (exact_sum, neumaier_sum, classic_kahan_sum).
    Classic Kahan loses 100% of the small terms (returns 0.0), while Neumaier recovers 2.0 exactly!
    """
    seq = to_bf16(np.array([1.0, 4096.0, 1.0, -4096.0], dtype=np.float32))
    exact = float(np.sum(seq.astype(np.float64)))
    s_n = np.array([0.0], dtype=np.float32)
    c_n = np.array([0.0], dtype=np.float32)
    s_k = np.array([0.0], dtype=np.float32)
    c_k = np.array([0.0], dtype=np.float32)
    for v in seq:
        vv = np.array([v], dtype=np.float32)
        s_n, c_n = neumaier_step_bf16(s_n, c_n, vv)
        s_k, c_k = kahan_step_bf16(s_k, c_k, vv)
    return exact, float(s_n[0]) + float(c_n[0]), float(s_k[0])


def evaluate_method(method: str, x_f64: np.ndarray) -> NormDriftResult:
    """Compare RMSNorm and LayerNorm variance/output accuracy against exact FP64 reference."""
    d = len(x_f64)
    eps = 1e-6
    x_bf16 = to_bf16(x_f64)
    x_bf16_f64 = x_bf16.astype(np.float64)

    mean_ref = float(np.mean(x_bf16_f64))
    var_ref = float(np.mean((x_bf16_f64 - mean_ref) ** 2))
    rms_ref = float(np.sqrt(np.mean(x_bf16_f64 ** 2) + eps))
    ln_ref = (x_bf16_f64 - mean_ref) / np.sqrt(var_ref + eps)

    x_sq_bf16 = bf16_mul(x_bf16, x_bf16)
    neg_var = False

    if method == "Neumaier-BF16-WarpReduce-RMSNorm":
        sum_x = neumaier_sum_warp_bf16(x_bf16, n_lanes=256)
        sum_x2 = neumaier_sum_warp_bf16(x_sq_bf16, n_lanes=256)
        mean_est = sum_x / d
        diff_bf16 = bf16_sub(x_bf16, np.full_like(x_bf16, bf16_scalar(mean_est)))
        var_est = neumaier_sum_warp_bf16(bf16_mul(diff_bf16, diff_bf16), n_lanes=256) / d
        rms_est = float(np.sqrt(max(sum_x2 / d, 0.0) + eps))

    elif method == "Hierarchical-BlockNeumaier-Welford-BF16":
        sum_x = hierarchical_neumaier_sum_bf16(x_bf16, n_lanes=512)
        sum_x2 = hierarchical_neumaier_sum_bf16(x_sq_bf16, n_lanes=512)
        mean_est = sum_x / d
        diff_bf16 = to_bf16(x_bf16 - np.float32(mean_est))
        var_est = hierarchical_neumaier_sum_bf16(bf16_mul(diff_bf16, diff_bf16), n_lanes=512) / d
        rms_est = float(np.sqrt(max(sum_x2 / d, 0.0) + eps))

    elif method == "Naive-BF16-Sequential-Sum":
        sum_x = naive_bf16_sum(x_bf16, n_lanes=32)
        sum_x2 = naive_bf16_sum(x_sq_bf16, n_lanes=32)
        mean_est = sum_x / d
        diff_bf16 = bf16_sub(x_bf16, np.full_like(x_bf16, bf16_scalar(mean_est)))
        var_est = naive_bf16_sum(bf16_mul(diff_bf16, diff_bf16), n_lanes=32) / d
        rms_est = float(np.sqrt(max(sum_x2 / d, 0.0) + eps))

    elif method == "Naive-OnePass-BF16-E2MinusEsq":
        sum_x = naive_bf16_sum(x_bf16, n_lanes=32)
        sum_x2 = naive_bf16_sum(x_sq_bf16, n_lanes=32)
        mean_est = sum_x / d
        e_x2 = sum_x2 / d
        var_raw = e_x2 - (mean_est * mean_est)
        if var_raw <= 0.0:
            neg_var = True
        var_est = max(var_raw, 0.0)
        rms_est = float(np.sqrt(max(e_x2, 0.0) + eps))

    elif method == "Classic-Kahan-NoNeumaier-Cancellation":
        sum_x = classic_kahan_bf16_sum(x_bf16, n_lanes=32)
        sum_x2 = classic_kahan_bf16_sum(x_sq_bf16, n_lanes=32)
        mean_est = sum_x / d
        diff_bf16 = bf16_sub(x_bf16, np.full_like(x_bf16, bf16_scalar(mean_est)))
        var_est = classic_kahan_bf16_sum(bf16_mul(diff_bf16, diff_bf16), n_lanes=32) / d
        rms_est = float(np.sqrt(max(sum_x2 / d, 0.0) + eps))

    else:
        raise ValueError(f"Unknown method: {method}")

    mean_abs = abs(mean_est - mean_ref)
    rms_rel = abs(rms_est - rms_ref) / max(abs(rms_ref), 1e-30)
    var_rel = abs(var_est - var_ref) / max(abs(var_ref), 1e-30)
    ln_est = (x_bf16_f64 - mean_est) / np.sqrt(max(var_est, 0.0) + eps)
    ln_max_err = float(np.max(np.abs(ln_est - ln_ref)))

    return NormDriftResult(
        method=method,
        hidden_dim=d,
        mean_abs_err=mean_abs,
        rms_rel_err=rms_rel,
        var_rel_err=var_rel,
        ln_max_abs_err=ln_max_err,
        negative_var_detected=neg_var,
    )


def generate_wide_hidden_state(
    seed: int, hidden_dim: int = 131072, mean_shift: float = 16.0, outlier_spike: float = 0.0
) -> np.ndarray:
    """Generate 128K-hidden-dim activation vector with optional mean shift and outlier spike."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(hidden_dim) * 1.0 + mean_shift
    if outlier_spike > 0.0:
        x[64:96] += outlier_spike
        x[128:160] -= outlier_spike
    return x


def run_all_benchmarks() -> List[Dict[str, object]]:
    configs = [
        ("Wide-128K-Shifted-Mean16", 101, 131072, 16.0, 0.0),
        ("Wide-128K-Shift32-Spike256", 202, 131072, 32.0, 256.0),
        ("Wide-64K-Shift24-Spike64", 303, 65536, 24.0, 64.0),
    ]
    rows: List[Dict[str, object]] = []
    for name, seed, d, mu, spike in configs:
        x = generate_wide_hidden_state(seed=seed, hidden_dim=d, mean_shift=mu, outlier_spike=spike)
        rows.append(
            {
                "workload": name,
                "alg1": evaluate_method("Neumaier-BF16-WarpReduce-RMSNorm", x),
                "alg2": evaluate_method("Hierarchical-BlockNeumaier-Welford-BF16", x),
                "d1": evaluate_method("Naive-BF16-Sequential-Sum", x),
                "d2": evaluate_method("Naive-OnePass-BF16-E2MinusEsq", x),
                "d3": evaluate_method("Classic-Kahan-NoNeumaier-Cancellation", x),
            }
        )
    return rows


if __name__ == "__main__":
    for r in run_all_benchmarks():
        a1, a2, d1, d2, d3 = r["alg1"], r["alg2"], r["d1"], r["d2"], r["d3"]
        print(
            f"{r['workload']:28s} | varErr: A1={a1.var_rel_err:.2e} A2={a2.var_rel_err:.2e} "
            f"D1={d1.var_rel_err:.2e} D2={d2.var_rel_err:.2e} D3={d3.var_rel_err:.2e} "
            f"| rmsErr_A2={a2.rms_rel_err:.2e}"
        )
    ex, neu, kah = run_kahan_vs_neumaier_cancellation_stress()
    print(f"Cancellation Stress [1, +4096, 1, -4096]: exact={ex:.1f} | Neumaier={neu:.1f} | ClassicKahan={kah:.1f}")
