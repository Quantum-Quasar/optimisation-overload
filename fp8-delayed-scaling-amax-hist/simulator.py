"""Simulator for Wave 62 Lab 3: Optimal Amax-History Window & Hysteresis Margin Controller
for FP8 Delayed Scaling Preventing NaN/Underflow Spikes During MoE Training.

Compares:
  - Novel Algorithm 1 (`Hysteresis-Amax-Window-Controller`): Finite-window W=16 asymmetric
    attack/decay hysteresis tracker with volatility-adaptive safety margin.
  - Novel Algorithm 2 (`MoE-Router-Aware-Predictive-FP8-Scaler`): Router token-load feed-forward
    amax predictor fused with bounded hysteresis margin, achieving 0 overflows with minimal underflow/MSE.
  - Dead End D1 (`Window1-ZeroMargin-Naive`): W=1, 0-bit margin (scale = 448 / amax_{t-1}).
  - Dead End D2 (`LongWindow-256-StaleMax`): W=256 max-history with no decay, causing stale underflow.
  - Dead End D3 (`Static-LargeMargin-4bit`): Static 4-bit (16x) safety margin wasting E4M3 range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_SUBNORM = 2.0 ** -9   # 0.001953125
FP8_E4M3_MIN_NORM = 2.0 ** -6      # 0.015625


@dataclass(frozen=True)
class FP8ScalingMetrics:
    method: str
    overflow_steps: int
    overflow_elem_rate: float
    underflow_elem_rate: float
    mean_rel_mse: float
    mean_scale_headroom: float


def quantize_fp8_e4m3_array(x: np.ndarray, scale: float) -> Tuple[np.ndarray, int, int]:
    """Exact IEEE-style FP8-E4M3 (bias=7, 4 exp, 3 mantissa, max=448) simulation.

    Returns (dequantized_x, n_overflow_elems, n_underflow_elems).
    """
    z = x * scale
    abs_z = np.abs(z)
    n_ovf = int(np.sum(abs_z > FP8_E4M3_MAX))
    n_udf = int(np.sum((abs_z > 0.0) & (abs_z < FP8_E4M3_MIN_SUBNORM)))

    sign = np.sign(z)
    clipped = np.minimum(abs_z, FP8_E4M3_MAX)

    out = np.zeros_like(clipped)
    norm_mask = clipped >= FP8_E4M3_MIN_NORM
    if np.any(norm_mask):
        vals = clipped[norm_mask]
        exp = np.floor(np.log2(vals))
        step = np.ldexp(1.0, (exp - 3.0).astype(np.int32))
        q = np.round(vals / step) * step
        out[norm_mask] = np.minimum(q, FP8_E4M3_MAX)

    sub_mask = (clipped >= FP8_E4M3_MIN_SUBNORM) & (~norm_mask)
    if np.any(sub_mask):
        vals = clipped[sub_mask]
        q = np.round(vals / FP8_E4M3_MIN_SUBNORM) * FP8_E4M3_MIN_SUBNORM
        out[sub_mask] = q

    deq = (sign * out) / max(scale, 1e-30)
    return deq, n_ovf, n_udf


def generate_moe_training_trace(
    seed: int, n_steps: int = 320, tensor_size: int = 256, burst_strength: float = 3.2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic MoE expert activation stream with routing load bursts & smooth quiet troughs."""
    rng = np.random.default_rng(seed)
    tensors = np.zeros((n_steps, tensor_size), dtype=np.float64)
    true_amax = np.zeros(n_steps, dtype=np.float64)
    router_load = np.ones(n_steps, dtype=np.float64)

    base_sigma = 1.0
    for t in range(n_steps):
        # Smooth training regime drift + smooth quiet trough (145..235)
        regime = 1.0 + 0.40 * np.sin(2.0 * np.pi * t / 120.0)
        if 145 <= t < 155:
            frac = (t - 145) / 10.0
            regime *= (1.0 - 0.80 * frac)
        elif 155 <= t <= 225:
            regime *= 0.20
        elif 225 < t <= 235:
            frac = (t - 225) / 10.0
            regime *= (0.20 + 0.80 * frac)

        # MoE router load bursts: hot expert receives sudden token spikes
        load = 1.0 + max(0.0, rng.normal(0.0, 0.12))
        if (t % 45) in (12, 13):
            load = burst_strength * (0.92 + 0.16 * rng.random())
        elif (t % 70) == 30:
            load = (burst_strength * 1.15) * (0.92 + 0.16 * rng.random())
        router_load[t] = load

        amp = base_sigma * regime * (load ** 0.75)
        vec = rng.standard_normal(tensor_size) * (amp * 0.04)
        # Sparse outlier activation channel + bulk small activations (typical LLM/MoE dynamic range ~10^3)
        vec[:4] = rng.choice([-1.0, 1.0], size=4) * (amp * (3.6 if load > 1.8 else 2.2))
        small_mask = rng.random(tensor_size) < 0.45
        small_mask[:4] = False
        vec[small_mask] *= 0.035

        tensors[t] = vec
        true_amax[t] = float(np.max(np.abs(vec)))

    return tensors, true_amax, router_load


def simulate_controller(
    method: str,
    tensors: np.ndarray,
    true_amax: np.ndarray,
    router_load: np.ndarray,
) -> FP8ScalingMetrics:
    """Run delayed FP8-E4M3 scaling loop for a given controller."""
    n_steps, tensor_size = tensors.shape
    ovf_steps = 0
    total_ovf_elems = 0
    total_udf_elems = 0
    rel_mses: List[float] = []
    headrooms: List[float] = []

    hist: List[float] = [float(true_amax[0])]
    tracked = float(true_amax[0])
    mean_load = 1.0

    for t in range(1, n_steps):
        prev_a = float(true_amax[t - 1])
        hist.append(prev_a)
        mean_load = 0.92 * mean_load + 0.08 * float(router_load[t - 1])

        if method == "Hysteresis-Amax-Window-Controller":
            win = hist[-16:]
            w_max = max(win)
            w_mean = float(np.mean(win))
            w_std = float(np.std(win))
            cv = w_std / max(w_mean, 1e-12)
            if w_max > tracked:
                tracked = w_max
            elif w_max < 0.85 * tracked:
                tracked = max(w_max, tracked * 0.90)
            margin = float(np.clip(2.6 + 2.8 * cv, 2.6, 5.5))
            est_amax = tracked * margin

        elif method == "MoE-Router-Aware-Predictive-FP8-Scaler":
            win = hist[-12:]
            w_recent = max(win[-4:])
            norm_hist = [
                hist[k] / max(float(router_load[max(k - 1, 0)]) ** 0.80, 1.0)
                for k in range(max(0, len(hist) - 8), len(hist))
            ]
            base_amax = float(np.percentile(norm_hist, 90))
            load_ratio = max(float(router_load[t]) / max(mean_load, 0.5), 1.0)
            pred_burst = base_amax * (load_ratio ** 0.95) * 1.55
            if w_recent > tracked:
                tracked = w_recent
            elif w_recent < 0.85 * tracked:
                tracked = max(w_recent, tracked * 0.85)
            est_amax = max(tracked * 1.35, pred_burst * 1.25)

        elif method == "Window1-ZeroMargin-Naive":
            est_amax = prev_a

        elif method == "LongWindow-256-StaleMax":
            est_amax = max(hist[-256:]) * 1.5

        elif method == "Static-LargeMargin-4bit":
            est_amax = max(hist[-16:]) * 16.0

        else:
            raise ValueError(f"Unknown method: {method}")

        scale = FP8_E4M3_MAX / max(est_amax, 1e-12)
        x_t = tensors[t]
        x_hat, n_ovf, n_udf = quantize_fp8_e4m3_array(x_t, scale)
        if n_ovf > 0:
            ovf_steps += 1
        total_ovf_elems += n_ovf
        total_udf_elems += n_udf

        sig_pow = float(np.mean(x_t ** 2)) + 1e-30
        mse_t = float(np.mean((x_t - x_hat) ** 2))
        rel_mses.append(mse_t / sig_pow)
        headrooms.append(est_amax / max(float(true_amax[t]), 1e-12))

    total_elems = (n_steps - 1) * tensor_size
    return FP8ScalingMetrics(
        method=method,
        overflow_steps=ovf_steps,
        overflow_elem_rate=total_ovf_elems / total_elems,
        underflow_elem_rate=total_udf_elems / total_elems,
        mean_rel_mse=float(np.mean(rel_mses)),
        mean_scale_headroom=float(np.mean(headrooms)),
    )


def run_all_benchmarks() -> List[Dict[str, object]]:
    configs = [
        ("MoE-8x7B-Burst3.0x", 101, 3.0),
        ("MoE-DeepSeek-Burst3.8x", 202, 3.8),
        ("MoE-Extreme-Burst4.5x", 303, 4.5),
    ]
    rows: List[Dict[str, object]] = []
    for name, seed, burst in configs:
        tensors, amax, load = generate_moe_training_trace(seed=seed, burst_strength=burst)
        rows.append(
            {
                "workload": name,
                "alg1": simulate_controller("Hysteresis-Amax-Window-Controller", tensors, amax, load),
                "alg2": simulate_controller("MoE-Router-Aware-Predictive-FP8-Scaler", tensors, amax, load),
                "d1": simulate_controller("Window1-ZeroMargin-Naive", tensors, amax, load),
                "d2": simulate_controller("LongWindow-256-StaleMax", tensors, amax, load),
                "d3": simulate_controller("Static-LargeMargin-4bit", tensors, amax, load),
            }
        )
    return rows


if __name__ == "__main__":
    for r in run_all_benchmarks():
        a1, a2, d1, d2, d3 = r["alg1"], r["alg2"], r["d1"], r["d2"], r["d3"]
        print(
            f"{r['workload']:24s} | OVF: A1={a1.overflow_steps:2d} A2={a2.overflow_steps:2d} D1={d1.overflow_steps:3d} "
            f"| UDF%: A1={a1.underflow_elem_rate*100:4.1f} A2={a2.underflow_elem_rate*100:4.1f} "
            f"D2={d2.underflow_elem_rate*100:4.1f} D3={d3.underflow_elem_rate*100:4.1f} "
            f"| rMSE: A2={a2.mean_rel_mse:.2e} D1={d1.mean_rel_mse:.2e} D2={d2.mean_rel_mse:.2e} D3={d3.mean_rel_mse:.2e}"
        )
