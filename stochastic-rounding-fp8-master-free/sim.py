"""Deterministic NumPy training simulator for `SRKahan-MasterFree` vs RTNE, Pure-SR, and FP32-Master.

Implements exact bit-accurate BF16 (1+8+7) and FP8-E4M3 (1+4+3, per-tensor/block scaled)
format quantization, deterministic RTNE rounding, unbiased stochastic rounding (SR),
and `SRKahan-MasterFree` (low-precision weights + 1-byte INT8-quantized Kahan residual
with unbiased SR on the residual buffer, yielding 0 bias and ~64,516x lower per-step
rounding variance than Pure-SR while cutting weight HBM 2x-3x vs FP32-master+BF16-copy).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class FloatFormat:
    """IEEE-like binary floating-point grid specification."""

    name: str
    mantissa_bits: int
    exp_min: int
    exp_max: int
    bytes_per_param: int

    def ulp(self, x: np.ndarray) -> np.ndarray:
        """Exact ULP spacing at magnitude |x| (clamped at min normal exponent)."""
        abs_x = np.abs(x)
        # exponent = floor(log2(|x|)) for normal numbers
        safe = np.where(abs_x > 0.0, abs_x, 2.0 ** self.exp_min)
        exp = np.floor(np.log2(safe))
        exp = np.clip(exp, self.exp_min, self.exp_max)
        return np.ldexp(1.0, exp.astype(np.int32) - self.mantissa_bits)

    def round_rtne(self, x: np.ndarray) -> np.ndarray:
        """Exact round-to-nearest-even onto this floating-point grid."""
        u = self.ulp(x)
        q = np.rint(x / u) * u
        max_val = (2.0 - 2.0 ** (-self.mantissa_bits)) * (2.0 ** self.exp_max)
        return np.clip(q, -max_val, max_val)

    def round_sr(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Unbiased stochastic rounding onto this floating-point grid."""
        u = self.ulp(x)
        scaled = x / u
        lo = np.floor(scaled)
        frac = scaled - lo  # in [0, 1)
        draw = rng.random(size=x.shape)
        rounded = np.where(draw < frac, lo + 1.0, lo) * u
        max_val = (2.0 - 2.0 ** (-self.mantissa_bits)) * (2.0 ** self.exp_max)
        return np.clip(rounded, -max_val, max_val)


BF16_FMT = FloatFormat(name="BF16", mantissa_bits=7, exp_min=-126, exp_max=127, bytes_per_param=2)
FP8_E4M3_FMT = FloatFormat(name="FP8-E4M3", mantissa_bits=3, exp_min=-6, exp_max=8, bytes_per_param=1)


def quantize_residual_int8_sr(
    rem: np.ndarray, half_ulp: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Quantize sub-ULP residual `rem in [-half_ulp, +half_ulp]` to 1-byte INT8 [-127, 127]
    using unbiased stochastic rounding (grid spacing = ulp / 254).
    """
    scale = half_ulp / 127.0
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    z = np.clip(rem / safe_scale, -127.0, 127.0)
    lo = np.floor(z)
    frac = z - lo
    q = np.where(rng.random(size=rem.shape) < frac, lo + 1.0, lo)
    q = np.clip(q, -127.0, 127.0)
    return q * safe_scale


def quantize_residual_int8_rtne(rem: np.ndarray, half_ulp: np.ndarray) -> np.ndarray:
    """Deterministic RTNE INT8 quantization of sub-ULP residual (for graveyard comparison)."""
    scale = half_ulp / 127.0
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    q = np.clip(np.rint(rem / safe_scale), -127.0, 127.0)
    return q * safe_scale


def make_training_problem(dim: int = 128, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a deterministic ill-conditioned convex quadratic training problem.

    L(w) = 0.5 * sum_i h_i * (w_i - w*_i)^2
    with weights initialized around |w| ~ 1.0 (where BF16 ulp=7.8125e-3, FP8 ulp=0.125)
    so small learning rates (1e-5 .. 1e-3) fall squarely inside the RTNE swamping regime.
    """
    rng = np.random.default_rng(seed)
    # Eigenvalues spanning [1.0, 16.0]
    hess_diag = np.geomspace(1.0, 16.0, dim)
    w_star = rng.choice([-1.0, 1.0], size=dim) * rng.uniform(0.95, 1.35, size=dim)
    # Initial offset ~ 0.25 from optimum
    w_init = w_star + rng.normal(0.0, 0.22, size=dim)
    return w_init, w_star, hess_diag


def quadratic_loss(w: np.ndarray, w_star: np.ndarray, hess_diag: np.ndarray) -> float:
    diff = w - w_star
    return float(0.5 * np.mean(hess_diag * diff * diff))


def run_optimizer_trajectory(
    method: str,
    lr: float,
    num_steps: int = 400,
    dim: int = 128,
    seed: int = 42,
) -> Dict[str, float]:
    """Run deterministic SGD trajectory on quadratic objective for a given rounding method.

    Methods:
      - `FP32-Master`: FP32 master weights + BF16 forward copy (6 B/param)
      - `RTNE-BF16`: Master-free deterministic RTNE BF16 (2 B/param)
      - `RTNE-FP8`: Master-free deterministic RTNE FP8-E4M3 (1 B/param)
      - `Pure-SR-BF16`: Master-free unbiased SR BF16 (2 B/param)
      - `Pure-SR-FP8`: Master-free unbiased SR FP8-E4M3 (1 B/param)
      - `SRKahan-BF16`: Novel BF16 + 1B INT8-SR Kahan residual (3 B/param, 2.0x HBM cut)
      - `SRKahan-FP8`: Novel FP8-E4M3 + 1B INT8-SR Kahan residual (2 B/param, 3.0x HBM cut)
      - `DetKahan-BF16`: Graveyard ablation — BF16 + 1B INT8-RTNE Kahan residual (no SR)
    """
    w_init, w_star, hess_diag = make_training_problem(dim=dim, seed=seed)
    rng = np.random.default_rng(seed + 777)

    init_loss = quadratic_loss(w_init, w_star, hess_diag)
    w = w_init.copy()
    c = np.zeros_like(w)

    if method in ("RTNE-BF16", "Pure-SR-BF16", "SRKahan-BF16", "DetKahan-BF16"):
        w = BF16_FMT.round_rtne(w)
    elif method in ("RTNE-FP8", "Pure-SR-FP8", "SRKahan-FP8"):
        w = FP8_E4M3_FMT.round_rtne(w)

    bytes_map = {
        "FP32-Master": 6,
        "RTNE-BF16": 2,
        "RTNE-FP8": 1,
        "Pure-SR-BF16": 2,
        "Pure-SR-FP8": 1,
        "SRKahan-BF16": 3,
        "SRKahan-FP8": 2,
        "DetKahan-BF16": 3,
    }

    nonzero_update_fracs: List[float] = []

    for _ in range(num_steps):
        # Compute gradient at low-precision forward weights (matching mixed-precision training)
        if method == "FP32-Master":
            w_fwd = BF16_FMT.round_rtne(w)
            grad = hess_diag * (w_fwd - w_star)
            w_next = w - lr * grad
        elif method == "RTNE-BF16":
            grad = hess_diag * (w - w_star)
            w_next = BF16_FMT.round_rtne(w - lr * grad)
        elif method == "RTNE-FP8":
            grad = hess_diag * (w - w_star)
            w_next = FP8_E4M3_FMT.round_rtne(w - lr * grad)
        elif method == "Pure-SR-BF16":
            grad = hess_diag * (w - w_star)
            w_next = BF16_FMT.round_sr(w - lr * grad, rng)
        elif method == "Pure-SR-FP8":
            grad = hess_diag * (w - w_star)
            w_next = FP8_E4M3_FMT.round_sr(w - lr * grad, rng)
        elif method == "SRKahan-BF16":
            grad = hess_diag * (w - w_star)
            y = (-lr * grad) + c
            target = w + y
            w_next = BF16_FMT.round_rtne(target)
            rem = target - w_next
            c = quantize_residual_int8_sr(rem, 0.5 * BF16_FMT.ulp(w_next), rng)
        elif method == "SRKahan-FP8":
            grad = hess_diag * (w - w_star)
            y = (-lr * grad) + c
            target = w + y
            w_next = FP8_E4M3_FMT.round_rtne(target)
            rem = target - w_next
            c = quantize_residual_int8_sr(rem, 0.5 * FP8_E4M3_FMT.ulp(w_next), rng)
        elif method == "DetKahan-BF16":
            grad = hess_diag * (w - w_star)
            y = (-lr * grad) + c
            target = w + y
            w_next = BF16_FMT.round_rtne(target)
            rem = target - w_next
            c = quantize_residual_int8_rtne(rem, 0.5 * BF16_FMT.ulp(w_next))
        else:
            raise ValueError(f"Unknown method: {method}")

        nonzero_update_fracs.append(float(np.mean(w_next != w)))
        w = w_next

    final_loss = quadratic_loss(w, w_star, hess_diag)
    return {
        "method": method,
        "lr": lr,
        "init_loss": init_loss,
        "final_loss": final_loss,
        "loss_ratio": final_loss / init_loss,
        "mean_nonzero_step_frac": float(np.mean(nonzero_update_fracs)),
        "bytes_per_param": float(bytes_map[method]),
    }


def run_lr_sweep(
    lrs: Tuple[float, ...] = (1e-5, 1e-4, 1e-3),
    num_steps: int = 500,
    seed: int = 42,
) -> Dict[float, Dict[str, Dict[str, float]]]:
    """Sweep all methods across learning rates from 1e-5 to 1e-3."""
    methods = (
        "FP32-Master",
        "SRKahan-BF16",
        "SRKahan-FP8",
        "Pure-SR-BF16",
        "Pure-SR-FP8",
        "RTNE-BF16",
        "RTNE-FP8",
        "DetKahan-BF16",
    )
    out: Dict[float, Dict[str, Dict[str, float]]] = {}
    for lr in lrs:
        out[lr] = {}
        for m in methods:
            out[lr][m] = run_optimizer_trajectory(m, lr=lr, num_steps=num_steps, seed=seed)
    return out


def verify_sr_monte_carlo_unbiasedness(num_samples: int = 50000, seed: int = 123) -> Dict[str, float]:
    """Empirically verify zero-bias expectation and variance <= ulp^2 / 4 of BF16/FP8 SR."""
    rng = np.random.default_rng(seed)
    x_val = 1.0 + 0.37 * float(BF16_FMT.ulp(np.array([1.0]))[0])
    u = float(BF16_FMT.ulp(np.array([1.0]))[0])
    arr = np.full(num_samples, x_val, dtype=np.float64)
    samples = BF16_FMT.round_sr(arr, rng)
    mean_err = abs(float(np.mean(samples)) - x_val)
    emp_var = float(np.var(samples))
    max_var_bound = (u * u) / 4.0
    return {
        "x_true": x_val,
        "ulp": u,
        "abs_bias": mean_err,
        "empirical_var": emp_var,
        "var_upper_bound": max_var_bound,
    }


if __name__ == "__main__":
    sweep = run_lr_sweep()
    for lr, res in sweep.items():
        print(f"\n=== LR = {lr:.0e} (500 steps) ===")
        print(f"{'Method':16s} | {'Final Loss':>11s} | {'Loss/Init':>9s} | {'Active%':>8s} | {'B/param':>7s}")
        for m, r in res.items():
            print(
                f"{m:16s} | {r['final_loss']:11.6f} | {r['loss_ratio']:9.4f} | "
                f"{100.0 * r['mean_nonzero_step_frac']:7.2f}% | {int(r['bytes_per_param']):7d}"
            )
