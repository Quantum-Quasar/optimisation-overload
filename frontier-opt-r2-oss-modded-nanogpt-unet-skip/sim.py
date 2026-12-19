#!/usr/bin/env python3
"""Comparative Forward/Backward, Spectral Conditioning & Convergence Simulator
for algorithmic breakthroughs extracted from `KellerJordan/modded-nanogpt`:
  1. U-Net encoder-decoder skip connections (`h_{L-1-i} += alpha_i * h_i`)
  2. Value-Embedding residual reuse (`V_l = V_l + beta_l * V_embed`)
  3. Zero-initialized residual output projections (`W_out = 0`, `c_proj = 0`)

Compares 5 deep 12-layer Transformer-style residual stacks in pure NumPy/SciPy:
  - `vanilla_deep`          : Standard 12-layer residual stack (random-init output proj)
  - `unet_no_zero_init`     : Graveyard: U-Net skips without zero-init (early variance blowup)
  - `unet_overscaled_alpha` : Graveyard: Excessive U-Net skip gain (`alpha=2.5`) -> ill-conditioned
  - `zero_init_only`        : Zero-init output projections only (no U-Net skip, no VE reuse)
  - `modded_unet_ve_zero`   : Full `modded-nanogpt` triple (U-Net skip + VE reuse + zero-init)

Measures:
  - Init activation variance amplification (`var(h_L) / var(h_0)`)
  - Exact end-to-end Jacobian spectral condition number (`kappa(dh_L / dh_0) = s_max / s_min`)
  - Shortest & mean effective gradient depth path to encoder layers
  - Training loss convergence & FLOPs-to-target speedup at equal FLOP budget.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    sech2 = 1.0 - t ** 2
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x ** 2)


def rmsnorm(x: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return x / rms, rms


def rmsnorm_backward(dy: np.ndarray, x_norm: np.ndarray, rms: np.ndarray) -> np.ndarray:
    # d(x / rms)/dx = (I - x_norm x_norm^T / d) / rms
    d = x_norm.shape[-1]
    dot = np.sum(dy * x_norm, axis=-1, keepdims=True)
    return (dy - x_norm * (dot / float(d))) / rms


@dataclass
class ArchConfig:
    name: str
    num_layers: int = 12
    d_model: int = 24
    use_unet_skip: bool = False
    skip_init: float = 0.5
    use_value_embed: bool = False
    ve_init: float = 0.5
    zero_init_out: bool = False


class DeepResidualTransformerSim:
    """12-layer Transformer-style residual stack with exact analytical backprop & Jacobian SVD."""

    def __init__(self, cfg: ArchConfig, seed: int = 42) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        L, d = cfg.num_layers, cfg.d_model
        self.L = L
        self.H = L // 2
        self.d = d

        # Per-layer weights:
        #   W_v: value / attention-mixing projection (d x d)
        #   W_1: MLP up-projection (d x d)
        #   W_out: residual output projection (d x d) — zero-initialized in modded-nanogpt!
        scale = 1.0 / math.sqrt(float(d))
        self.W_v = [rng.standard_normal((d, d)) * scale for _ in range(L)]
        self.W_1 = [rng.standard_normal((d, d)) * scale for _ in range(L)]
        if cfg.zero_init_out:
            self.W_out = [np.zeros((d, d), dtype=np.float64) for _ in range(L)]
        else:
            # Standard Xavier/He init (unscaled residual output -> variance grows with L)
            self.W_out = [rng.standard_normal((d, d)) * (0.65 * scale) for _ in range(L)]

        # U-Net skip weights alpha_i for decoder layer (L - 1 - i) receiving encoder h_i
        self.skip_alpha = np.full(self.H, cfg.skip_init if cfg.use_unet_skip else 0.0, dtype=np.float64)

        # Value-Embedding residual reuse (shared input-level V_embed projected from x0,
        # injected into early & mirrored late layers: 0, 1, 2, L-3, L-2, L-1)
        self.W_ve = rng.standard_normal((d, d)) * scale
        self.ve_layers = {0, 1, 2, L - 3, L - 2, L - 1}
        self.ve_beta = np.array(
            [cfg.ve_init if (cfg.use_value_embed and l in self.ve_layers) else 0.0 for l in range(L)],
            dtype=np.float64,
        )

        # Output linear head (d x d)
        self.W_head = rng.standard_normal((d, d)) * scale

    def forward_with_cache(self, x0: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Forward pass returning `(y_pred, cache)`."""
        h = x0.copy()
        v_embed = x0 @ self.W_ve  # (B, d) input-level value embedding
        enc_h: List[np.ndarray] = []
        layer_caches: List[Dict[str, Any]] = []

        for l in range(self.L):
            # U-Net decoder skip injection: h_{L-1-i} += alpha_i * h_i
            skip_in = None
            if self.cfg.use_unet_skip and l >= self.H:
                enc_idx = self.L - 1 - l
                skip_in = enc_h[enc_idx]
                h = h + self.skip_alpha[enc_idx] * skip_in

            h_norm, rms = rmsnorm(h)
            v_lin = h_norm @ self.W_v[l]
            # Value-embedding residual reuse: V_l = V_l + beta_l * V_embed
            if self.cfg.use_value_embed and l in self.ve_layers:
                v_act = v_lin + self.ve_beta[l] * v_embed
            else:
                v_act = v_lin
            z1 = v_act @ self.W_1[l]
            a1 = gelu(z1)
            delta = a1 @ self.W_out[l]
            h_next = h + delta

            layer_caches.append(
                {
                    "h_in": h,
                    "h_norm": h_norm,
                    "rms": rms,
                    "v_act": v_act,
                    "z1": z1,
                    "a1": a1,
                    "skip_in": skip_in,
                }
            )
            h = h_next
            if l < self.H:
                enc_h.append(h.copy())

        y_pred = h @ self.W_head
        cache = {"x0": x0, "v_embed": v_embed, "h_final": h, "layers": layer_caches}
        return y_pred, cache

    def backward_and_step(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
        cache: Dict[str, Any],
        lr: float,
    ) -> float:
        """Exact analytical backprop + gradient-clipped SGD update; returns MSE loss."""
        B = float(y_pred.shape[0])
        diff = y_pred - y_true
        loss = float(0.5 * np.mean(np.sum(diff ** 2, axis=1)))

        d_y = diff / B  # (B, d)
        g_W_head = cache["h_final"].T @ d_y
        dh = d_y @ self.W_head.T

        g_W_out = [None] * self.L
        g_W_1 = [None] * self.L
        g_W_v = [None] * self.L
        g_skip = np.zeros(self.H, dtype=np.float64)
        g_ve_beta = np.zeros(self.L, dtype=np.float64)
        g_v_embed = np.zeros_like(cache["v_embed"])

        # Accumulator for U-Net skip gradients flowing back to encoder outputs h_0 .. h_{H-1}
        enc_skip_grads = [np.zeros_like(dh) for _ in range(self.H)]

        for l in range(self.L - 1, -1, -1):
            # Add incoming U-Net skip gradient at encoder output l < H
            if self.cfg.use_unet_skip and l < self.H:
                dh = dh + enc_skip_grads[l]

            lc = cache["layers"][l]
            # Residual branch: h_next = h + a1 @ W_out
            g_W_out[l] = lc["a1"].T @ dh
            da1 = dh @ self.W_out[l].T
            dz1 = da1 * gelu_grad(lc["z1"])
            g_W_1[l] = lc["v_act"].T @ dz1
            dv_act = dz1 @ self.W_1[l].T

            if self.cfg.use_value_embed and l in self.ve_layers:
                g_ve_beta[l] = float(np.sum(dv_act * cache["v_embed"]))
                g_v_embed += self.ve_beta[l] * dv_act

            g_W_v[l] = lc["h_norm"].T @ dv_act
            dh_norm = dv_act @ self.W_v[l].T
            dh_branch = rmsnorm_backward(dh_norm, lc["h_norm"], lc["rms"])

            # Total gradient entering pre-block residual stream
            dh = dh + dh_branch

            # Propagate across U-Net skip at decoder entry l >= H
            if self.cfg.use_unet_skip and l >= self.H:
                enc_idx = self.L - 1 - l
                g_skip[enc_idx] = float(np.sum(dh * lc["skip_in"]))
                enc_skip_grads[enc_idx] += self.skip_alpha[enc_idx] * dh

        g_W_ve = cache["x0"].T @ g_v_embed

        # Apply updates with gentle global norm clip (prevents any divergence)
        def clip_mat(g: np.ndarray, max_n: float = 5.0) -> np.ndarray:
            n = float(np.linalg.norm(g))
            return g * (max_n / n) if n > max_n else g

        self.W_head -= lr * clip_mat(g_W_head)
        if self.cfg.use_value_embed:
            self.W_ve -= lr * clip_mat(g_W_ve)
            self.ve_beta -= (0.25 * lr) * np.clip(g_ve_beta, -2.0, 2.0)
        if self.cfg.use_unet_skip:
            self.skip_alpha -= (0.25 * lr) * np.clip(g_skip, -2.0, 2.0)

        for l in range(self.L):
            self.W_out[l] -= lr * clip_mat(g_W_out[l])
            self.W_1[l] -= lr * clip_mat(g_W_1[l])
            self.W_v[l] -= lr * clip_mat(g_W_v[l])

        return loss

    def jacobian_condition_number(self, x_probe: np.ndarray) -> float:
        """Compute exact finite-difference Jacobian `dh_final / dx0` condition number `s_max / s_min`."""
        eps = 1e-5
        d = self.d
        J = np.zeros((d, d), dtype=np.float64)
        for j in range(d):
            xp = x_probe.copy()
            xm = x_probe.copy()
            xp[0, j] += eps
            xm[0, j] -= eps
            _, cp = self.forward_with_cache(xp)
            _, cm = self.forward_with_cache(xm)
            J[:, j] = (cp["h_final"][0] - cm["h_final"][0]) / (2.0 * eps)
        svals = np.linalg.svd(J, compute_uv=False)
        return float(svals[0] / max(svals[-1], 1e-9))

    def effective_path_stats(self) -> Tuple[int, float]:
        """Return `(max_encoder_depth, mean_encoder_depth)` from loss to encoder layers 0..H-1."""
        if self.cfg.use_unet_skip:
            dists = [i + 1 for i in range(self.H)]
        else:
            dists = [(self.L - 1) - i for i in range(self.H)]
        return max(dists), float(np.mean(dists))

    def flops_per_step(self, batch_size: int) -> float:
        """Relative FLOP count per training step (forward + backward)."""
        # 3 matmuls of (d x d) per layer + output head; U-Net skip & VE add tiny vector ops
        base = batch_size * (self.L * 3 * self.d * self.d + self.d * self.d) * 3.0
        skip_ops = batch_size * self.H * self.d * 2.0 if self.cfg.use_unet_skip else 0.0
        ve_ops = batch_size * (self.d * self.d + len(self.ve_layers) * self.d) * 3.0 if self.cfg.use_value_embed else 0.0
        return base + skip_ops + ve_ops


def generate_sequence_task(
    n_samples: int = 192,
    d: int = 24,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic structured nonlinear target combining low-level & deep features."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, d))
    # Teacher combines direct skip-friendly linear/quadratic features + deep nonlinear mixing
    A1 = rng.standard_normal((d, d)) / math.sqrt(d)
    A2 = rng.standard_normal((d, d)) / math.sqrt(d)
    Y = 0.65 * (X @ A1) + 0.55 * gelu(X @ A1) @ A2 + 0.25 * X
    return X, Y


def run_benchmark(steps: int = 140, seed: int = 42) -> Dict[str, Any]:
    """Run all 5 architectures and collect conditioning, variance, depth, and convergence metrics."""
    X, Y = generate_sequence_task(n_samples=192, d=24, seed=seed + 100)
    x_probe = X[:1].copy()

    configs = [
        ArchConfig("vanilla_deep", use_unet_skip=False, use_value_embed=False, zero_init_out=False),
        ArchConfig("unet_no_zero_init", use_unet_skip=True, skip_init=1.0, use_value_embed=False, zero_init_out=False),
        ArchConfig("unet_overscaled_alpha", use_unet_skip=True, skip_init=2.5, use_value_embed=False, zero_init_out=False),
        ArchConfig("zero_init_only", use_unet_skip=False, use_value_embed=False, zero_init_out=True),
        ArchConfig("modded_unet_ve_zero", use_unet_skip=True, skip_init=0.5, use_value_embed=True, ve_init=0.5, zero_init_out=True),
    ]

    target_loss = 1.50
    results: Dict[str, Dict[str, Any]] = {}

    for cfg in configs:
        net = DeepResidualTransformerSim(cfg, seed=seed)

        # Init diagnostics
        _, c_init = net.forward_with_cache(X)
        init_var_ratio = float(np.var(c_init["h_final"]) / max(np.var(X), 1e-12))
        init_kappa = net.jacobian_condition_number(x_probe)
        max_depth, mean_depth = net.effective_path_stats()
        step_flops = net.flops_per_step(X.shape[0])

        losses: List[float] = []
        steps_to_target = steps + 1
        for step in range(steps):
            y_pred, cache = net.forward_with_cache(X)
            loss = net.backward_and_step(y_pred, Y, cache, lr=0.14)
            losses.append(loss)
            if steps_to_target > steps and loss <= target_loss:
                steps_to_target = step + 1

        final_kappa = net.jacobian_condition_number(x_probe)
        flops_to_target = steps_to_target * step_flops

        results[cfg.name] = {
            "init_var_ratio": init_var_ratio,
            "init_kappa": init_kappa,
            "final_kappa": final_kappa,
            "max_enc_depth": max_depth,
            "mean_enc_depth": mean_depth,
            "init_loss": losses[0],
            "final_loss": losses[-1],
            "steps_to_target": steps_to_target,
            "step_flops": step_flops,
            "flops_to_target": flops_to_target,
            "reached_target": steps_to_target <= steps,
        }

    # Compute FLOP speedup vs vanilla_deep
    van_flops = results["vanilla_deep"]["flops_to_target"]
    for r in results.values():
        r["flop_speedup_vs_vanilla"] = van_flops / max(r["flops_to_target"], 1.0)

    return {"target_loss": target_loss, "steps": steps, "results": results}


if __name__ == "__main__":
    t0 = time.perf_counter()
    bench = run_benchmark(steps=140, seed=42)
    print(f"=== Modded-NanoGPT U-Net Skip + VE + Zero-Init Benchmark (L=12, target_loss={bench['target_loss']}) ===")
    for name, r in bench["results"].items():
        st = f"{r['steps_to_target']:3d}" if r["reached_target"] else ">140"
        print(
            f"{name:22s} | VarRatio={r['init_var_ratio']:6.2f}x | "
            f"InitKappa={r['init_kappa']:6.2f} | FinalKappa={r['final_kappa']:6.2f} | "
            f"MaxDepth={r['max_enc_depth']:2d} | FinalLoss={r['final_loss']:.4f} | "
            f"Steps={st} | Speedup={r['flop_speedup_vs_vanilla']:.2f}x"
        )
    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s")
