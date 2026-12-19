"""Deterministic NumPy MLP & Attention Coordinate-Check and HP-Transfer Simulator (MuP-CoordTransfer).

Compares:
  1. MuP-CoordTransfer (Maximal Update Parameterization: init_var, lr ~ 1/N, attn_scale = 1/d_head)
  2. Standard Parameterization (SP: PyTorch default init_var = 1/fan_in, fixed lr, attn_scale = 1/sqrt(d_head))
  3. NTK Parameterization (Lazy regime: 1/sqrt(N) forward mult, O(1) init, fixed SGD lr -> Delta h ~ 1/sqrt(N))
  4. Partial-MuP ablation (hidden lr ~ 1/N, but SP readout init 1/sqrt(N) & fixed readout lr)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def _log_log_slope(xs: list[int], ys: list[float]) -> float:
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.maximum(np.asarray(ys, dtype=np.float64), 1e-30))
    slope, _ = np.polyfit(lx, ly, 1)
    return float(slope)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


class ThreeLayerMLP:
    """3-layer tanh MLP supporting 'mup', 'sp', 'ntk', and 'partial_mup' parameterizations."""

    def __init__(
        self,
        d_in: int,
        width: int,
        d_out: int,
        param: str,
        base_width: int = 64,
        seed: int = 42,
    ) -> None:
        self.d_in = d_in
        self.width = width
        self.d_out = d_out
        self.param = param
        self.base_width = base_width
        self.width_mult = width / float(base_width)

        rng = np.random.default_rng(seed)
        if param == "mup":
            # Yang et al. TP-V Adam muP:
            #   W1: std = 1/sqrt(d_in), mult = 1, lr = lr0
            #   W2: std = 1/sqrt(width), mult = 1, lr = lr0 / width_mult
            #   W3: std = 1/width (zero/small init), mult = 1, lr = lr0 / width_mult
            self.W1 = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, width))
            self.W2 = rng.normal(0.0, 1.0 / math.sqrt(width), size=(width, width))
            self.W3 = rng.normal(0.0, 1.0 / width, size=(width, d_out))
            self.m1, self.m2, self.m3 = 1.0, 1.0, 1.0
            self.lr_scales = (1.0, 1.0 / self.width_mult, 1.0 / self.width_mult)
            self.opt_type = "adam"
        elif param == "partial_mup":
            # Ablation: hidden layer scaled properly, but readout left at SP (1/sqrt(N) init, fixed lr)
            self.W1 = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, width))
            self.W2 = rng.normal(0.0, 1.0 / math.sqrt(width), size=(width, width))
            self.W3 = rng.normal(0.0, 1.0 / math.sqrt(width), size=(width, d_out))
            self.m1, self.m2, self.m3 = 1.0, 1.0, 1.0
            self.lr_scales = (1.0, 1.0 / self.width_mult, 1.0)
            self.opt_type = "adam"
        elif param == "sp":
            # Standard Parameterization (PyTorch default):
            #   W1, W2, W3: std = 1/sqrt(fan_in), mult = 1, fixed lr = lr0
            self.W1 = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, width))
            self.W2 = rng.normal(0.0, 1.0 / math.sqrt(width), size=(width, width))
            self.W3 = rng.normal(0.0, 1.0 / math.sqrt(width), size=(width, d_out))
            self.m1, self.m2, self.m3 = 1.0, 1.0, 1.0
            self.lr_scales = (1.0, 1.0, 1.0)
            self.opt_type = "adam"
        elif param == "ntk":
            # NTK lazy regime (Jacot et al.):
            #   W_l ~ N(0, 1), forward multipliers 1/sqrt(fan_in), fixed SGD lr
            self.W1 = rng.normal(0.0, 1.0, size=(d_in, width))
            self.W2 = rng.normal(0.0, 1.0, size=(width, width))
            self.W3 = rng.normal(0.0, 1.0, size=(width, d_out))
            self.m1 = 1.0 / math.sqrt(d_in)
            self.m2 = 1.0 / math.sqrt(width)
            self.m3 = 1.0 / math.sqrt(width)
            self.lr_scales = (1.0, 1.0, 1.0)
            self.opt_type = "sgd"
        else:
            raise ValueError(f"Unknown param: {param}")

        self.adam_m = [np.zeros_like(self.W1), np.zeros_like(self.W2), np.zeros_like(self.W3)]
        self.adam_v = [np.zeros_like(self.W1), np.zeros_like(self.W2), np.zeros_like(self.W3)]
        self.step_idx = 0

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z1 = (X @ self.W1) * self.m1
        h1 = np.tanh(z1)
        z2 = (h1 @ self.W2) * self.m2
        h2 = np.tanh(z2)
        out = (h2 @ self.W3) * self.m3
        return z1, h1, z2, h2, out

    def train_step(self, X: np.ndarray, Y: np.ndarray, base_lr: float) -> tuple[float, np.ndarray, np.ndarray]:
        """Run one MSE training step; return (loss, h2_pre, out_pre)."""
        B = X.shape[0]
        _, h1, _, h2, out = self.forward(X)
        diff = out - Y
        loss = 0.5 * float(np.mean(np.sum(diff * diff, axis=-1)))

        # Backprop
        d_out = diff / float(B)
        gW3 = (h2.T @ d_out) * self.m3
        d_h2 = (d_out @ self.W3.T) * self.m3
        d_z2 = d_h2 * (1.0 - h2 * h2)
        gW2 = (h1.T @ d_z2) * self.m2
        d_h1 = (d_z2 @ self.W2.T) * self.m2
        d_z1 = d_h1 * (1.0 - h1 * h1)
        gW1 = (X.T @ d_z1) * self.m1

        self.step_idx += 1
        grads = [gW1, gW2, gW3]
        params = [self.W1, self.W2, self.W3]

        if self.opt_type == "adam":
            b1, b2, eps = 0.9, 0.999, 1e-8
            for i in range(3):
                self.adam_m[i] = b1 * self.adam_m[i] + (1.0 - b1) * grads[i]
                self.adam_v[i] = b2 * self.adam_v[i] + (1.0 - b2) * (grads[i] * grads[i])
                m_hat = self.adam_m[i] / (1.0 - b1 ** self.step_idx)
                v_hat = self.adam_v[i] / (1.0 - b2 ** self.step_idx)
                params[i] -= (base_lr * self.lr_scales[i]) * m_hat / (np.sqrt(v_hat) + eps)
        else:
            for i in range(3):
                params[i] -= (base_lr * self.lr_scales[i]) * grads[i]

        return loss, h2, out


def make_feature_learning_dataset(
    n_samples: int = 32,
    d_in: int = 16,
    d_out: int = 4,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """Nonlinear low-rank quadratic/tanh teacher task requiring active feature learning."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, d_in))
    U = rng.standard_normal((d_in, 4)) / math.sqrt(d_in)
    V = rng.standard_normal((4, d_out))
    proj = X @ U
    Y = np.tanh(proj * proj - 0.5) @ V
    return X, Y


@dataclass(frozen=True)
class CoordCheckSummary:
    param: str
    widths: list[int]
    delta_h2_rms: list[float]
    delta_f_rms: list[float]
    slope_h2: float
    slope_f: float


def run_coordinate_check(
    widths: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048),
    steps: int = 3,
    seed: int = 42,
    params: tuple[str, ...] = ("mup", "sp", "ntk", "partial_mup"),
) -> dict[str, CoordCheckSummary]:
    """Measure ||Delta h2||_rms and ||Delta f||_rms across widths 64..2048 and fit log-log slopes."""
    X, Y = make_feature_learning_dataset(n_samples=32, d_in=16, d_out=4, seed=seed)
    results: dict[str, CoordCheckSummary] = {}

    lr_map = {"mup": 0.04, "partial_mup": 0.04, "sp": 0.04, "ntk": 0.20}
    for param in params:
        dh2_list: list[float] = []
        df_list: list[float] = []
        for w in widths:
            model = ThreeLayerMLP(d_in=16, width=w, d_out=4, param=param, base_width=64, seed=seed + 7)
            _, _, _, h2_0, f_0 = model.forward(X)
            for _ in range(steps):
                model.train_step(X, Y, base_lr=lr_map[param])
            _, _, _, h2_t, f_t = model.forward(X)
            dh2 = float(np.sqrt(np.mean((h2_t - h2_0) ** 2)))
            df = float(np.sqrt(np.mean((f_t - f_0) ** 2)))
            dh2_list.append(dh2)
            df_list.append(df)

        results[param] = CoordCheckSummary(
            param=param,
            widths=list(widths),
            delta_h2_rms=dh2_list,
            delta_f_rms=df_list,
            slope_h2=_log_log_slope(list(widths), dh2_list),
            slope_f=_log_log_slope(list(widths), df_list),
        )
    return results


def run_attention_scale_check(
    d_heads: tuple[int, ...] = (32, 64, 128, 256, 512, 1024, 2048),
    seq_len: int = 16,
    seed: int = 42,
) -> dict[str, dict[str, object]]:
    """Compare attention logit stability & softmax entropy for muP (1/d_head) vs SP (1/sqrt(d_head))."""
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, object]] = {
        "mup_1_over_d": {"d_heads": list(d_heads), "delta_logit_rms": [], "entropy": []},
        "sp_1_over_sqrt_d": {"d_heads": list(d_heads), "delta_logit_rms": [], "entropy": []},
    }

    for dh in d_heads:
        Q0 = rng.standard_normal((seq_len, dh))
        K0 = rng.standard_normal((seq_len, dh))
        u = rng.choice([-1.0, 1.0], size=(1, dh)) * 0.6
        dQ = u + rng.standard_normal((seq_len, dh)) * 0.2
        dK = u + rng.standard_normal((seq_len, dh)) * 0.2
        Q1 = Q0 + dQ
        K1 = K0 + dK

        for key, scale in [("mup_1_over_d", 1.0 / dh), ("sp_1_over_sqrt_d", 1.0 / math.sqrt(dh))]:
            A0 = (Q0 @ K0.T) * scale
            A1 = (Q1 @ K1.T) * scale
            dA_rms = float(np.sqrt(np.mean((A1 - A0) ** 2)))
            probs = _softmax(A1)
            ent = float(np.mean(-np.sum(probs * np.log(np.maximum(probs, 1e-30)), axis=-1)))
            out[key]["delta_logit_rms"].append(dA_rms)
            out[key]["entropy"].append(ent)

    for key in out:
        out[key]["slope_delta_logit"] = _log_log_slope(
            list(d_heads), out[key]["delta_logit_rms"]
        )
    return out


def run_lr_transfer_sweep(
    widths: tuple[int, ...] = (64, 128, 256, 512, 1024),
    lr_exponents: tuple[int, ...] = (-8, -7, -6, -5, -4, -3, -2, -1),
    steps: int = 20,
    seed: int = 42,
) -> dict[str, dict[str, object]]:
    """Sweep base LR across widths 64..1024 to test zero-shot optimal LR transfer."""
    X, Y = make_feature_learning_dataset(n_samples=32, d_in=16, d_out=4, seed=seed)
    lrs = [2.0 ** e for e in lr_exponents]
    summary: dict[str, dict[str, object]] = {}

    for param in ("mup", "sp", "ntk"):
        opt_lrs: dict[int, float] = {}
        best_losses: dict[int, float] = {}
        loss_grid: dict[int, list[float]] = {}
        for w in widths:
            w_losses: list[float] = []
            for lr in lrs:
                eff_lr = lr * 8.0 if param == "ntk" else lr
                model = ThreeLayerMLP(d_in=16, width=w, d_out=4, param=param, base_width=64, seed=seed + 3)
                final_loss = float("inf")
                for _ in range(steps):
                    loss, _, _ = model.train_step(X, Y, base_lr=eff_lr)
                    if not math.isfinite(loss) or loss > 1e6:
                        final_loss = 1e6
                        break
                    final_loss = loss
                w_losses.append(final_loss)
            loss_grid[w] = w_losses
            best_i = int(np.argmin(w_losses))
            opt_lrs[w] = lrs[best_i]
            best_losses[w] = w_losses[best_i]

        proxy_lr = opt_lrs[widths[0]]
        proxy_idx = lrs.index(proxy_lr)
        target_w = widths[-1]
        transferred_loss = loss_grid[target_w][proxy_idx]
        oracle_target_loss = best_losses[target_w]
        lr_shift_ratio = opt_lrs[widths[0]] / opt_lrs[target_w]

        summary[param] = {
            "opt_lrs": opt_lrs,
            "best_losses": best_losses,
            "proxy_lr_64": proxy_lr,
            "target_opt_lr_1024": opt_lrs[target_w],
            "lr_shift_ratio": lr_shift_ratio,
            "transferred_loss_1024": transferred_loss,
            "oracle_loss_1024": oracle_target_loss,
            "transfer_gap_ratio": transferred_loss / max(oracle_target_loss, 1e-12),
        }
    return summary


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    cc = run_coordinate_check()
    attn = run_attention_scale_check()
    tr = run_lr_transfer_sweep()
    elapsed = time.perf_counter() - t0
    print(f"MuP-CoordTransfer simulation completed in {elapsed:.2f}s")

    print("\n=== 1. MLP Coordinate Check (Widths 64..2048) ===")
    for p, s in cc.items():
        print(
            f"  {p.upper():11s} | slope(Delta h2)={s.slope_h2:+.3f} | slope(Delta f)={s.slope_f:+.3f} "
            f"| dh2(64)={s.delta_h2_rms[0]:.3e} -> dh2(2048)={s.delta_h2_rms[-1]:.3e} "
            f"| df(64)={s.delta_f_rms[0]:.3e} -> df(2048)={s.delta_f_rms[-1]:.3e}"
        )

    print("\n=== 2. Attention Scale Check (d_head 32..2048) ===")
    for k, d in attn.items():
        print(
            f"  {k:18s} | slope(dA)={d['slope_delta_logit']:+.3f} "
            f"| dA(32)={d['delta_logit_rms'][0]:.3f} -> dA(2048)={d['delta_logit_rms'][-1]:.3f} "
            f"| H(2048)={d['entropy'][-1]:.3f}"
        )

    print("\n=== 3. Zero-Shot LR Transfer (Width 64 -> 1024) ===")
    for p, d in tr.items():
        print(
            f"  {p.upper():4s} | lr*(64)={d['proxy_lr_64']:.4f} -> lr*(1024)={d['target_opt_lr_1024']:.4f} "
            f"(shift={d['lr_shift_ratio']:.1f}x) | transfer_loss(1024)={d['transferred_loss_1024']:.4e} "
            f"vs oracle={d['oracle_loss_1024']:.4e} (gap={d['transfer_gap_ratio']:.2f}x)"
        )
