"""Ill-conditioned training workloads for second-order optimizer benchmarking.

1. IllConditionedQuadratic: Matrix quadratic min_W 0.5 ||A^(1/2)(W - W*)B^(1/2)||_F^2
   with exact controllable condition number kappa in [10, 1e7] and optional mid-training
   eigenbasis rotation (phase transition) to stress-test amortization staleness.
2. IllConditionedMLP: 3-layer tanh/GELU MLP on correlated ill-conditioned regression
   data, exposing exact K-FAC activation/gradient Kronecker factors.
3. TransformerBlockWorkload: Pre-RMSNorm single Transformer block (Q/K/V/O attention +
   2-layer FFN with residual connections) trained on structured sequence regression.
"""

from __future__ import annotations

import numpy as np


def make_spd_with_kappa(dim: int, kappa: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate a random orthogonal-eigenbasis SPD matrix with exact condition number kappa."""
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    # Log-spaced eigenvalues from 1/sqrt(kappa) to sqrt(kappa)
    evals = np.geomspace(1.0 / np.sqrt(kappa), np.sqrt(kappa), dim)
    M = (Q * evals) @ Q.T
    M = 0.5 * (M + M.T)
    return M, Q


class IllConditionedQuadratic:
    """Matrix quadratic with exact Kronecker Hessian H = B (x) A of condition number kappa."""

    def __init__(
        self,
        m: int = 32,
        n: int = 32,
        kappa: float = 1e5,
        seed: int = 42,
        phase_shift_step: int | None = None,
        noise_std: float = 0.0,
    ):
        self.m = m
        self.n = n
        self.kappa = kappa
        self.phase_shift_step = phase_shift_step
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

        # Each factor has condition number sqrt(kappa), so Kronecker product has kappa
        k_half = np.sqrt(kappa)
        self.A1, _ = make_spd_with_kappa(m, k_half, self.rng)
        self.B1, _ = make_spd_with_kappa(n, k_half, self.rng)
        self.A2, _ = make_spd_with_kappa(m, k_half, self.rng)
        self.B2, _ = make_spd_with_kappa(n, k_half, self.rng)

        self.W_star = self.rng.standard_normal((m, n)) * 0.5
        self.W_init = self.rng.standard_normal((m, n)) * 0.5
        self.step_count = 0

    def init_params(self) -> dict[str, np.ndarray]:
        self.step_count = 0
        return {"W": self.W_init.copy()}

    def _current_AB(self) -> tuple[np.ndarray, np.ndarray]:
        if self.phase_shift_step is not None and self.step_count >= self.phase_shift_step:
            return self.A2, self.B2
        return self.A1, self.B1

    def loss_and_grad(
        self, params: dict[str, np.ndarray], step: int | None = None
    ) -> tuple[float, dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
        if step is not None:
            self.step_count = step
        else:
            self.step_count += 1
        A, B = self._current_AB()
        D = params["W"] - self.W_star
        grad = A @ D @ B
        loss = 0.5 * float(np.sum(D * grad))
        if self.noise_std > 0.0:
            grad = grad + self.rng.standard_normal(grad.shape) * self.noise_std
        # Exact Kronecker curvature factors for K-FAC: (A, B)
        return loss, {"W": grad}, {"W": (A, B)}


class IllConditionedMLP:
    """3-layer MLP with ill-conditioned correlated input covariance and exact K-FAC factors."""

    def __init__(
        self,
        d_in: int = 32,
        d_hid: int = 32,
        d_out: int = 16,
        batch_size: int = 128,
        kappa_in: float = 1e4,
        seed: int = 123,
    ):
        rng = np.random.default_rng(seed)
        cov_half, _ = make_spd_with_kappa(d_in, np.sqrt(kappa_in), rng)
        X_raw = rng.standard_normal((batch_size, d_in))
        self.X = X_raw @ cov_half
        self.X /= np.sqrt(np.mean(self.X ** 2))

        # Teacher network
        W1_t = rng.standard_normal((d_hid, d_in)) / np.sqrt(d_in)
        W2_t = rng.standard_normal((d_hid, d_hid)) / np.sqrt(d_hid)
        W3_t = rng.standard_normal((d_out, d_hid)) / np.sqrt(d_hid)
        h1_t = np.tanh(self.X @ W1_t.T)
        h2_t = np.tanh(h1_t @ W2_t.T)
        self.Y = h2_t @ W3_t.T

        self.init_w = {
            "W1": rng.standard_normal((d_hid, d_in)) / np.sqrt(d_in),
            "W2": rng.standard_normal((d_hid, d_hid)) / np.sqrt(d_hid),
            "W3": rng.standard_normal((d_out, d_hid)) / np.sqrt(d_hid),
        }

    def init_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.init_w.items()}

    def loss_and_grad(
        self, params: dict[str, np.ndarray]
    ) -> tuple[float, dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
        B = self.X.shape[0]
        W1, W2, W3 = params["W1"], params["W2"], params["W3"]

        z1 = self.X @ W1.T
        h1 = np.tanh(z1)
        z2 = h1 @ W2.T
        h2 = np.tanh(z2)
        pred = h2 @ W3.T

        diff = pred - self.Y
        loss = 0.5 * float(np.mean(np.sum(diff * diff, axis=1)))

        # Backprop
        dz3 = diff / B  # (B, d_out)
        gW3 = dz3.T @ h2
        dh2 = dz3 @ W3
        dz2 = dh2 * (1.0 - h2 * h2)
        gW2 = dz2.T @ h1
        dh1 = dz2 @ W2
        dz1 = dh1 * (1.0 - h1 * h1)
        gW1 = dz1.T @ self.X

        # Exact K-FAC factors: (B_cov = B * dz^T dz, A_cov = a^T a / B)
        kfac = {
            "W1": ((dz1.T @ dz1) * B, (self.X.T @ self.X) / B),
            "W2": ((dz2.T @ dz2) * B, (h1.T @ h1) / B),
            "W3": ((dz3.T @ dz3) * B, (h2.T @ h2) / B),
        }
        return loss, {"W1": gW1, "W2": gW2, "W3": gW3}, kfac


class TransformerBlockWorkload:
    """Single Pre-RMSNorm Transformer block (Q/K/V/O attention + 2-layer FFN)."""

    def __init__(
        self,
        d_model: int = 24,
        d_ff: int = 48,
        seq_len: int = 12,
        batch_size: int = 16,
        kappa_in: float = 1e3,
        seed: int = 7,
    ):
        self.d_model = d_model
        self.d_ff = d_ff
        self.seq_len = seq_len
        self.batch_size = batch_size
        rng = np.random.default_rng(seed)

        cov_half, _ = make_spd_with_kappa(d_model, np.sqrt(kappa_in), rng)
        X_raw = rng.standard_normal((batch_size, seq_len, d_model))
        self.X = X_raw @ cov_half
        self.X /= np.sqrt(np.mean(self.X ** 2))

        def _init_block(r: np.random.Generator) -> dict[str, np.ndarray]:
            return {
                "Wq": r.standard_normal((d_model, d_model)) / np.sqrt(d_model),
                "Wk": r.standard_normal((d_model, d_model)) / np.sqrt(d_model),
                "Wv": r.standard_normal((d_model, d_model)) / np.sqrt(d_model),
                "Wo": r.standard_normal((d_model, d_model)) / np.sqrt(d_model),
                "W1": r.standard_normal((d_ff, d_model)) / np.sqrt(d_model),
                "W2": r.standard_normal((d_model, d_ff)) / np.sqrt(d_ff),
            }

        teacher = _init_block(rng)
        self.Y, _ = self._forward(self.X, teacher)
        self.init_w = _init_block(rng)

    def init_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.init_w.items()}

    @staticmethod
    def _rmsnorm_fwd(x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return x * inv_rms, inv_rms

    @staticmethod
    def _rmsnorm_bwd(dy: np.ndarray, x: np.ndarray, inv_rms: np.ndarray) -> np.ndarray:
        d = x.shape[-1]
        y = x * inv_rms
        dot = np.sum(dy * y, axis=-1, keepdims=True) / d
        return inv_rms * (dy - y * dot)

    def _forward(self, X: np.ndarray, p: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
        d = self.d_model
        scale = 1.0 / np.sqrt(d)
        xn1, inv1 = self._rmsnorm_fwd(X)
        Q = xn1 @ p["Wq"].T
        K = xn1 @ p["Wk"].T
        V = xn1 @ p["Wv"].T
        scores = np.matmul(Q, np.swapaxes(K, -1, -2)) * scale
        scores_max = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - scores_max)
        attn = ex / np.sum(ex, axis=-1, keepdims=True)
        ctx = np.matmul(attn, V)
        attn_out = ctx @ p["Wo"].T
        H = X + attn_out

        xn2, inv2 = self._rmsnorm_fwd(H)
        ff1 = xn2 @ p["W1"].T
        ff_act = np.tanh(ff1)
        ff2 = ff_act @ p["W2"].T
        out = H + ff2
        cache = {
            "X": X, "xn1": xn1, "inv1": inv1, "Q": Q, "K": K, "V": V,
            "attn": attn, "ctx": ctx, "H": H, "xn2": xn2, "inv2": inv2,
            "ff_act": ff_act,
        }
        return out, cache

    def loss_and_grad(
        self, params: dict[str, np.ndarray]
    ) -> tuple[float, dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
        out, c = self._forward(self.X, params)
        B, S, d = self.X.shape
        N = B * S
        diff = out - self.Y
        loss = 0.5 * float(np.mean(np.sum(diff * diff, axis=-1)))

        dout = diff / N  # (B, S, d)
        # FFN backward
        dout_2d = dout.reshape(N, d)
        ff_act_2d = c["ff_act"].reshape(N, self.d_ff)
        gW2 = dout_2d.T @ ff_act_2d

        dff_act = dout @ params["W2"]
        dff1 = dff_act * (1.0 - c["ff_act"] ** 2)
        dff1_2d = dff1.reshape(N, self.d_ff)
        xn2_2d = c["xn2"].reshape(N, d)
        gW1 = dff1_2d.T @ xn2_2d

        dxn2 = dff1 @ params["W1"]
        dH = dout + self._rmsnorm_bwd(dxn2, c["H"], c["inv2"])

        # Attention backward
        dH_2d = dH.reshape(N, d)
        ctx_2d = c["ctx"].reshape(N, d)
        gWo = dH_2d.T @ ctx_2d

        dctx = dH @ params["Wo"]
        dattn = np.matmul(dctx, np.swapaxes(c["V"], -1, -2))
        dV = np.matmul(np.swapaxes(c["attn"], -1, -2), dctx)

        # Softmax backward
        sum_da = np.sum(dattn * c["attn"], axis=-1, keepdims=True)
        dscores = c["attn"] * (dattn - sum_da) * (1.0 / np.sqrt(d))

        dQ = np.matmul(dscores, c["K"])
        dK = np.matmul(np.swapaxes(dscores, -1, -2), c["Q"])

        xn1_2d = c["xn1"].reshape(N, d)
        dQ_2d, dK_2d, dV_2d = dQ.reshape(N, d), dK.reshape(N, d), dV.reshape(N, d)
        gWq = dQ_2d.T @ xn1_2d
        gWk = dK_2d.T @ xn1_2d
        gWv = dV_2d.T @ xn1_2d

        grads = {"Wq": gWq, "Wk": gWk, "Wv": gWv, "Wo": gWo, "W1": gW1, "W2": gW2}
        kfac = {
            "Wq": ((dQ_2d.T @ dQ_2d) * N, (xn1_2d.T @ xn1_2d) / N),
            "Wk": ((dK_2d.T @ dK_2d) * N, (xn1_2d.T @ xn1_2d) / N),
            "Wv": ((dV_2d.T @ dV_2d) * N, (xn1_2d.T @ xn1_2d) / N),
            "Wo": ((dH_2d.T @ dH_2d) * N, (ctx_2d.T @ ctx_2d) / N),
            "W1": ((dff1_2d.T @ dff1_2d) * N, (xn2_2d.T @ xn2_2d) / N),
            "W2": ((dout_2d.T @ dout_2d) * N, (ff_act_2d.T @ ff_act_2d) / N),
        }
        return loss, grads, kfac
