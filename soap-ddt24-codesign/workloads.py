"""Deterministic ill-conditioned workloads (kappa in [1e3, 1e5]) with all
linear layer dimensions divisible by 4 for exact 4x4 transposable 2:4 masking.

Workloads:
1. IllConditionedQuadratic: Matrix quadratic 0.5 * ||A_L (W - W*) A_R||_F^2 with
   controlled condition number kappa in [1e3, 1e5] and optional curvature eigenbasis
   rotation at the dense->sparse transition step (modeling distribution/active-manifold
   curvature shift).
2. IllConditionedMLP: 3-layer tanh MLP with ill-conditioned input covariance
   (kappa = 1e4), layer shapes (32, 32), (32, 32), (16, 32).
3. IllConditionedTransformerBlock: Pre-RMSNorm Attention + FFN Transformer block
   with ill-conditioned token spectrum (kappa = 1e3) and all weight matrices
   divisible by 4.
"""

from __future__ import annotations

import numpy as np


def _make_ill_conditioned_matrix(
    rng: np.random.Generator, dim: int, kappa: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create SPD matrix Q diag(s) Q^T with condition number kappa."""
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    sv = np.geomspace(1.0, 1.0 / np.sqrt(kappa), dim)
    A = Q @ np.diag(sv) @ Q.T
    return A, Q, sv


class IllConditionedQuadratic:
    """Matrix regression L(W) = 0.5 * scale * ||A_L (W - W*) A_R||_F^2.

    Left Hessian ~ A_L^2 (cond = sqrt(kappa)), right Hessian ~ A_R^2 (cond = sqrt(kappa)),
    giving Kronecker Hessian condition number = kappa.
    If shift_step is provided, rotates the curvature eigenbasis at step == shift_step
    to test eigenbasis staleness across the dense->sparse phase transition.
    """

    def __init__(
        self,
        dim: int = 32,
        kappa: float = 1e5,
        seed: int = 101,
        shift_step: int | None = None,
    ):
        assert dim % 4 == 0
        self.dim = dim
        self.kappa = kappa
        self.shift_step = shift_step
        rng = np.random.default_rng(seed)
        k_half = np.sqrt(kappa)
        self.A_L_pre, _, _ = _make_ill_conditioned_matrix(rng, dim, k_half)
        self.A_R_pre, _, _ = _make_ill_conditioned_matrix(rng, dim, k_half)
        self.A_L_post, _, _ = _make_ill_conditioned_matrix(rng, dim, k_half)
        self.A_R_post, _, _ = _make_ill_conditioned_matrix(rng, dim, k_half)
        self.W_star = rng.standard_normal((dim, dim)) / np.sqrt(dim)
        self.W_init = rng.standard_normal((dim, dim)) * 0.5 / np.sqrt(dim)

        init_res = self.A_L_pre @ (self.W_init - self.W_star) @ self.A_R_pre
        self.scale = 1.0 / max(0.5 * float(np.sum(init_res * init_res)), 1e-12)
        self._step = 0

    def init_params(self) -> dict[str, np.ndarray]:
        self._step = 0
        return {"W": self.W_init.copy()}

    def set_step(self, step: int) -> None:
        self._step = step

    def _active_factors(self) -> tuple[np.ndarray, np.ndarray]:
        if self.shift_step is not None and self._step > self.shift_step:
            return self.A_L_post, self.A_R_post
        return self.A_L_pre, self.A_R_pre

    def loss_and_grads(self, params: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
        A_L, A_R = self._active_factors()
        W = params["W"]
        diff = W - self.W_star
        R = A_L @ diff @ A_R
        loss = 0.5 * self.scale * float(np.sum(R * R))
        grad_W = self.scale * (A_L.T @ R @ A_R.T)
        return loss, {"W": grad_W}


class IllConditionedMLP:
    """3-layer tanh MLP with ill-conditioned input spectrum (kappa = 1e4).

    Layer shapes:
      W1: (32, 32), W2: (32, 32), W3: (16, 32)  -- all divisible by 4.
    """

    def __init__(self, kappa: float = 1e4, n_samples: int = 128, seed: int = 202):
        self.kappa = kappa
        rng = np.random.default_rng(seed)
        d_in, d_h, d_out = 32, 32, 16
        self.shapes = {"W1": (d_h, d_in), "W2": (d_h, d_h), "W3": (d_out, d_h)}

        Q, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
        sv = np.geomspace(1.0, 1.0 / np.sqrt(kappa), d_in)
        Z = rng.standard_normal((n_samples, d_in))
        self.X = Z @ np.diag(sv) @ Q.T
        self.X = self.X / (np.linalg.norm(self.X, axis=1, keepdims=True).mean() + 1e-12) * np.sqrt(d_in)

        W1_t = rng.standard_normal((d_h, d_in)) * np.sqrt(2.0 / d_in)
        W2_t = rng.standard_normal((d_h, d_h)) * np.sqrt(2.0 / d_h)
        W3_t = rng.standard_normal((d_out, d_h)) * np.sqrt(2.0 / d_h)
        h1 = np.tanh(self.X @ W1_t.T)
        h2 = np.tanh(h1 @ W2_t.T)
        self.Y = h2 @ W3_t.T

        self._init = {
            "W1": rng.standard_normal((d_h, d_in)) * np.sqrt(1.0 / d_in),
            "W2": rng.standard_normal((d_h, d_h)) * np.sqrt(1.0 / d_h),
            "W3": rng.standard_normal((d_out, d_h)) * np.sqrt(1.0 / d_h),
        }

    def init_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._init.items()}

    def set_step(self, step: int) -> None:
        pass

    def loss_and_grads(self, params: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
        W1, W2, W3 = params["W1"], params["W2"], params["W3"]
        N = self.X.shape[0]

        z1 = self.X @ W1.T
        h1 = np.tanh(z1)
        z2 = h1 @ W2.T
        h2 = np.tanh(z2)
        pred = h2 @ W3.T

        err = pred - self.Y
        loss = 0.5 * float(np.mean(np.sum(err * err, axis=1)))

        dpred = err / N
        gW3 = dpred.T @ h2
        dh2 = dpred @ W3
        dz2 = dh2 * (1.0 - h2 * h2)
        gW2 = dz2.T @ h1
        dh1 = dz2 @ W2
        dz1 = dh1 * (1.0 - h1 * h1)
        gW1 = dz1.T @ self.X

        return loss, {"W1": gW1, "W2": gW2, "W3": gW3}


class IllConditionedTransformerBlock:
    """Pre-RMSNorm Attention + FFN Transformer block with ill-conditioned token
    embeddings (kappa = 1e3). All projection matrices are divisible by 4:
      WQ, WK, WV, WO: (24, 24)
      W_up: (48, 24), W_down: (24, 48)
    """

    def __init__(self, kappa: float = 1e3, batch: int = 8, seq: int = 12, d: int = 24, seed: int = 303):
        assert d % 4 == 0
        self.kappa = kappa
        self.batch = batch
        self.seq = seq
        self.d = d
        self.d_ff = 2 * d
        rng = np.random.default_rng(seed)

        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        sv = np.geomspace(1.0, 1.0 / np.sqrt(kappa), d)
        X_raw = rng.standard_normal((batch, seq, d))
        self.X = (X_raw @ np.diag(sv) @ Q.T) * np.sqrt(d)

        scale_d = 0.5 / np.sqrt(d)
        scale_ff = 0.5 / np.sqrt(self.d_ff)
        teacher = {
            "WQ": rng.standard_normal((d, d)) * scale_d,
            "WK": rng.standard_normal((d, d)) * scale_d,
            "WV": rng.standard_normal((d, d)) * scale_d,
            "WO": rng.standard_normal((d, d)) * scale_d,
            "W_up": rng.standard_normal((self.d_ff, d)) * scale_d,
            "W_down": rng.standard_normal((d, self.d_ff)) * scale_ff,
        }
        self.Y = self._forward_only(teacher)

        self._init = {
            "WQ": rng.standard_normal((d, d)) * scale_d,
            "WK": rng.standard_normal((d, d)) * scale_d,
            "WV": rng.standard_normal((d, d)) * scale_d,
            "WO": rng.standard_normal((d, d)) * scale_d,
            "W_up": rng.standard_normal((self.d_ff, d)) * scale_d,
            "W_down": rng.standard_normal((d, self.d_ff)) * scale_ff,
        }

    def init_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._init.items()}

    def set_step(self, step: int) -> None:
        pass

    @staticmethod
    def _rmsnorm(x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return x / rms, rms

    @staticmethod
    def _rmsnorm_bwd(dy: np.ndarray, y: np.ndarray, rms: np.ndarray) -> np.ndarray:
        dot = np.mean(dy * y, axis=-1, keepdims=True)
        return (dy - y * dot) / rms

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        xm = x - np.max(x, axis=-1, keepdims=True)
        ex = np.exp(xm)
        return ex / np.sum(ex, axis=-1, keepdims=True)

    def _forward_only(self, params: dict[str, np.ndarray]) -> np.ndarray:
        _, _, D = self.X.shape
        x_norm, _ = self._rmsnorm(self.X)
        Q = x_norm @ params["WQ"].T
        K = x_norm @ params["WK"].T
        V = x_norm @ params["WV"].T
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(D)
        attn = self._softmax(scores)
        ctx = np.matmul(attn, V)
        h = self.X + ctx @ params["WO"].T

        h_norm, _ = self._rmsnorm(h)
        u = np.tanh(h_norm @ params["W_up"].T)
        out = h + u @ params["W_down"].T
        return out

    def loss_and_grads(self, params: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
        B, S, D = self.X.shape
        inv_sqrt_d = 1.0 / np.sqrt(D)

        x_norm, x_rms = self._rmsnorm(self.X)
        Q = x_norm @ params["WQ"].T
        K = x_norm @ params["WK"].T
        V = x_norm @ params["WV"].T
        scores = np.matmul(Q, K.transpose(0, 2, 1)) * inv_sqrt_d
        attn = self._softmax(scores)
        ctx = np.matmul(attn, V)
        h = self.X + ctx @ params["WO"].T

        h_norm, h_rms = self._rmsnorm(h)
        z_up = h_norm @ params["W_up"].T
        u = np.tanh(z_up)
        out = h + u @ params["W_down"].T

        err = out - self.Y
        loss = 0.5 * float(np.mean(np.sum(err * err, axis=-1)))

        dout = err / (B * S)
        gW_down = np.einsum("bsd,bsf->df", dout, u)
        du = dout @ params["W_down"]
        dz_up = du * (1.0 - u * u)
        gW_up = np.einsum("bsf,bsd->fd", dz_up, h_norm)
        dh_norm = dz_up @ params["W_up"]
        dh = dout + self._rmsnorm_bwd(dh_norm, h_norm, h_rms)

        gWO = np.einsum("bsd,bse->de", dh, ctx)
        dctx = dh @ params["WO"]
        dattn = np.matmul(dctx, V.transpose(0, 2, 1))
        dV = np.matmul(attn.transpose(0, 2, 1), dctx)

        dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True))
        dQ = np.matmul(dscores, K) * inv_sqrt_d
        dK = np.matmul(dscores.transpose(0, 2, 1), Q) * inv_sqrt_d

        gWQ = np.einsum("bsd,bse->de", dQ, x_norm)
        gWK = np.einsum("bsd,bse->de", dK, x_norm)
        gWV = np.einsum("bsd,bse->de", dV, x_norm)

        return loss, {
            "WQ": gWQ,
            "WK": gWK,
            "WV": gWV,
            "WO": gWO,
            "W_up": gW_up,
            "W_down": gW_down,
        }
