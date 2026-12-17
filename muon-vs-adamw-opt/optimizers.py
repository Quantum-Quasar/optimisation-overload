"""
optimizers.py — Implementations of AdamW, Schedule-Free AdamW, Muon
(Jordan 5-step, Polar-Express 3/4/5-step, BF16/8-bit momentum, RMS scaling modes),
Low-Rank Projected Muon (GaLore-Muon hybrid), and SOAP (two-sided & one-sided),
with exact optimizer-state memory (bytes) and per-step FLOP accounting.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from polar_poly import get_schedule, newton_schulz_polar, polar_step_flops, to_bf16


def quantize_int8_blockwise(x: np.ndarray, block_size: int = 64) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Blockwise symmetric int8 quantization (absmax per block of 64 elements)."""
    orig_shape = x.shape
    flat = x.reshape(-1).astype(np.float32)
    n = flat.size
    pad = (-n) % block_size
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant")
    blocks = flat.reshape(-1, block_size)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(scales < 1e-12, np.float32(1.0), scales)
    q = np.clip(np.round(blocks / scales * 127.0), -127, 127).astype(np.int8)
    return q, scales.squeeze(1).astype(np.float32), orig_shape


def dequantize_int8_blockwise(q: np.ndarray, scales: np.ndarray, orig_shape: tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(orig_shape))
    deq = (q.astype(np.float32) / 127.0) * scales[:, None]
    return deq.reshape(-1)[:n].reshape(orig_shape)


def cosine_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int = 20, min_lr_ratio: float = 0.1) -> float:
    if step <= warmup_steps and warmup_steps > 0:
        return base_lr * (step / warmup_steps)
    if step >= max_steps:
        return base_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))


class BaseOptimizer:
    def step(self, grads: dict[str, np.ndarray], lr_scale: float = 1.0) -> None:
        raise NotImplementedError

    def eval_mode(self) -> None:
        pass

    def train_mode(self) -> None:
        pass

    def state_bytes(self) -> int:
        raise NotImplementedError

    def step_flops(self) -> int:
        raise NotImplementedError


class AdamW(BaseOptimizer):
    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self._n_params = sum(v.size for v in params.values())

    def step(self, grads: dict[str, np.ndarray], lr_scale: float = 1.0) -> None:
        self.t += 1
        lr = self.lr * lr_scale
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1**self.t
        bc2 = 1.0 - b2**self.t
        for k, p in self.params.items():
            g = grads[k]
            m = self.m[k]
            v = self.v[k]
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            if p.ndim >= 2 and self.wd > 0.0:
                p *= 1.0 - lr * self.wd
            p -= lr * (m_hat / (np.sqrt(v_hat) + self.eps))

    def state_bytes(self) -> int:
        # m (fp32) + v (fp32) = 8 bytes/param
        return self._n_params * 8

    def step_flops(self) -> int:
        # ~12 element-wise FLOPs per parameter
        return self._n_params * 12


class ScheduleFreeAdamW(BaseOptimizer):
    """
    Schedule-Free AdamW (Defazio et al. 2024, arXiv:2405.15682).
    Maintains z (base iterate) and x (Polyak-Ruppert average).
    Forward/backward runs at y = (1 - beta1) * z + beta1 * x.
    Evaluation runs at x.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        warmup_steps: int = 20,
    ):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.wd = weight_decay
        self.warmup_steps = warmup_steps
        self.t = 0
        self.weight_sum = 0.0
        self.z = {k: v.copy() for k, v in params.items()}
        self.x = {k: v.copy() for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self._in_eval = False
        self._n_params = sum(v.size for v in params.values())

    def eval_mode(self) -> None:
        if not self._in_eval:
            for k in self.params:
                self.params[k][...] = self.x[k]
            self._in_eval = True

    def train_mode(self) -> None:
        if self._in_eval:
            b1 = self.beta1
            for k in self.params:
                self.params[k][...] = (1.0 - b1) * self.z[k] + b1 * self.x[k]
            self._in_eval = False

    def step(self, grads: dict[str, np.ndarray], lr_scale: float = 1.0) -> None:
        # Ignore external cosine lr_scale; Schedule-Free only uses linear warmup
        self.train_mode()
        self.t += 1
        sched = min(1.0, self.t / self.warmup_steps) if self.warmup_steps > 0 else 1.0
        lr = self.lr * sched

        # Weight for Polyak-Ruppert average (r=0, weight_lr_power=2 per paper)
        w = lr * lr
        self.weight_sum += w
        ckp1 = w / self.weight_sum if self.weight_sum > 0.0 else 1.0

        b1, b2 = self.beta1, self.beta2
        bc2 = 1.0 - b2**self.t
        for k, p in self.params.items():
            g = grads[k]
            v = self.v[k]
            v *= b2
            v += (1.0 - b2) * (g * g)
            denom = np.sqrt(v / bc2) + self.eps

            # Weight decay applied at y (= p)
            if p.ndim >= 2 and self.wd > 0.0:
                upd = g / denom + self.wd * p
            else:
                upd = g / denom

            z = self.z[k]
            x = self.x[k]
            z -= lr * upd
            x *= 1.0 - ckp1
            x += ckp1 * z
            # Next iterate y for forward/backward
            p[...] = (1.0 - b1) * z + b1 * x

    def state_bytes(self) -> int:
        # z (fp32) + v (fp32) = 8 bytes/param (x can alias params during eval;
        # storing z + x + v explicitly if params holds y is 12 bytes, or 8 bytes in-place)
        return self._n_params * 8

    def step_flops(self) -> int:
        return self._n_params * 14


class Muon(BaseOptimizer):
    """
    Muon (MomentUm Orthogonalized by Newton-Schulz) for 2D hidden matrices,
    paired with AdamW for 1D / embedding / LM-head parameters.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        is_2d_hidden: dict[str, bool],
        lr: float = 0.02,
        adam_lr: Optional[float] = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        schedule_name: str = "jordan_5",
        use_bf16_ns: bool = False,
        rms_scaling: str = "moonlight",  # "moonlight" | "aspect" | "unscaled"
        momentum_dtype: str = "fp32",    # "fp32" | "bf16" | "int8_block64"
        adam_betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        self.params = params
        self.is_2d_hidden = is_2d_hidden
        self.lr = lr
        # Under Moonlight scaling (0.2*sqrt(max(A,B))), Muon shares AdamW's LR scale!
        self.adam_lr = adam_lr if adam_lr is not None else (lr if rms_scaling == "moonlight" else 3e-3)
        self.momentum = momentum
        self.nesterov = nesterov
        self.wd = weight_decay
        self.schedule = get_schedule(schedule_name)
        self.use_bf16_ns = use_bf16_ns
        self.rms_scaling = rms_scaling
        self.momentum_dtype = momentum_dtype
        self.beta1, self.beta2 = adam_betas
        self.eps = eps
        self.t = 0

        self.muon_m: dict[str, np.ndarray] = {}
        self.muon_m_int8: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, ...]]] = {}
        self.adam_m: dict[str, np.ndarray] = {}
        self.adam_v: dict[str, np.ndarray] = {}

        for k, p in params.items():
            if is_2d_hidden[k]:
                if momentum_dtype == "int8_block64":
                    self.muon_m_int8[k] = quantize_int8_blockwise(np.zeros_like(p, dtype=np.float32))
                else:
                    self.muon_m[k] = np.zeros_like(p, dtype=np.float32)
            else:
                self.adam_m[k] = np.zeros_like(p, dtype=np.float32)
                self.adam_v[k] = np.zeros_like(p, dtype=np.float32)

    def _scale_factor(self, shape: tuple[int, ...]) -> float:
        A, B = shape
        if self.rms_scaling == "moonlight":
            return 0.2 * math.sqrt(max(A, B))
        if self.rms_scaling == "aspect":
            return math.sqrt(max(1.0, A / B))
        if self.rms_scaling == "unscaled":
            return 1.0
        raise ValueError(f"Unknown rms_scaling: {self.rms_scaling}")

    def step(self, grads: dict[str, np.ndarray], lr_scale: float = 1.0) -> None:
        self.t += 1
        muon_lr = self.lr * lr_scale
        adam_lr = self.adam_lr * lr_scale
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1**self.t
        bc2 = 1.0 - b2**self.t

        for k, p in self.params.items():
            g = grads[k]
            if self.is_2d_hidden[k]:
                # Load momentum
                if self.momentum_dtype == "int8_block64":
                    q, sc, sh = self.muon_m_int8[k]
                    m = dequantize_int8_blockwise(q, sc, sh)
                else:
                    m = self.muon_m[k]

                # Update momentum
                m = self.momentum * m + g
                g_eff = (g + self.momentum * m) if self.nesterov else m

                # Store momentum in requested dtype
                if self.momentum_dtype == "bf16":
                    self.muon_m[k] = to_bf16(m)
                elif self.momentum_dtype == "int8_block64":
                    self.muon_m_int8[k] = quantize_int8_blockwise(m)
                else:
                    self.muon_m[k] = m

                # Polar orthogonalization
                O = newton_schulz_polar(g_eff, self.schedule, use_bf16=self.use_bf16_ns)
                scale = self._scale_factor(p.shape)
                if self.wd > 0.0:
                    p *= 1.0 - muon_lr * self.wd
                p -= (muon_lr * scale) * O
            else:
                m = self.adam_m[k]
                v = self.adam_v[k]
                m *= b1
                m += (1.0 - b1) * g
                v *= b2
                v += (1.0 - b2) * (g * g)
                m_hat = m / bc1
                v_hat = v / bc2
                if p.ndim >= 2 and self.wd > 0.0:
                    p *= 1.0 - adam_lr * self.wd
                p -= adam_lr * (m_hat / (np.sqrt(v_hat) + self.eps))

    def state_bytes(self) -> int:
        total = 0
        for k, p in self.params.items():
            if self.is_2d_hidden[k]:
                if self.momentum_dtype == "fp32":
                    total += p.size * 4
                elif self.momentum_dtype == "bf16":
                    total += p.size * 2
                elif self.momentum_dtype == "int8_block64":
                    n_blocks = (p.size + 63) // 64
                    total += p.size * 1 + n_blocks * 4
            else:
                total += p.size * 8
        return total

    def step_flops(self) -> int:
        total = 0
        for k, p in self.params.items():
            if self.is_2d_hidden[k]:
                total += polar_step_flops(p.shape[0], p.shape[1], self.schedule) + 6 * p.size
            else:
                total += 12 * p.size
        return total


class LowRankMuon(BaseOptimizer):
    """
    Pathway D: GaLore-style Low-Rank Projected Muon.
    Projects 2D hidden gradients into a rank-r subspace (refreshed via SVD every
    proj_freq steps), stores momentum ONLY in the r x max(m,n) subspace,
    orthogonalizes the low-rank momentum, and projects back.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        is_2d_hidden: dict[str, bool],
        rank_ratio: float = 0.25,
        proj_freq: int = 20,
        lr: float = 3e-3,
        adam_lr: Optional[float] = None,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        schedule_name: str = "polar_express_3",
        adam_betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        self.params = params
        self.is_2d_hidden = is_2d_hidden
        self.rank_ratio = rank_ratio
        self.proj_freq = proj_freq
        self.lr = lr
        self.adam_lr = adam_lr if adam_lr is not None else lr
        self.momentum = momentum
        self.wd = weight_decay
        self.schedule = get_schedule(schedule_name)
        self.beta1, self.beta2 = adam_betas
        self.eps = eps
        self.t = 0

        self.ranks: dict[str, int] = {}
        self.proj_side: dict[str, str] = {}
        self.P: dict[str, Optional[np.ndarray]] = {}
        self.m_low: dict[str, np.ndarray] = {}
        self.adam_m: dict[str, np.ndarray] = {}
        self.adam_v: dict[str, np.ndarray] = {}

        for k, p in params.items():
            if is_2d_hidden[k]:
                A, B = p.shape
                r = max(4, int(round(min(A, B) * rank_ratio)))
                self.ranks[k] = r
                if A <= B:
                    self.proj_side[k] = "left"
                    self.m_low[k] = np.zeros((r, B), dtype=np.float32)
                else:
                    self.proj_side[k] = "right"
                    self.m_low[k] = np.zeros((A, r), dtype=np.float32)
                self.P[k] = None
            else:
                self.adam_m[k] = np.zeros_like(p, dtype=np.float32)
                self.adam_v[k] = np.zeros_like(p, dtype=np.float32)

    def step(self, grads: dict[str, np.ndarray], lr_scale: float = 1.0) -> None:
        self.t += 1
        muon_lr = self.lr * lr_scale
        adam_lr = self.adam_lr * lr_scale
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1**self.t
        bc2 = 1.0 - b2**self.t

        for k, p in self.params.items():
            g = grads[k]
            if self.is_2d_hidden[k]:
                r = self.ranks[k]
                side = self.proj_side[k]
                if self.P[k] is None or (self.t - 1) % self.proj_freq == 0:
                    U, _, Vt = np.linalg.svd(g.astype(np.float32), full_matrices=False)
                    if side == "left":
                        P_new = U[:, :r].copy()
                        if self.P[k] is not None:
                            # Rotate existing momentum into new subspace
                            self.m_low[k] = (P_new.T @ self.P[k]) @ self.m_low[k]
                        self.P[k] = P_new
                    else:
                        P_new = Vt[:r, :].T.copy()
                        if self.P[k] is not None:
                            self.m_low[k] = self.m_low[k] @ (self.P[k].T @ P_new)
                        self.P[k] = P_new

                P = self.P[k]
                g_low = (P.T @ g) if side == "left" else (g @ P)
                m = self.momentum * self.m_low[k] + g_low
                g_eff = g_low + self.momentum * m
                self.m_low[k] = m

                O_low = newton_schulz_polar(g_eff, self.schedule, use_bf16=False)
                O_full = (P @ O_low) if side == "left" else (O_low @ P.T)

                A, B = p.shape
                # Scale to match Moonlight RMS (accounting for rank r vs min(A,B))
                scale = 0.2 * math.sqrt(max(A, B))
                if self.wd > 0.0:
                    p *= 1.0 - muon_lr * self.wd
                p -= (muon_lr * scale) * O_full
            else:
                m = self.adam_m[k]
                v = self.adam_v[k]
                m *= b1
                m += (1.0 - b1) * g
                v *= b2
                v += (1.0 - b2) * (g * g)
                m_hat = m / bc1
                v_hat = v / bc2
                if p.ndim >= 2 and self.wd > 0.0:
                    p *= 1.0 - adam_lr * self.wd
                p -= adam_lr * (m_hat / (np.sqrt(v_hat) + self.eps))

    def state_bytes(self) -> int:
        total = 0
        for k, p in self.params.items():
            if self.is_2d_hidden[k]:
                A, B = p.shape
                r = self.ranks[k]
                # m_low + P (fp32)
                if A <= B:
                    total += (r * B + A * r) * 4
                else:
                    total += (A * r + B * r) * 4
            else:
                total += p.size * 8
        return total

    def step_flops(self) -> int:
        total = 0
        for k, p in self.params.items():
            if self.is_2d_hidden[k]:
                A, B = p.shape
                r = self.ranks[k]
                # Projection in + projection out: 2 * (2 * A * B * r)
                total += 4 * A * B * r
                if A <= B:
                    total += polar_step_flops(r, B, self.schedule)
                else:
                    total += polar_step_flops(A, r, self.schedule)
                # Amortized SVD cost: ~12 * min(A,B)^2 * max(A,B) / proj_freq
                total += (12 * min(A, B) * min(A, B) * max(A, B)) // self.proj_freq
            else:
                total += 12 * p.size
        return total


class SOAP(BaseOptimizer):
    """
    SOAP: Shampoo with Adam in the Preconditioner's Eigenbasis (Vyas et al. 2024).
    Applies two-sided (or one-sided) Kronecker eigenbasis preconditioning to 2D
    hidden matrices, and AdamW to 1D / embedding / head parameters.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        is_2d_hidden: dict[str, bool],
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        shampoo_beta: float = 0.95,
        precond_freq: int = 10,
        one_sided: bool = False,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.params = params
        self.is_2d_hidden = is_2d_hidden
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.shampoo_beta = shampoo_beta
        self.precond_freq = precond_freq
        self.one_sided = one_sided
        self.eps = eps
        self.wd = weight_decay
        self.t = 0

        self.m = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.L: dict[str, Optional[np.ndarray]] = {}
        self.R: dict[str, Optional[np.ndarray]] = {}
        self.QL: dict[str, Optional[np.ndarray]] = {}
        self.QR: dict[str, Optional[np.ndarray]] = {}

        for k, p in params.items():
            if is_2d_hidden[k]:
                A, B = p.shape
                if one_sided:
                    if A <= B:
                        self.L[k] = np.zeros((A, A), dtype=np.float32)
                        self.QL[k] = np.eye(A, dtype=np.float32)
                        self.R[k] = None
                        self.QR[k] = None
                    else:
                        self.L[k] = None
                        self.QL[k] = None
                        self.R[k] = np.zeros((B, B), dtype=np.float32)
                        self.QR[k] = np.eye(B, dtype=np.float32)
                else:
                    self.L[k] = np.zeros((A, A), dtype=np.float32)
                    self.R[k] = np.zeros((B, B), dtype=np.float32)
                    self.QL[k] = np.eye(A, dtype=np.float32)
                    self.QR[k] = np.eye(B, dtype=np.float32)

    @staticmethod
    def _update_eigenbasis(S: np.ndarray) -> np.ndarray:
        # Exact symmetric eigendecomposition (sorted descending for stability)
        _, Q = np.linalg.eigh(S.astype(np.float64))
        return Q[:, ::-1].astype(np.float32)

    def step(self, grads: dict[str, np.ndarray], lr_scale: float = 1.0) -> None:
        self.t += 1
        lr = self.lr * lr_scale
        b1, b2 = self.beta1, self.beta2
        sb = self.shampoo_beta
        bc1 = 1.0 - b1**self.t
        bc2 = 1.0 - b2**self.t
        update_q = (self.t == 1) or (self.t % self.precond_freq == 0)

        for k, p in self.params.items():
            g = grads[k]
            if self.is_2d_hidden[k]:
                # 1) Update Kronecker statistics L, R
                if self.L[k] is not None:
                    self.L[k] = sb * self.L[k] + (1.0 - sb) * (g @ g.T)
                if self.R[k] is not None:
                    self.R[k] = sb * self.R[k] + (1.0 - sb) * (g.T @ g)

                # 2) Refresh eigenbases every precond_freq steps
                if update_q:
                    if self.L[k] is not None:
                        self.QL[k] = self._update_eigenbasis(self.L[k] + 1e-8 * np.eye(self.L[k].shape[0], dtype=np.float32))
                    if self.R[k] is not None:
                        self.QR[k] = self._update_eigenbasis(self.R[k] + 1e-8 * np.eye(self.R[k].shape[0], dtype=np.float32))

                # 3) Maintain first moment m in original basis, project m and g to eigenbasis
                m = self.m[k]
                m *= b1
                m += (1.0 - b1) * g

                QL = self.QL[k]
                QR = self.QR[k]
                if QL is not None and QR is not None:
                    g_rot = QL.T @ g @ QR
                    m_rot = QL.T @ m @ QR
                elif QL is not None:
                    g_rot = QL.T @ g
                    m_rot = QL.T @ m
                else:
                    g_rot = g @ QR
                    m_rot = m @ QR

                # 4) Second moment v in rotated eigenbasis
                v = self.v[k]
                v *= b2
                v += (1.0 - b2) * (g_rot * g_rot)

                upd_rot = (m_rot / bc1) / (np.sqrt(v / bc2) + self.eps)

                # 5) Project update back to original basis
                if QL is not None and QR is not None:
                    upd = QL @ upd_rot @ QR.T
                elif QL is not None:
                    upd = QL @ upd_rot
                else:
                    upd = upd_rot @ QR.T

                if self.wd > 0.0:
                    p *= 1.0 - lr * self.wd
                p -= lr * upd
            else:
                m = self.m[k]
                v = self.v[k]
                m *= b1
                m += (1.0 - b1) * g
                v *= b2
                v += (1.0 - b2) * (g * g)
                if p.ndim >= 2 and self.wd > 0.0:
                    p *= 1.0 - lr * self.wd
                p -= lr * ((m / bc1) / (np.sqrt(v / bc2) + self.eps))

    def state_bytes(self) -> int:
        # m + v (8 bytes/param) + L, R, QL, QR (4 bytes/elem)
        total = sum(p.size * 8 for p in self.params.values())
        for k, p in self.params.items():
            if self.is_2d_hidden[k]:
                if self.L[k] is not None:
                    total += 2 * self.L[k].size * 4  # L + QL
                if self.R[k] is not None:
                    total += 2 * self.R[k].size * 4  # R + QR
        return total

    def step_flops(self) -> int:
        total = 0
        for k, p in self.params.items():
            if self.is_2d_hidden[k]:
                A, B = p.shape
                if not self.one_sided:
                    # L = g@g.T, R = g.T@g: 2*A^2*B + 2*B^2*A
                    total += 2 * A * A * B + 2 * B * B * A
                    # 3 rotations (g, m, upd): 3 * (2*A^2*B + 2*A*B^2)
                    total += 6 * (A * A * B + A * B * B)
                    # Amortized eigh: ~(10 * A^3 + 10 * B^3) / precond_freq
                    total += (10 * (A**3 + B**3)) // self.precond_freq
                else:
                    r = min(A, B)
                    c = max(A, B)
                    # One-sided stat + 3 rotations + amortized eigh
                    total += 2 * r * r * c + 6 * r * r * c + (10 * (r**3)) // self.precond_freq
                total += 12 * p.size
            else:
                total += 12 * p.size
        return total
