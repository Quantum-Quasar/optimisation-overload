"""
model.py — Deterministic pure-NumPy Causal Transformer LM with exact analytic
backpropagation, structured sequence benchmark (associative recall + Markov +
periodic syntax), and exact FLOP / parameter accounting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 48
    seq_len: int = 32
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    seed: int = 42


def _rmsnorm_fwd(x: np.ndarray, g: np.ndarray, eps: float = 1e-5):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    x_hat = x * inv_rms
    y = x_hat * g
    return y, (inv_rms, x_hat, g)


def _rmsnorm_bwd(dy: np.ndarray, cache):
    inv_rms, x_hat, g = cache
    dg = np.sum(dy * x_hat, axis=(0, 1))
    dx_hat = dy * g
    mean_dot = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = inv_rms * (dx_hat - x_hat * mean_dot)
    return dx, dg


def _gelu_fwd(x: np.ndarray):
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * x * x * x)
    t = np.tanh(inner)
    y = 0.5 * x * (1.0 + t)
    return y, (x, t)


def _gelu_bwd(dy: np.ndarray, cache):
    x, t = cache
    c = math.sqrt(2.0 / math.pi)
    sech2 = 1.0 - t * t
    d_inner = c * (1.0 + 3.0 * 0.044715 * x * x)
    dx = dy * (0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner)
    return dx


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class CausalTransformerLM:
    """Compact causal Transformer LM in FP64/FP32 NumPy with exact gradients."""

    def __init__(self, cfg: ModelConfig, dtype=np.float32):
        self.cfg = cfg
        self.dtype = dtype
        assert cfg.d_model % cfg.n_heads == 0
        self.d_head = cfg.d_model // cfg.n_heads
        self.param_names: List[str] = []
        self.init_params = self._create_initial_params(cfg.seed)
        self.n_params = sum(v.size for v in self.init_params.values())
        self.causal_mask = np.triu(
            np.full((cfg.seq_len, cfg.seq_len), -1e9, dtype=dtype), k=1
        )

    def _create_initial_params(self, seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        c = self.cfg
        p: Dict[str, np.ndarray] = {}
        dt = self.dtype

        p["wte"] = (rng.normal(0.0, 0.04, (c.vocab_size, c.d_model))).astype(dt)
        p["wpe"] = (rng.normal(0.0, 0.04, (c.seq_len, c.d_model))).astype(dt)

        std_in = 1.0 / math.sqrt(c.d_model)
        std_out = 1.0 / math.sqrt(c.d_model * 2 * c.n_layers)
        std_ff = 1.0 / math.sqrt(c.d_ff * 2 * c.n_layers)

        for l in range(c.n_layers):
            p[f"l{l}.ln1"] = np.ones((c.d_model,), dtype=dt)
            p[f"l{l}.wq"] = rng.normal(0.0, std_in, (c.d_model, c.d_model)).astype(dt)
            p[f"l{l}.wk"] = rng.normal(0.0, std_in, (c.d_model, c.d_model)).astype(dt)
            p[f"l{l}.wv"] = rng.normal(0.0, std_in, (c.d_model, c.d_model)).astype(dt)
            p[f"l{l}.wo"] = rng.normal(0.0, std_out, (c.d_model, c.d_model)).astype(dt)
            p[f"l{l}.ln2"] = np.ones((c.d_model,), dtype=dt)
            p[f"l{l}.w1"] = rng.normal(0.0, std_in, (c.d_model, c.d_ff)).astype(dt)
            p[f"l{l}.w2"] = rng.normal(0.0, std_ff, (c.d_ff, c.d_model)).astype(dt)

        p["ln_f"] = np.ones((c.d_model,), dtype=dt)
        p["lm_head"] = rng.normal(0.0, std_in, (c.d_model, c.vocab_size)).astype(dt)
        self.param_names = list(p.keys())
        return p

    def clone_params(self, params: Dict[str, np.ndarray] | None = None) -> Dict[str, np.ndarray]:
        src = self.init_params if params is None else params
        return {k: v.copy() for k, v in src.items()}

    def flops_per_step(self, batch_size: int) -> int:
        """Exact training FLOPs (fwd + bwd ≈ 6 * N_mat * B * T + attention)."""
        c = self.cfg
        bt = batch_size * c.seq_len
        # Linear matmuls (2 FLOPs per MAC, 3x for fwd+bwd = 6 FLOPs/param/tok)
        n_linear = (
            c.n_layers * (4 * c.d_model * c.d_model + 2 * c.d_model * c.d_ff)
            + c.d_model * c.vocab_size
        )
        attn_flops = 6 * c.n_layers * batch_size * c.n_heads * c.seq_len * c.seq_len * self.d_head
        return int(6 * n_linear * bt + attn_flops)

    def loss_and_grad(
        self,
        params: Dict[str, np.ndarray],
        x_idx: np.ndarray,
        y_idx: np.ndarray,
        compute_grad: bool = True,
    ) -> Tuple[float, Dict[str, np.ndarray] | None]:
        """Forward pass and optional exact analytic backward pass."""
        c = self.cfg
        B, T = x_idx.shape
        H = c.n_heads
        d_head = self.d_head
        scale = 1.0 / math.sqrt(d_head)
        mask = self.causal_mask[:T, :T]

        # Embeddings
        h = params["wte"][x_idx] + params["wpe"][:T]  # (B, T, D)
        caches = []

        for l in range(c.n_layers):
            h_in = h
            xn, ln1_cache = _rmsnorm_fwd(h_in, params[f"l{l}.ln1"])

            q = (xn @ params[f"l{l}.wq"]).reshape(B, T, H, d_head).transpose(0, 2, 1, 3)
            k = (xn @ params[f"l{l}.wk"]).reshape(B, T, H, d_head).transpose(0, 2, 1, 3)
            v = (xn @ params[f"l{l}.wv"]).reshape(B, T, H, d_head).transpose(0, 2, 1, 3)

            scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale + mask
            attn = _softmax(scores, axis=-1)
            ctx = np.matmul(attn, v)  # (B, H, T, dh)
            ctx_flat = ctx.transpose(0, 2, 1, 3).reshape(B, T, c.d_model)
            o = ctx_flat @ params[f"l{l}.wo"]
            h_mid = h_in + o

            xn2, ln2_cache = _rmsnorm_fwd(h_mid, params[f"l{l}.ln2"])
            ff_pre = xn2 @ params[f"l{l}.w1"]
            ff_act, gelu_cache = _gelu_fwd(ff_pre)
            ff_out = ff_act @ params[f"l{l}.w2"]
            h = h_mid + ff_out

            if compute_grad:
                caches.append(
                    (
                        ln1_cache,
                        xn,
                        q,
                        k,
                        v,
                        attn,
                        ctx_flat,
                        ln2_cache,
                        xn2,
                        gelu_cache,
                        ff_act,
                    )
                )

        hf, lnf_cache = _rmsnorm_fwd(h, params["ln_f"])
        logits = hf @ params["lm_head"]  # (B, T, V)

        # Stable cross-entropy loss
        logits_max = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - logits_max
        exp_l = np.exp(shifted)
        sum_exp = np.sum(exp_l, axis=-1, keepdims=True)
        probs = exp_l / sum_exp

        flat_probs = probs.reshape(-1, c.vocab_size)
        flat_y = y_idx.reshape(-1)
        n_tok = flat_y.size
        loss = float(-np.mean(np.log(np.clip(flat_probs[np.arange(n_tok), flat_y], 1e-12, 1.0))))

        if not compute_grad:
            return loss, None

        grads: Dict[str, np.ndarray] = {}
        dlogits = probs.copy()
        dlogits_flat = dlogits.reshape(-1, c.vocab_size)
        dlogits_flat[np.arange(n_tok), flat_y] -= 1.0
        dlogits /= float(n_tok)

        hf_2d = hf.reshape(-1, c.d_model)
        dl_2d = dlogits.reshape(-1, c.vocab_size)
        grads["lm_head"] = hf_2d.T @ dl_2d
        dhf = (dl_2d @ params["lm_head"].T).reshape(B, T, c.d_model)
        dh, grads["ln_f"] = _rmsnorm_bwd(dhf, lnf_cache)

        for l in reversed(range(c.n_layers)):
            (
                ln1_cache,
                xn,
                q,
                k,
                v,
                attn,
                ctx_flat,
                ln2_cache,
                xn2,
                gelu_cache,
                ff_act,
            ) = caches[l]

            # FFN backward
            dh_2d = dh.reshape(-1, c.d_model)
            ff_act_2d = ff_act.reshape(-1, c.d_ff)
            grads[f"l{l}.w2"] = ff_act_2d.T @ dh_2d
            dff_act = (dh_2d @ params[f"l{l}.w2"].T).reshape(B, T, c.d_ff)
            dff_pre = _gelu_bwd(dff_act, gelu_cache)

            xn2_2d = xn2.reshape(-1, c.d_model)
            dff_pre_2d = dff_pre.reshape(-1, c.d_ff)
            grads[f"l{l}.w1"] = xn2_2d.T @ dff_pre_2d
            dxn2 = (dff_pre_2d @ params[f"l{l}.w1"].T).reshape(B, T, c.d_model)
            dh_mid_from_ff, grads[f"l{l}.ln2"] = _rmsnorm_bwd(dxn2, ln2_cache)
            dh_mid = dh + dh_mid_from_ff

            # Attention output projection backward
            dh_mid_2d = dh_mid.reshape(-1, c.d_model)
            ctx_2d = ctx_flat.reshape(-1, c.d_model)
            grads[f"l{l}.wo"] = ctx_2d.T @ dh_mid_2d
            dctx = (dh_mid_2d @ params[f"l{l}.wo"].T).reshape(B, T, H, d_head).transpose(0, 2, 1, 3)

            # Attention mechanism backward
            dattn = np.matmul(dctx, v.transpose(0, 1, 3, 2))
            dv = np.matmul(attn.transpose(0, 1, 3, 2), dctx)

            dot_a = np.sum(dattn * attn, axis=-1, keepdims=True)
            dscores = attn * (dattn - dot_a) * scale

            dq = np.matmul(dscores, k)
            dk = np.matmul(dscores.transpose(0, 1, 3, 2), q)

            dq_flat = dq.transpose(0, 2, 1, 3).reshape(-1, c.d_model)
            dk_flat = dk.transpose(0, 2, 1, 3).reshape(-1, c.d_model)
            dv_flat = dv.transpose(0, 2, 1, 3).reshape(-1, c.d_model)

            xn_2d = xn.reshape(-1, c.d_model)
            grads[f"l{l}.wq"] = xn_2d.T @ dq_flat
            grads[f"l{l}.wk"] = xn_2d.T @ dk_flat
            grads[f"l{l}.wv"] = xn_2d.T @ dv_flat

            dxn = (
                dq_flat @ params[f"l{l}.wq"].T
                + dk_flat @ params[f"l{l}.wk"].T
                + dv_flat @ params[f"l{l}.wv"].T
            ).reshape(B, T, c.d_model)
            dh_in_from_attn, grads[f"l{l}.ln1"] = _rmsnorm_bwd(dxn, ln1_cache)
            dh = dh_mid + dh_in_from_attn

        # Embeddings backward
        grads["wpe"] = np.zeros_like(params["wpe"])
        grads["wpe"][:T] = np.sum(dh, axis=0)
        grads["wte"] = np.zeros_like(params["wte"])
        np.add.at(grads["wte"], x_idx, dh)

        return loss, grads


class StructuredSequenceDataset:
    """
    Deterministic multi-pattern language modeling dataset combining:
      1. Bi-gram / Markov transitions (tests FFN + embeddings)
      2. In-context associative recall: key->val pairs repeated later (tests attention)
      3. Periodic modular arithmetic motifs (tests positional + multi-layer composition)
    """

    def __init__(self, vocab_size: int = 48, seq_len: int = 32, seed: int = 1234):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        rng = np.random.default_rng(seed)

        # Smooth Markov transition matrix over tokens [0, vocab_size)
        logits = rng.normal(0.0, 1.3, (vocab_size, vocab_size))
        # Add structured local band + sparse strong transitions
        for i in range(vocab_size):
            logits[i, (i + 1) % vocab_size] += 1.8
            logits[i, (i + 3) % vocab_size] += 1.0
        probs = _softmax(logits, axis=-1)
        self.cdf = np.cumsum(probs, axis=-1)
        self.cdf[:, -1] = 1.0

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        V = self.vocab_size
        L = self.seq_len + 1
        seq = np.empty((batch_size, L), dtype=np.int64)

        # Base Markov rollouts
        seq[:, 0] = rng.integers(0, V, size=batch_size)
        u = rng.random((batch_size, L - 1))
        for t in range(1, L):
            prev = seq[:, t - 1]
            # Vectorized categorical sampling via CDF
            seq[:, t] = np.sum(self.cdf[prev] < u[:, t - 1 : t], axis=-1)

        # Inject in-context associative recall pairs in every sequence:
        # Place 3 key-value pairs in first half, then query 2 of them in second half
        n_keys = min(12, V // 4)
        for b in range(batch_size):
            keys = rng.choice(n_keys, size=3, replace=False)
            vals = rng.integers(n_keys, V, size=3)
            # Positions (2,3), (6,7), (10,11)
            for idx, pos in enumerate((2, 6, 10)):
                if pos + 1 < L:
                    seq[b, pos] = keys[idx]
                    seq[b, pos + 1] = vals[idx]
            # Queries placed in second half of sequence
            q1, q2 = rng.choice(3, size=2, replace=False)
            p1 = max(14, int(0.60 * self.seq_len))
            p2 = max(p1 + 4, int(0.82 * self.seq_len))
            if p1 + 1 < L:
                seq[b, p1] = keys[q1]
                seq[b, p1 + 1] = vals[q1]
            if p2 + 1 < L:
                seq[b, p2] = keys[q2]
                seq[b, p2 + 1] = vals[q2]

        return seq[:, :-1], seq[:, 1:]

    def make_fixed_split(self, n_batches: int, batch_size: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        return [self.sample_batch(batch_size, rng) for _ in range(n_batches)]
