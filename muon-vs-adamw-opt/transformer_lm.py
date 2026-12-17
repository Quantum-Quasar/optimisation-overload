"""
transformer_lm.py — Fast, vectorized pure-NumPy Causal Transformer LM
with exact analytic backpropagation, split vs. fused QKV toggle,
exact FLOP accounting, and a deterministic structured LM dataset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ModelConfig:
    vocab_size: int = 64
    seq_len: int = 48
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    split_qkv: bool = True
    seed: int = 42


def rmsnorm_forward(x: np.ndarray, g: np.ndarray, eps: float = 1e-5):
    # x: (B, T, D), g: (D,)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    x_hat = x * inv_rms
    y = x_hat * g
    return y, (x, inv_rms, x_hat, g)


def rmsnorm_backward(dy: np.ndarray, cache):
    x, inv_rms, x_hat, g = cache
    D = x.shape[-1]
    dg = np.sum(dy * x_hat, axis=(0, 1))
    dx_hat = dy * g
    # dL/dx = inv_rms * (dx_hat - x_hat * mean(dx_hat * x_hat))
    mean_dot = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = inv_rms * (dx_hat - x_hat * mean_dot)
    return dx, dg


def gelu_forward(x: np.ndarray):
    # Exact tanh approximation
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * (x * x * x))
    t = np.tanh(inner)
    y = 0.5 * x * (1.0 + t)
    return y, (x, t)


def gelu_backward(dy: np.ndarray, cache):
    x, t = cache
    c = math.sqrt(2.0 / math.pi)
    sech2 = 1.0 - t * t
    d_inner = c * (1.0 + 3.0 * 0.044715 * (x * x))
    dgelu = 0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner
    return dy * dgelu


class TransformerLM:
    """
    Causal Transformer LM in float32 NumPy.
    Supports split_qkv=True (W_q, W_k, W_v separate) and split_qkv=False (W_qkv fused).
    When initialized with the same seed, both variants produce bit-identical
    initial weights (W_qkv == vstack([W_q, W_k, W_v])) and identical forward/backward.
    """

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        assert cfg.d_model % cfg.n_heads == 0
        self.d_head = cfg.d_model // cfg.n_heads
        rng = np.random.default_rng(cfg.seed)

        D = cfg.d_model
        F = cfg.d_ff
        V = cfg.vocab_size
        T = cfg.seq_len
        std = 0.02
        resid_std = std / math.sqrt(2.0 * cfg.n_layers)

        self.params: dict[str, np.ndarray] = {}
        self.is_2d_hidden: dict[str, bool] = {}

        # Embeddings & Head (non-hidden -> AdamW in Muon)
        self.params["W_tok"] = (rng.standard_normal((V, D)) * std).astype(np.float32)
        self.params["W_pos"] = (rng.standard_normal((T, D)) * std).astype(np.float32)
        self.is_2d_hidden["W_tok"] = False
        self.is_2d_hidden["W_pos"] = False

        for l in range(cfg.n_layers):
            self.params[f"l{l}.g1"] = np.ones(D, dtype=np.float32)
            self.is_2d_hidden[f"l{l}.g1"] = False

            wq = (rng.standard_normal((D, D)) * std).astype(np.float32)
            wk = (rng.standard_normal((D, D)) * std).astype(np.float32)
            wv = (rng.standard_normal((D, D)) * std).astype(np.float32)
            if cfg.split_qkv:
                self.params[f"l{l}.W_q"] = wq
                self.params[f"l{l}.W_k"] = wk
                self.params[f"l{l}.W_v"] = wv
                self.is_2d_hidden[f"l{l}.W_q"] = True
                self.is_2d_hidden[f"l{l}.W_k"] = True
                self.is_2d_hidden[f"l{l}.W_v"] = True
            else:
                self.params[f"l{l}.W_qkv"] = np.concatenate([wq, wk, wv], axis=0).copy()
                self.is_2d_hidden[f"l{l}.W_qkv"] = True

            self.params[f"l{l}.W_o"] = (rng.standard_normal((D, D)) * resid_std).astype(np.float32)
            self.is_2d_hidden[f"l{l}.W_o"] = True

            self.params[f"l{l}.g2"] = np.ones(D, dtype=np.float32)
            self.is_2d_hidden[f"l{l}.g2"] = False

            self.params[f"l{l}.W_up"] = (rng.standard_normal((F, D)) * std).astype(np.float32)
            self.params[f"l{l}.W_down"] = (rng.standard_normal((D, F)) * resid_std).astype(np.float32)
            self.is_2d_hidden[f"l{l}.W_up"] = True
            self.is_2d_hidden[f"l{l}.W_down"] = True

        self.params["g_f"] = np.ones(D, dtype=np.float32)
        self.params["W_head"] = (rng.standard_normal((V, D)) * std).astype(np.float32)
        self.is_2d_hidden["g_f"] = False
        self.is_2d_hidden["W_head"] = False

        # Precompute causal mask
        self._causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

    def num_params(self) -> int:
        return sum(p.size for p in self.params.values())

    def num_hidden_2d_params(self) -> int:
        return sum(p.size for k, p in self.params.items() if self.is_2d_hidden[k])

    def clone_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_params(self, state: dict[str, np.ndarray]) -> None:
        for k in self.params:
            self.params[k][...] = state[k]

    def forward_backward(
        self,
        idx: np.ndarray,
        targets: np.ndarray,
        compute_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """
        idx: (B, T) int32 input token ids
        targets: (B, T) int32 target token ids
        Returns (loss_float, grads_dict).
        """
        cfg = self.cfg
        B, T = idx.shape
        D = cfg.d_model
        H = cfg.n_heads
        dh = self.d_head
        scale = 1.0 / math.sqrt(dh)
        P = self.params

        # Embedding
        x = P["W_tok"][idx] + P["W_pos"][:T][None, :, :]
        caches = []

        for l in range(cfg.n_layers):
            h1, c_rn1 = rmsnorm_forward(x, P[f"l{l}.g1"])
            h1_2d = h1.reshape(B * T, D)

            if cfg.split_qkv:
                q_2d = h1_2d @ P[f"l{l}.W_q"].T
                k_2d = h1_2d @ P[f"l{l}.W_k"].T
                v_2d = h1_2d @ P[f"l{l}.W_v"].T
            else:
                qkv_2d = h1_2d @ P[f"l{l}.W_qkv"].T
                q_2d, k_2d, v_2d = np.split(qkv_2d, 3, axis=-1)

            Q = q_2d.reshape(B, T, H, dh).transpose(0, 2, 1, 3)  # (B, H, T, dh)
            K = k_2d.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            V = v_2d.reshape(B, T, H, dh).transpose(0, 2, 1, 3)

            scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale + self._causal_mask[:T, :T]
            scores_max = np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores - scores_max)
            attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)  # (B, H, T, T)

            ctx = np.matmul(attn, V)  # (B, H, T, dh)
            ctx_2d = ctx.transpose(0, 2, 1, 3).reshape(B * T, D)
            attn_out = (ctx_2d @ P[f"l{l}.W_o"].T).reshape(B, T, D)

            x_mid = x + attn_out

            # MLP
            h2, c_rn2 = rmsnorm_forward(x_mid, P[f"l{l}.g2"])
            h2_2d = h2.reshape(B * T, D)
            u_2d = h2_2d @ P[f"l{l}.W_up"].T
            a_2d, c_gelu = gelu_forward(u_2d)
            mlp_out = (a_2d @ P[f"l{l}.W_down"].T).reshape(B, T, D)

            x = x_mid + mlp_out
            if compute_grads:
                caches.append((c_rn1, h1_2d, Q, K, V, attn, ctx_2d, c_rn2, h2_2d, c_gelu, a_2d))

        xf, c_rnf = rmsnorm_forward(x, P["g_f"])
        xf_2d = xf.reshape(B * T, D)
        logits = xf_2d @ P["W_head"].T  # (B*T, V)

        # Cross-entropy loss
        logits_max = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - logits_max
        exp_l = np.exp(shifted)
        sum_exp = np.sum(exp_l, axis=-1, keepdims=True)
        log_probs = shifted - np.log(sum_exp)

        t_flat = targets.reshape(-1)
        n_tok = B * T
        loss = float(-np.mean(log_probs[np.arange(n_tok), t_flat]))

        if not compute_grads:
            return loss, {}

        grads: dict[str, np.ndarray] = {}
        probs = exp_l / sum_exp
        dlogits = probs
        dlogits[np.arange(n_tok), t_flat] -= 1.0
        dlogits *= np.float32(1.0 / n_tok)

        grads["W_head"] = (dlogits.T @ xf_2d).astype(np.float32)
        dxf = (dlogits @ P["W_head"]).reshape(B, T, D)
        dx, grads["g_f"] = rmsnorm_backward(dxf, c_rnf)

        for l in range(cfg.n_layers - 1, -1, -1):
            c_rn1, h1_2d, Q, K, V, attn, ctx_2d, c_rn2, h2_2d, c_gelu, a_2d = caches[l]

            # MLP backward
            dmlp_2d = dx.reshape(B * T, D)
            grads[f"l{l}.W_down"] = (dmlp_2d.T @ a_2d).astype(np.float32)
            da_2d = dmlp_2d @ P[f"l{l}.W_down"]
            du_2d = gelu_backward(da_2d, c_gelu)
            grads[f"l{l}.W_up"] = (du_2d.T @ h2_2d).astype(np.float32)
            dh2 = (du_2d @ P[f"l{l}.W_up"]).reshape(B, T, D)
            dx_mid_mlp, grads[f"l{l}.g2"] = rmsnorm_backward(dh2, c_rn2)
            dx_mid = dx + dx_mid_mlp

            # Attention backward
            dattn_2d = dx_mid.reshape(B * T, D)
            grads[f"l{l}.W_o"] = (dattn_2d.T @ ctx_2d).astype(np.float32)
            dctx_2d = dattn_2d @ P[f"l{l}.W_o"]
            dctx = dctx_2d.reshape(B, T, H, dh).transpose(0, 2, 1, 3)

            dattn = np.matmul(dctx, V.transpose(0, 1, 3, 2))
            dV = np.matmul(attn.transpose(0, 1, 3, 2), dctx)

            # Softmax backward: dscores = attn * (dattn - sum(dattn * attn))
            dot = np.sum(dattn * attn, axis=-1, keepdims=True)
            dscores = attn * (dattn - dot) * scale

            dQ = np.matmul(dscores, K)
            dK = np.matmul(dscores.transpose(0, 1, 3, 2), Q)

            dq_2d = dQ.transpose(0, 2, 1, 3).reshape(B * T, D)
            dk_2d = dK.transpose(0, 2, 1, 3).reshape(B * T, D)
            dv_2d = dV.transpose(0, 2, 1, 3).reshape(B * T, D)

            if cfg.split_qkv:
                grads[f"l{l}.W_q"] = (dq_2d.T @ h1_2d).astype(np.float32)
                grads[f"l{l}.W_k"] = (dk_2d.T @ h1_2d).astype(np.float32)
                grads[f"l{l}.W_v"] = (dv_2d.T @ h1_2d).astype(np.float32)
                dh1_2d = dq_2d @ P[f"l{l}.W_q"] + dk_2d @ P[f"l{l}.W_k"] + dv_2d @ P[f"l{l}.W_v"]
            else:
                dqkv_2d = np.concatenate([dq_2d, dk_2d, dv_2d], axis=-1)
                grads[f"l{l}.W_qkv"] = (dqkv_2d.T @ h1_2d).astype(np.float32)
                dh1_2d = dqkv_2d @ P[f"l{l}.W_qkv"]

            dx_attn, grads[f"l{l}.g1"] = rmsnorm_backward(dh1_2d.reshape(B, T, D), c_rn1)
            dx = dx_mid + dx_attn

        # Embedding gradients
        grads["W_pos"] = np.sum(dx, axis=0).astype(np.float32)
        dW_tok = np.zeros_like(P["W_tok"])
        np.add.at(dW_tok, idx.reshape(-1), dx.reshape(-1, D))
        grads["W_tok"] = dW_tok.astype(np.float32)

        return loss, grads

    def forward_backward_flops(self, batch_size: int) -> int:
        """
        Exact GEMM FLOPs for one forward + backward pass (factor 3x forward GEMMs:
        1x fprop + 1x dgrad + 1x wgrad).
        """
        cfg = self.cfg
        N = batch_size * cfg.seq_len
        D = cfg.d_model
        F = cfg.d_ff
        T = cfg.seq_len
        V = cfg.vocab_size
        # Per layer forward GEMMs (2*M*N*K):
        # QKV proj: 3 * 2 * N * D * D
        # Attn QK^T + Attn@V: 2 * (2 * batch * H * T * T * dh) = 4 * batch * T * T * D
        # O proj: 2 * N * D * D
        # MLP up + down: 2 * (2 * N * D * F)
        per_layer_fwd = 8 * N * D * D + 4 * batch_size * T * T * D + 4 * N * D * F
        head_fwd = 2 * N * D * V
        total_fwd = cfg.n_layers * per_layer_fwd + head_fwd
        return 3 * total_fwd


def make_lm_dataset(
    n_sequences: int,
    seq_len: int = 48,
    vocab_size: int = 64,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a deterministic, non-trivial structured language modeling dataset
    combining:
      - Associative key-value recall spans (stresses Q/K matching & V retrieval)
      - Local Zipfian Markov transitions (realistic heavy-tailed token statistics)
      - Long-range copy / induction-head spans (stresses multi-head attention)

    Returns (X, Y) each of shape (n_sequences, seq_len) int32.
    """
    rng = np.random.default_rng(seed)
    # Token roles:
    # 0: BOS/SEP, 1: QUERY_MARKER, 2: COPY_MARKER
    # 3..18: 16 keys, 19..34: 16 values, 35..63: 29 content tokens (Zipfian Markov)
    n_content = vocab_size - 35
    assert n_content >= 16

    # Build a fixed Zipfian Markov transition matrix over content tokens
    ranks = np.arange(1, n_content + 1, dtype=np.float64)
    base_probs = (1.0 / (ranks**1.15))
    base_probs /= base_probs.sum()
    trans = np.zeros((n_content, n_content), dtype=np.float64)
    for i in range(n_content):
        # Peak on 2-3 preferred next tokens + Zipfian background
        p = base_probs * 0.25
        p[(i + 1) % n_content] += 0.40
        p[(i * 3 + 2) % n_content] += 0.25
        p[(i + 5) % n_content] += 0.10
        trans[i] = p / p.sum()

    seqs = np.zeros((n_sequences, seq_len + 1), dtype=np.int32)
    for s in range(n_sequences):
        row = seqs[s]
        pos = 0
        row[pos] = 0
        pos += 1

        # 1) Emit 4-5 key-value pairs (8-10 tokens)
        n_kv = int(rng.integers(4, 6))
        keys = rng.choice(np.arange(3, 19), size=n_kv, replace=False)
        vals = rng.integers(19, 35, size=n_kv)
        for k, v in zip(keys, vals):
            if pos + 2 <= seq_len:
                row[pos] = k
                row[pos + 1] = v
                pos += 2

        # 2) Emit a Markov content span (10-14 tokens)
        span_len = int(rng.integers(10, 15))
        cur = int(rng.integers(0, n_content))
        motif_start = pos
        for _ in range(span_len):
            if pos <= seq_len:
                row[pos] = 35 + cur
                cur = int(rng.choice(n_content, p=trans[cur]))
                pos += 1

        # 3) Emit 2-3 associative queries from the stored KV map
        q_indices = rng.choice(n_kv, size=min(3, n_kv), replace=False)
        for qi in q_indices:
            if pos + 3 <= seq_len + 1:
                row[pos] = 1
                row[pos + 1] = keys[qi]
                row[pos + 2] = vals[qi]
                pos += 3

        # 4) Emit a copy-induction span (trigger token + 4-token motif echo)
        if pos + 6 <= seq_len + 1:
            row[pos] = 2
            row[pos + 1 : pos + 5] = row[motif_start : motif_start + 4]
            pos += 5

        # 5) Fill remainder with Markov content
        while pos <= seq_len:
            row[pos] = 35 + cur
            cur = int(rng.choice(n_content, p=trans[cur]))
            pos += 1

    return seqs[:, :-1].copy(), seqs[:, 1:].copy()
