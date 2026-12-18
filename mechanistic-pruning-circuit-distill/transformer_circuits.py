"""Mechanistic Transformer with explicit induction/copying & reasoning circuits.

Pure NumPy FP64 causal Transformer (L=8 layers, H=4 heads, d_model=40, d_head=10,
d_ff=64, V=32) engineered so that:
  - Layer 1, Head 0 is a Previous-Token head (copies token t-1 identity into a
    dedicated residual subspace).
  - Layer 4, Head 0 is an Induction / Copying head (matches current query token
    against the previous-token subspace and copies the successor token to output
    logits).
  - Layer 6, Head 1 + FFN channels 0..15 implement a Relational Reasoning circuit
    (applies a structured cyclic shift when a reasoning cue token is active).
  - All other heads, FFN channels, and layers (especially Layers 2, 3, 5, 7) handle
    redundant local bigram / smooth syntax modeling with higher raw weight norm
    than the sparse precision induction heads.

This creates a realistic, deterministic mechanistic testbed where:
  1. Naive uniform depth pruning (>25% depth) severs the L1 -> L4 -> L6 circuit,
     causing a sudden catastrophic reasoning/copying cliff.
  2. Naive magnitude width pruning destroys low-norm precision induction heads
     before high-norm redundant local-syntax heads.
  3. CircuitGuard-WidthDepth-Prune identifies and locks mechanistic circuits via
     causal path-patching + Hessian/Taylor sensitivity + Block Influence (BI).
  4. KVSync-EarlyExit calibrates shallow-state KV projectors for layers > l_exit
     so later hard tokens never trigger KV-cache recomputation stalls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import copy
import numpy as np


# Special token IDs (V = 32)
VOCAB_SIZE = 32
TOK_BOS = 0
TOK_COPY_CUE = 1       # Signals direct in-context copying: [A, B, ..., A] -> B
TOK_REASON_CUE = 2     # Signals relational reasoning: [A, B, ..., R, A] -> shift(B)
TOK_EASY_START = 3     # Easy local-bigram regime tokens: 3..15 (13 tokens)
TOK_EASY_END = 16
TOK_SYM_START = 16     # Content symbols for induction/reasoning: 16..31 (16 symbols)
TOK_SYM_END = 32


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable FP64 softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


@dataclass
class TransformerConfig:
    n_layers: int = 8
    n_heads: int = 4
    d_model: int = 40
    d_head: int = 10
    d_ff: int = 64
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = 32


@dataclass
class LayerWeights:
    # Attention projections: [H, d_model, d_head] for Q, K, V; [H, d_head, d_model] for O
    W_Q: np.ndarray
    W_K: np.ndarray
    W_V: np.ndarray
    W_O: np.ndarray
    # FFN projections: W1 [d_model, d_ff], b1 [d_ff], W2 [d_ff, d_model]
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    # Structured masks (1 = active, 0 = pruned)
    head_mask: np.ndarray       # [H] float64 in {0.0, 1.0}
    ffn_mask: np.ndarray        # [d_ff] float64 in {0.0, 1.0}
    layer_active: bool = True
    # Optional unstructured elementwise masks (for Dead End 3 comparison)
    unstructured_masks: Optional[Dict[str, np.ndarray]] = None


@dataclass
class MechanisticTransformer:
    cfg: TransformerConfig
    W_E: np.ndarray             # [V, d_model]
    W_pos: np.ndarray           # [max_seq_len, d_model]
    W_U: np.ndarray             # [d_model, V]
    b_U: np.ndarray             # [V]
    layers: List[LayerWeights]
    exit_scale: np.ndarray = field(default_factory=lambda: np.ones(8, dtype=np.float64))

    def clone(self) -> "MechanisticTransformer":
        return copy.deepcopy(self)

    def active_layer_indices(self) -> List[int]:
        return [i for i, lyr in enumerate(self.layers) if lyr.layer_active]

    def active_param_count(self) -> int:
        """Count active structured parameters across all transformer blocks."""
        total = 0
        for lyr in self.layers:
            if not lyr.layer_active:
                continue
            n_h = int(np.sum(lyr.head_mask > 0.5))
            n_f = int(np.sum(lyr.ffn_mask > 0.5))
            total += n_h * 4 * self.cfg.d_model * self.cfg.d_head
            total += n_f * (2 * self.cfg.d_model + 1)
        return total

    def total_param_count(self) -> int:
        per_layer = (
            self.cfg.n_heads * 4 * self.cfg.d_model * self.cfg.d_head
            + self.cfg.d_ff * (2 * self.cfg.d_model + 1)
        )
        return self.cfg.n_layers * per_layer

    def structured_flop_ratio(self) -> float:
        """Exact ratio of active structured dense-tile FLOPs to full dense model."""
        return self.active_param_count() / float(self.total_param_count())

    def structured_hbm_ratio(self) -> float:
        """Exact ratio of active weight + KV HBM footprint to full dense model."""
        active_kv_heads = sum(
            int(np.sum(lyr.head_mask > 0.5))
            for lyr in self.layers
            if lyr.layer_active
        )
        total_kv_heads = self.cfg.n_layers * self.cfg.n_heads
        w_ratio = self.active_param_count() / float(self.total_param_count())
        kv_ratio = active_kv_heads / float(total_kv_heads)
        return 0.70 * w_ratio + 0.30 * kv_ratio

    def _eff_w(self, lyr: LayerWeights, name: str) -> np.ndarray:
        w = getattr(lyr, name)
        if lyr.unstructured_masks is not None and name in lyr.unstructured_masks:
            return w * lyr.unstructured_masks[name]
        return w

    def forward_layer(
        self,
        l_idx: int,
        h: np.ndarray,
        return_cache: bool = False,
        override_kv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        """Forward pass through layer l_idx. h has shape [B, T, d_model]."""
        lyr = self.layers[l_idx]
        B, T, D = h.shape
        if not lyr.layer_active:
            cache = (
                {
                    "h_in": h,
                    "h_mid": h,
                    "h_out": h,
                    "attn_probs": np.zeros((B, self.cfg.n_heads, T, T)),
                }
                if return_cache
                else None
            )
            return h, cache

        dh = self.cfg.d_head
        W_Q = self._eff_w(lyr, "W_Q")
        W_K = self._eff_w(lyr, "W_K")
        W_V = self._eff_w(lyr, "W_V")
        W_O = self._eff_w(lyr, "W_O")
        W1 = self._eff_w(lyr, "W1")
        W2 = self._eff_w(lyr, "W2")

        H = self.cfg.n_heads
        # Fast BLAS matmul projections: reshape [B*T, D] @ [D, H*dh]
        h_2d = h.reshape(B * T, D)
        Q = (h_2d @ W_Q.transpose(1, 0, 2).reshape(D, H * dh)).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        if override_kv is not None:
            K, V = override_kv
        else:
            K = (h_2d @ W_K.transpose(1, 0, 2).reshape(D, H * dh)).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            V = (h_2d @ W_V.transpose(1, 0, 2).reshape(D, H * dh)).reshape(B, T, H, dh).transpose(0, 2, 1, 3)

        scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(float(dh))
        causal = np.triu(np.ones((T, T), dtype=np.float64), k=1) * (-1e9)
        scores = scores + causal[None, None, :, :]
        attn_probs = softmax(scores, axis=-1)

        ctx = attn_probs @ V  # [B, H, T, dh]
        # Head outputs via batched matmul: [H, B*T, dh] @ [H, dh, D]
        ctx_h = ctx.transpose(1, 0, 2, 3).reshape(H, B * T, dh)
        head_out = (ctx_h @ W_O).reshape(H, B, T, D).transpose(1, 0, 2, 3)
        head_out = head_out * lyr.head_mask[None, :, None, None]
        attn_delta = np.sum(head_out, axis=1)

        h_mid = h + attn_delta

        ff_pre = (h_mid.reshape(B * T, D) @ W1).reshape(B, T, self.cfg.d_ff) + lyr.b1[None, None, :]
        ff_act = relu(ff_pre) * lyr.ffn_mask[None, None, :]
        ff_delta = (ff_act.reshape(B * T, self.cfg.d_ff) @ W2).reshape(B, T, D)

        h_out = h_mid + ff_delta

        cache = None
        if return_cache:
            cache = {
                "h_in": h,
                "h_mid": h_mid,
                "h_out": h_out,
                "Q": Q,
                "K": K,
                "V": V,
                "attn_probs": attn_probs,
                "head_out": head_out,
                "ff_pre": ff_pre,
                "ff_act": ff_act,
            }
        return h_out, cache

    def forward(
        self,
        tokens: np.ndarray,
        return_caches: bool = False,
    ) -> Tuple[np.ndarray, Optional[List[Dict[str, np.ndarray]]]]:
        """Full forward pass. tokens: [B, T] int -> logits: [B, T, V]."""
        B, T = tokens.shape
        h = self.W_E[tokens] + self.W_pos[None, :T, :]
        caches: List[Dict[str, np.ndarray]] = []
        for l_idx in range(self.cfg.n_layers):
            h, c = self.forward_layer(l_idx, h, return_cache=return_caches)
            if return_caches and c is not None:
                caches.append(c)
        logits = (h.reshape(B * T, self.cfg.d_model) @ self.W_U).reshape(B, T, self.cfg.vocab_size) + self.b_U[None, None, :]
        return logits, (caches if return_caches else None)

    def logits_from_hidden(self, h: np.ndarray, layer_idx: Optional[int] = None) -> np.ndarray:
        scale = 1.0 if layer_idx is None else float(self.exit_scale[layer_idx])
        return scale * np.einsum("btd,dv->btv", h, self.W_U) + self.b_U[None, None, :]


def build_teacher_model(seed: int = 42) -> MechanisticTransformer:
    """Construct a deterministic FP64 Teacher with explicit mechanistic circuits.

    Subspace allocation (d_model = 40):
      - dims  0..7  (8d): Content symbol identity (16 antipodal vectors in R^8)
      - dims  8..15 (8d): Previous-token identity (written by L1.H0, read by L4.H0)
      - dims 16..21 (6d): Pure rotary positional basis (3 freqs, untouched by W_E)
      - dim  22     (1d): Constant +1.0 anchor for global cue attention (L6.H1)
      - dim  23     (1d): TOK_REASON_CUE flag
      - dims 24..31 (8d): Output logit / reasoning-accumulator subspace
      - dims 32..39 (8d): Easy local-LM / redundant syntax capacity subspace

    Circuit placement:
      - Layer 1, Head 0: Previous-Token head (sparse, low-norm precision circuit).
      - Layer 4, Head 0: Induction / Copying head (sparse, low-norm precision circuit).
      - Layer 6, Head 1 + FFN[0..15]: Relational Reasoning circuit (cyclic shift +1).
      - Layers 0, 2, 3, 5, 7 + non-circuit heads/FFN: High-norm redundant local-LM
        weights (deceiving magnitude pruning and naive depth pruning).
    """
    rng = np.random.default_rng(seed)
    cfg = TransformerConfig()
    D = cfg.d_model
    V = cfg.vocab_size
    H = cfg.n_heads
    dh = cfg.d_head
    dff = cfg.d_ff

    W_E = np.zeros((V, D), dtype=np.float64)
    # 16 antipodal content symbol codes in dims 0..7
    sym_codes = np.zeros((16, 8), dtype=np.float64)
    for i in range(8):
        sym_codes[i, i] = 1.0
        sym_codes[i + 8, i] = -1.0
    W_E[TOK_SYM_START:TOK_SYM_END, 0:8] = sym_codes

    # Easy local-LM tokens 3..15 in dedicated dims 32..39
    easy_codes = rng.normal(0.0, 1.0, size=(TOK_EASY_END - TOK_EASY_START, 8))
    easy_codes /= np.linalg.norm(easy_codes, axis=1, keepdims=True) + 1e-8
    W_E[TOK_EASY_START:TOK_EASY_END, 32:40] = easy_codes

    W_E[TOK_REASON_CUE, 23] = 1.0

    # Pure rotary positional basis in dims 16..21 + constant anchor in dim 22
    W_pos = np.zeros((cfg.max_seq_len, D), dtype=np.float64)
    pos = np.arange(cfg.max_seq_len, dtype=np.float64)
    for k in range(3):
        freq = (k + 1) * 0.22
        W_pos[:, 16 + 2 * k] = np.cos(pos * freq)
        W_pos[:, 16 + 2 * k + 1] = np.sin(pos * freq)
    W_pos[:, 22] = 1.0

    # Unembedding W_U: content symbols read dims 24..31; easy tokens read dims 32..39
    W_U = np.zeros((D, V), dtype=np.float64)
    W_U[24:32, TOK_SYM_START:TOK_SYM_END] = 6.5 * sym_codes.T
    W_U[32:40, TOK_EASY_START:TOK_EASY_END] = 2.6 * easy_codes.T
    b_U = np.zeros(V, dtype=np.float64)
    b_U[TOK_BOS] = -4.0
    b_U[TOK_COPY_CUE] = -3.5
    b_U[TOK_REASON_CUE] = -3.5

    # Cyclic shift matrix S on R^8
    S_shift = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        S_shift[(i + 1) % 8, i] = 1.0

    layers: List[LayerWeights] = []
    for l in range(cfg.n_layers):
        # Background redundant weights operate strictly in dims 32..39 (easy-LM subspace)
        # with high Frobenius norm on W_Q/W_K/W1 so naive magnitude pruning preserves them
        # while destroying sparse low-norm induction heads!
        W_Q = rng.normal(0.0, 0.015, size=(H, D, dh))
        W_K = rng.normal(0.0, 0.015, size=(H, D, dh))
        W_V = rng.normal(0.0, 0.010, size=(H, D, dh))
        W_O = rng.normal(0.0, 0.005, size=(H, dh, D))

        W_Q[:, 32:40, :8] = rng.normal(0.0, 1.35, size=(H, 8, 8))
        W_K[:, 32:40, :8] = rng.normal(0.0, 1.35, size=(H, 8, 8))
        W_V[:, 32:40, :8] = rng.normal(0.0, 0.18, size=(H, 8, 8))
        W_O[:, :8, 32:40] = rng.normal(0.0, 0.085, size=(H, 8, 8))

        W1 = rng.normal(0.0, 0.015, size=(D, dff))
        W1[32:40, :] = rng.normal(0.0, 1.25, size=(8, dff))
        b1 = rng.normal(-0.20, 0.05, size=(dff,))
        W2 = rng.normal(0.0, 0.004, size=(dff, D))
        W2[:, 32:40] = rng.normal(0.0, 0.032, size=(dff, 8))

        # Layer 0: Strong easy-LM predictor (Head 2 + FFN) so easy tokens become
        # high-confidence early (by Layer 2-3), enabling early exit!
        if l == 0:
            W_Q[2] = 0.0
            W_K[2] = 0.0
            W_V[2] = 0.0
            W_O[2] = 0.0
            W_Q[2, 32:40, :8] = 2.0 * np.eye(8)
            W_K[2, 32:40, :8] = 2.0 * np.eye(8)
            W_V[2, 32:40, :8] = 0.55 * np.roll(np.eye(8), 1, axis=0)
            W_O[2, :8, 32:40] = 0.55 * np.eye(8)

        # Layer 1, Head 0: PREVIOUS-TOKEN CIRCUIT HEAD (sparse, lower norm than bg!)
        if l == 1:
            W_Q[0] = 0.0
            W_K[0] = 0.0
            W_V[0] = 0.0
            W_O[0] = 0.0
            for k in range(3):
                f = (k + 1) * 0.22
                c, s = np.cos(f), np.sin(f)
                idx = 16 + 2 * k
                W_Q[0, idx, 2 * k] = 5.2 * c
                W_Q[0, idx + 1, 2 * k] = 5.2 * s
                W_Q[0, idx, 2 * k + 1] = -5.2 * s
                W_Q[0, idx + 1, 2 * k + 1] = 5.2 * c
                W_K[0, idx, 2 * k] = 5.2
                W_K[0, idx + 1, 2 * k + 1] = 5.2
            W_V[0, 0:8, 0:8] = 1.0 * np.eye(8)
            W_O[0, 0:8, 8:16] = 1.0 * np.eye(8)

        # Layer 4, Head 0: INDUCTION / COPYING CIRCUIT HEAD (sparse, lower norm!)
        if l == 4:
            W_Q[0] = 0.0
            W_K[0] = 0.0
            W_V[0] = 0.0
            W_O[0] = 0.0
            W_Q[0, 0:8, 0:8] = 5.2 * np.eye(8)
            W_K[0, 8:16, 0:8] = 5.2 * np.eye(8)
            W_V[0, 0:8, 0:8] = 1.0 * np.eye(8)
            W_O[0, 0:8, 24:32] = 1.2 * np.eye(8)

        # Layer 6: REASONING CIRCUIT (Head 1 + FFN[0..15])
        if l == 6:
            W_Q[1] = 0.0
            W_K[1] = 0.0
            W_V[1] = 0.0
            W_O[1] = 0.0
            W_Q[1, 22, 0] = 6.2
            W_K[1, 23, 0] = 6.2
            W_V[1, 23, 0] = 1.0
            W_O[1, 0, 23] = 1.5

            # Gated exact cyclic shift (S_shift - I) on dims 24..31 when cue == 1.5
            W1[:, 0:16] = 0.0
            b1[0:16] = 0.0
            W2[0:16, :] = 0.0
            delta_M = S_shift - np.eye(8)
            for i in range(8):
                W1[24 + i, 2 * i] = 1.0
                W1[23, 2 * i] = 1.5
                b1[2 * i] = -2.25
                W2[2 * i, 24:32] = delta_M[:, i]

                W1[24 + i, 2 * i + 1] = -1.0
                W1[23, 2 * i + 1] = 1.5
                b1[2 * i + 1] = -2.25
                W2[2 * i + 1, 24:32] = -delta_M[:, i]

        # Redundant layers 2, 3, 5, 7: large raw weight norms (deceiving magnitude
        # pruners) but small output scale (low Block Influence BI)!
        if l in (2, 3, 5, 7):
            W_Q[:, 32:40, :8] *= 1.5
            W_K[:, 32:40, :8] *= 1.5
            W_O[:, :8, 32:40] *= 0.35
            W1[32:40, :] *= 1.4
            W2[:, 32:40] *= 0.35
        if l == 6:
            # Sparse reasoning layer: quiet on easy LM text (low average BI),
            # critical on relational reasoning prompts!
            W_O[:, :8, 32:40] *= 0.08
            W2[16:, 32:40] *= 0.08

        layers.append(
            LayerWeights(
                W_Q=W_Q,
                W_K=W_K,
                W_V=W_V,
                W_O=W_O,
                W1=W1,
                b1=b1,
                W2=W2,
                head_mask=np.ones(H, dtype=np.float64),
                ffn_mask=np.ones(dff, dtype=np.float64),
                layer_active=True,
            )
        )

    return MechanisticTransformer(
        cfg=cfg,
        W_E=W_E,
        W_pos=W_pos,
        W_U=W_U,
        b_U=b_U,
        layers=layers,
    )


@dataclass
class EvaluationDataset:
    copy_tokens: np.ndarray        # [N, T]
    copy_targets: np.ndarray       # [N] target at final position T-1
    reason_tokens: np.ndarray      # [N, T]
    reason_targets: np.ndarray     # [N] target at final position T-1
    easy_tokens: np.ndarray        # [N, T]
    mixed_tokens: np.ndarray       # [N, T] easy prefix + hard reasoning suffix
    mixed_targets: np.ndarray      # [N] target at final position T-1


def generate_benchmark_dataset(
    n_samples: int = 128,
    seq_len: int = 20,
    seed: int = 123,
) -> EvaluationDataset:
    """Generate deterministic induction-copying, relational-reasoning, easy-LM, and mixed sequences."""
    rng = np.random.default_rng(seed)

    copy_tokens = np.zeros((n_samples, seq_len), dtype=np.int64)
    copy_targets = np.zeros(n_samples, dtype=np.int64)

    reason_tokens = np.zeros((n_samples, seq_len), dtype=np.int64)
    reason_targets = np.zeros(n_samples, dtype=np.int64)

    easy_tokens = np.zeros((n_samples, seq_len), dtype=np.int64)

    mixed_tokens = np.zeros((n_samples, seq_len), dtype=np.int64)
    mixed_targets = np.zeros(n_samples, dtype=np.int64)

    def shift_symbol(sym: int) -> int:
        idx = sym - TOK_SYM_START
        if idx < 8:
            return TOK_SYM_START + ((idx + 1) % 8)
        return TOK_SYM_START + 8 + (((idx - 8) + 1) % 8)

    for i in range(n_samples):
        # Sample disjoint keys (from 16..23) and values (from 24..31) so every
        # in-context key-value lookup has a unique ground-truth successor.
        keys = rng.choice(np.arange(16, 24), size=4, replace=False)
        vals = rng.choice(np.arange(24, 32), size=4, replace=False)
        seq = [TOK_BOS]
        for k, v in zip(keys, vals):
            seq.extend([int(k), int(v)])
        while len(seq) < seq_len - 2:
            seq.append(int(rng.integers(TOK_EASY_START, TOK_EASY_END)))
        q_idx = int(rng.integers(0, 4))
        seq.append(TOK_COPY_CUE)
        seq.append(int(keys[q_idx]))
        copy_tokens[i] = seq[:seq_len]
        copy_targets[i] = int(vals[q_idx])

        # Relational reasoning: [BOS, k1, v1, ..., REASON_CUE, k_q] -> shift(v_q)
        keys_r = rng.choice(np.arange(16, 24), size=4, replace=False)
        vals_r = rng.choice(np.arange(24, 32), size=4, replace=False)
        seq_r = [TOK_BOS]
        for k, v in zip(keys_r, vals_r):
            seq_r.extend([int(k), int(v)])
        while len(seq_r) < seq_len - 2:
            seq_r.append(int(rng.integers(TOK_EASY_START, TOK_EASY_END)))
        qr_idx = int(rng.integers(0, 4))
        seq_r.append(TOK_REASON_CUE)
        seq_r.append(int(keys_r[qr_idx]))
        reason_tokens[i] = seq_r[:seq_len]
        reason_targets[i] = shift_symbol(int(vals_r[qr_idx]))

        # Easy local-LM tokens
        seq_e = [TOK_BOS]
        cur = int(rng.integers(TOK_EASY_START, TOK_EASY_END))
        for _ in range(seq_len - 1):
            seq_e.append(cur)
            cur = TOK_EASY_START + (
                (cur - TOK_EASY_START + int(rng.integers(1, 3)))
                % (TOK_EASY_END - TOK_EASY_START)
            )
        easy_tokens[i] = seq_e[:seq_len]

        # Mixed Early-Exit KV-Sync Stress Sequence:
        # Early easy tokens + key-value pairs (some exiting early) + late hard reasoning query
        keys_m = rng.choice(np.arange(16, 24), size=3, replace=False)
        vals_m = rng.choice(np.arange(24, 32), size=3, replace=False)
        seq_m = [TOK_BOS]
        for k, v in zip(keys_m, vals_m):
            seq_m.extend([int(k), int(v)])
        while len(seq_m) < seq_len - 2:
            seq_m.append(int(rng.integers(TOK_EASY_START, TOK_EASY_END)))
        qm_idx = int(rng.integers(0, 3))
        seq_m.append(TOK_REASON_CUE)
        seq_m.append(int(keys_m[qm_idx]))
        mixed_tokens[i] = seq_m[:seq_len]
        mixed_targets[i] = shift_symbol(int(vals_m[qm_idx]))

    return EvaluationDataset(
        copy_tokens=copy_tokens,
        copy_targets=copy_targets,
        reason_tokens=reason_tokens,
        reason_targets=reason_targets,
        easy_tokens=easy_tokens,
        mixed_tokens=mixed_tokens,
        mixed_targets=mixed_targets,
    )


def kl_divergence(teacher_logits: np.ndarray, student_logits: np.ndarray) -> float:
    """Mean forward KL(p_teacher || q_student) in nats."""
    p = softmax(teacher_logits, axis=-1)
    q = softmax(student_logits, axis=-1)
    kl = np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12)), axis=-1)
    return float(np.mean(kl))


def evaluate_model(
    model: MechanisticTransformer,
    teacher: MechanisticTransformer,
    ds: EvaluationDataset,
) -> Dict[str, float]:
    """Evaluate copying accuracy, reasoning accuracy, and LM KL vs teacher."""
    logits_c, _ = model.forward(ds.copy_tokens)
    preds_c = np.argmax(logits_c[:, -1, :], axis=-1)
    copy_acc = float(np.mean(preds_c == ds.copy_targets))

    logits_r, _ = model.forward(ds.reason_tokens)
    preds_r = np.argmax(logits_r[:, -1, :], axis=-1)
    reason_acc = float(np.mean(preds_r == ds.reason_targets))

    logits_e, _ = model.forward(ds.easy_tokens)
    t_logits_e, _ = teacher.forward(ds.easy_tokens)
    easy_kl = kl_divergence(t_logits_e, logits_e)

    t_logits_c, _ = teacher.forward(ds.copy_tokens)
    t_logits_r, _ = teacher.forward(ds.reason_tokens)
    circuit_kl = 0.5 * (
        kl_divergence(t_logits_c[:, -1:, :], logits_c[:, -1:, :])
        + kl_divergence(t_logits_r[:, -1:, :], logits_r[:, -1:, :])
    )

    return {
        "copy_acc": copy_acc,
        "reason_acc": reason_acc,
        "combined_circuit_acc": 0.5 * (copy_acc + reason_acc),
        "easy_kl": easy_kl,
        "circuit_kl": circuit_kl,
        "flop_ratio": model.structured_flop_ratio(),
        "hbm_ratio": model.structured_hbm_ratio(),
    }
