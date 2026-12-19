"""Structured 64- and 128-expert MoE layer with multi-domain routing,
diagonal Fisher estimation, and calibrated H100-SXM5 HBM/FLOPs accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


def silu(x: np.ndarray) -> np.ndarray:
    """Exact FP64 SiLU activation: x * sigmoid(x)."""
    x_clip = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-x_clip))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


@dataclass(frozen=True)
class MoEHardwareSpec:
    """Calibrated 48-layer Mixtral/DeepSeek-style MoE FP16 HBM & FLOPs model."""

    n_layers: int = 48
    d_model_full: int = 4096
    d_ff_full: int = 2048
    bytes_per_param: int = 2  # FP16
    top_k: int = 2

    @property
    def bytes_per_expert_all_layers(self) -> int:
        # SwiGLU expert has 3 matrices: gate_proj, up_proj, down_proj
        params_per_expert_layer = 3 * self.d_model_full * self.d_ff_full
        return self.n_layers * params_per_expert_layer * self.bytes_per_param

    def expert_hbm_gb(self, num_experts: int) -> float:
        return (num_experts * self.bytes_per_expert_all_layers) / (1024.0**3)

    def active_ffn_gflops_per_token(self) -> float:
        # 2 FLOPs per MAC * 3 matrices * d_model * d_ff * top_k * n_layers
        flops = 2 * 3 * self.d_model_full * self.d_ff_full * self.top_k * self.n_layers
        return flops / 1e9

    def router_gflops_per_token(self, num_experts: int) -> float:
        flops = 2 * self.d_model_full * num_experts * self.n_layers
        return flops / 1e9


DEFAULT_HW = MoEHardwareSpec()


@dataclass
class MoELayer:
    """Runnable FP64 MoE layer supporting masking, pruning, and weight merging."""

    num_experts: int
    d_model: int
    d_ff: int
    top_k: int
    w_up: np.ndarray  # (E, d_model, d_ff)
    w_down: np.ndarray  # (E, d_ff, d_model)
    w_gate: np.ndarray  # (d_model, E)
    router_bias: np.ndarray  # (E,)
    active_mask: np.ndarray  # (E,) bool
    is_rare_specialist: np.ndarray  # (E,) bool
    domain_id: np.ndarray  # (E,) int: 0=general, 1=code, 2=math, 3=multilingual
    cluster_id: np.ndarray  # (E,) int

    def copy(self) -> "MoELayer":
        return MoELayer(
            num_experts=self.num_experts,
            d_model=self.d_model,
            d_ff=self.d_ff,
            top_k=self.top_k,
            w_up=self.w_up.copy(),
            w_down=self.w_down.copy(),
            w_gate=self.w_gate.copy(),
            router_bias=self.router_bias.copy(),
            active_mask=self.active_mask.copy(),
            is_rare_specialist=self.is_rare_specialist.copy(),
            domain_id=self.domain_id.copy(),
            cluster_id=self.cluster_id.copy(),
        )

    @property
    def active_count(self) -> int:
        return int(np.sum(self.active_mask))

    def route(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute top-k expert indices and normalized gating weights."""
        logits = x @ self.w_gate + self.router_bias[None, :]
        masked_logits = np.where(self.active_mask[None, :], logits, -1e9)
        # Select top-k active experts per token
        k = min(self.top_k, self.active_count)
        topk_idx = np.argpartition(-masked_logits, kth=k - 1, axis=-1)[:, :k]
        row_idx = np.arange(x.shape[0])[:, None]
        topk_logits = masked_logits[row_idx, topk_idx]
        # Deterministic descending order within top-k
        order = np.argsort(-topk_logits, axis=-1)
        topk_idx = topk_idx[row_idx, order]
        topk_logits = topk_logits[row_idx, order]
        topk_weights = softmax(topk_logits, axis=-1)
        return topk_idx, topk_weights

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run exact top-k MoE forward pass. Returns (y, topk_idx, topk_weights)."""
        topk_idx, topk_weights = self.route(x)
        n_tok = x.shape[0]
        y = np.zeros((n_tok, self.d_model), dtype=np.float64)

        # Group tokens by selected expert for fast vectorized execution
        for slot in range(topk_idx.shape[1]):
            exp_ids = topk_idx[:, slot]
            wts = topk_weights[:, slot]
            for e in np.unique(exp_ids):
                mask = exp_ids == e
                xe = x[mask]
                h = silu(xe @ self.w_up[e])
                ye = h @ self.w_down[e]
                y[mask] += wts[mask, None] * ye

        return y, topk_idx, topk_weights

    def expert_forward(self, e: int, x: np.ndarray) -> np.ndarray:
        """Forward pass through a single expert `e`."""
        return silu(x @ self.w_up[e]) @ self.w_down[e]

    def estimate_diagonal_fisher(
        self, x_cal: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate per-expert diagonal Fisher importance (F_up, F_down) and routing counts.

        Uses activation-weighted squared sensitivity on calibration tokens routed to each expert.
        """
        topk_idx, topk_weights = self.route(x_cal)
        f_up = np.full_like(self.w_up, 1e-4)
        f_down = np.full_like(self.w_down, 1e-4)
        counts = np.zeros(self.num_experts, dtype=np.float64)

        for e in range(self.num_experts):
            mask = np.any(topk_idx == e, axis=1)
            if not np.any(mask):
                continue
            xe = x_cal[mask]
            # Weight per token from gating score
            w_tok = np.sum(np.where(topk_idx[mask] == e, topk_weights[mask], 0.0), axis=1)
            counts[e] = float(np.sum(w_tok))

            pre = xe @ self.w_up[e]  # (n, d_ff)
            h = silu(pre)  # (n, d_ff)
            # Squared output-projection gradient proxy: E[w_tok^2 * h_j^2] for W_down
            h_sq = np.mean((w_tok[:, None] * h) ** 2, axis=0)  # (d_ff,)
            f_down[e] += h_sq[:, None] * (np.mean(self.w_down[e] ** 2, axis=1, keepdims=True) + 0.1)

            # Input-weighted squared sensitivity for W_up
            x_sq = np.mean((w_tok[:, None] * xe) ** 2, axis=0)  # (d_model,)
            sig = 1.0 / (1.0 + np.exp(-np.clip(pre, -40.0, 40.0)))
            dsilu = sig * (1.0 + pre * (1.0 - sig))
            dsilu_sq = np.mean(dsilu**2, axis=0)  # (d_ff,)
            down_norm_sq = np.sum(self.w_down[e] ** 2, axis=1)  # (d_ff,)
            f_up[e] += np.outer(x_sq, dsilu_sq * down_norm_sq + 1e-3)

        return f_up, f_down, counts


@dataclass
class MultiDomainDataset:
    """Stratified calibration and evaluation tokens across general + 3 rare domains."""

    x_cal: np.ndarray
    d_cal: np.ndarray  # 0=general, 1=code, 2=math, 3=multilingual
    x_eval_general: np.ndarray
    x_eval_rare: Dict[int, np.ndarray]  # domain_id -> tokens


def build_structured_moe_and_data(
    num_experts: int = 64,
    d_model: int = 32,
    d_ff: int = 48,
    top_k: int = 2,
    seed: int = 42,
) -> Tuple[MoELayer, MultiDomainDataset]:
    """Build a realistic 64- or 128-expert MoE with:
    - 18.75% rare-domain specialists (12/64 or 24/128 across niche code, math, multilingual)
    - 81.25% general-domain head experts arranged in functional clusters where redundant
      siblings share the same subspace up to random hidden-neuron permutations.
    """
    rng = np.random.default_rng(seed)

    # 18.75% rare specialists (4 per rare domain for E=64; 8 per rare domain for E=128)
    rare_per_domain = max(2, num_experts // 16)
    num_rare_domains = 3
    num_rare = rare_per_domain * num_rare_domains
    num_head = num_experts - num_rare

    # Number of distinct general clusters: ~31.25% of E (20 for E=64, 40 for E=128)
    # So up to 50% pruning (leaving E_rare + C_gen = 50% of E), every general cluster survives!
    # Past 60% pruning, head slots drop strictly below C_gen -> forced cross-cluster collisions!
    num_gen_clusters = max(4, (num_experts * 5) // 16)

    w_up = np.zeros((num_experts, d_model, d_ff), dtype=np.float64)
    w_down = np.zeros((num_experts, d_ff, d_model), dtype=np.float64)
    w_gate = np.zeros((d_model, num_experts), dtype=np.float64)
    router_bias = np.zeros(num_experts, dtype=np.float64)
    is_rare = np.zeros(num_experts, dtype=bool)
    domain_id = np.zeros(num_experts, dtype=np.int64)
    cluster_id = np.zeros(num_experts, dtype=np.int64)

    # Distinct unit-normalized cluster prototypes in R^{d_model}
    gen_protos = rng.standard_normal((num_gen_clusters, d_model))
    gen_protos /= np.linalg.norm(gen_protos, axis=1, keepdims=True)

    # Rare domain prototypes occupy distinct high-separation directions
    rare_protos = rng.standard_normal((num_rare_domains, d_model))
    rare_protos /= np.linalg.norm(rare_protos, axis=1, keepdims=True)

    # Base weights per general cluster
    gen_base_up = rng.standard_normal((num_gen_clusters, d_model, d_ff)) * (1.2 / np.sqrt(d_model))
    gen_base_down = rng.standard_normal((num_gen_clusters, d_ff, d_model)) * (1.2 / np.sqrt(d_ff))

    # Populate general head experts (0 .. num_head - 1)
    for e in range(num_head):
        c = e % num_gen_clusters
        cluster_id[e] = c
        domain_id[e] = 0
        is_rare[e] = False

        # Random hidden-neuron permutation (SGD symmetry) + slight sibling drift
        perm = rng.permutation(d_ff)
        drift_up = rng.standard_normal((d_model, d_ff)) * 0.025
        drift_down = rng.standard_normal((d_ff, d_model)) * 0.025
        w_up[e] = gen_base_up[c][:, perm] + drift_up
        w_down[e] = gen_base_down[c][perm, :] + drift_down

        # Router column aligned with cluster prototype + mild jitter
        g_vec = gen_protos[c] + rng.standard_normal(d_model) * 0.08
        w_gate[:, e] = 4.5 * (g_vec / np.linalg.norm(g_vec))
        router_bias[e] = 0.2

    # Populate rare-domain specialists (num_head .. num_experts - 1)
    for r_dom in range(num_rare_domains):
        dom_label = r_dom + 1
        # Distinct high-signal weights for each rare-domain specialist
        dom_base_up = rng.standard_normal((d_model, d_ff)) * (1.8 / np.sqrt(d_model))
        dom_base_down = rng.standard_normal((d_ff, d_model)) * (1.8 / np.sqrt(d_ff))
        for j in range(rare_per_domain):
            e = num_head + r_dom * rare_per_domain + j
            is_rare[e] = True
            domain_id[e] = dom_label
            cluster_id[e] = num_gen_clusters + r_dom

            # Each rare specialist has distinct sub-specialization
            perm = rng.permutation(d_ff)
            w_up[e] = dom_base_up[:, perm] + rng.standard_normal((d_model, d_ff)) * 0.12
            w_down[e] = dom_base_down[perm, :] + rng.standard_normal((d_ff, d_model)) * 0.12

            g_vec = rare_protos[r_dom] + rng.standard_normal(d_model) * 0.06
            w_gate[:, e] = 6.0 * (g_vec / np.linalg.norm(g_vec))
            # Slightly lower bias so general tokens never accidentally route to rare specialists
            router_bias[e] = -0.35

    moe = MoELayer(
        num_experts=num_experts,
        d_model=d_model,
        d_ff=d_ff,
        top_k=top_k,
        w_up=w_up,
        w_down=w_down,
        w_gate=w_gate,
        router_bias=router_bias,
        active_mask=np.ones(num_experts, dtype=bool),
        is_rare_specialist=is_rare,
        domain_id=domain_id,
        cluster_id=cluster_id,
    )

    # Build realistic calibration set (95.5% general, 1.5% each rare domain)
    # so global frequency ranks all rare specialists at the very bottom!
    n_cal_gen = 600
    n_cal_rare_each = 12  # ~1.9% each -> per-specialist global share ~0.4% << general ~1.8%
    cal_x_parts = []
    cal_d_parts = []

    gen_c_idx = rng.integers(0, num_gen_clusters, size=n_cal_gen)
    x_cal_gen = gen_protos[gen_c_idx] + rng.standard_normal((n_cal_gen, d_model)) * 0.18
    cal_x_parts.append(x_cal_gen)
    cal_d_parts.append(np.zeros(n_cal_gen, dtype=np.int64))

    for r_dom in range(num_rare_domains):
        xr = rare_protos[r_dom][None, :] + rng.standard_normal((n_cal_rare_each, d_model)) * 0.15
        cal_x_parts.append(xr)
        cal_d_parts.append(np.full(n_cal_rare_each, r_dom + 1, dtype=np.int64))

    x_cal = np.vstack(cal_x_parts)
    d_cal = np.concatenate(cal_d_parts)

    # Build held-out evaluation sets
    n_eval_gen = 320
    eval_c_idx = rng.integers(0, num_gen_clusters, size=n_eval_gen)
    x_eval_gen = gen_protos[eval_c_idx] + rng.standard_normal((n_eval_gen, d_model)) * 0.18

    x_eval_rare: Dict[int, np.ndarray] = {}
    for r_dom in range(num_rare_domains):
        x_eval_rare[r_dom + 1] = (
            rare_protos[r_dom][None, :] + rng.standard_normal((96, d_model)) * 0.15
        )

    dataset = MultiDomainDataset(
        x_cal=x_cal,
        d_cal=d_cal,
        x_eval_general=x_eval_gen,
        x_eval_rare=x_eval_rare,
    )
    return moe, dataset
