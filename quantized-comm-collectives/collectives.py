"""Numerical collective communication algorithms: Baselines, HR-EF-AllReduce, and Asym-Q-A2A."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from quantizers import (
    block_fwht_inverse,
    block_fwht_rotate,
    compute_metrics,
    generate_distribution,
    quantize_bf16,
    quantize_dispatch,
    quantize_int4_groupwise,
    quantize_outlier_split,
)


def exact_allreduce_mean(tensors: np.ndarray) -> np.ndarray:
    """Exact FP64 reference AllReduce (mean across P ranks). Input shape: (P, D)."""
    return np.mean(np.asarray(tensors, dtype=np.float64), axis=0)


def bf16_ring_allreduce_mean(tensors: np.ndarray) -> np.ndarray:
    """Uncompressed BF16 Ring AllReduce (each hop adds in BF16)."""
    p, _ = tensors.shape
    acc = quantize_bf16(tensors[0])
    for r in range(1, p):
        acc = quantize_bf16(acc + quantize_bf16(tensors[r]))
    return acc / float(p)


def hop_requant_ring_allreduce_mean(
    tensors: np.ndarray,
    fmt: str = "int4",
    group_size: int = 64,
) -> tuple[np.ndarray, int]:
    """Naive Hop-by-Hop Re-Quantized Ring AllReduce.

    Performs P-1 sequential dequant -> add -> re-quantize hops along the ring.
    Returns (mean_estimate, num_sequential_quant_rounds).
    """
    p, _ = tensors.shape
    acc, _ = quantize_dispatch(tensors[0], fmt=fmt, group_size=group_size, hadamard=False)
    for r in range(1, p):
        acc = acc + tensors[r]
        acc, _ = quantize_dispatch(acc, fmt=fmt, group_size=group_size, hadamard=False)
    return acc / float(p), p - 1


def hier_direct_quant_allreduce_mean(
    tensors: np.ndarray,
    fmt: str = "int4",
    group_size: int = 64,
    gpus_per_node: int = 8,
    hadamard: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, int, float]:
    """Hierarchical 2D Direct-Sum Quantized AllReduce (O(1) quantization rounds).

    Step 1: Intra-node NVLink exact FP32 sum across gpus_per_node local ranks.
    Step 2: Single quantization per node (1 round total), then FP32 inter-node accumulation.
    Returns (mean_estimate, quant_rounds_per_node, eff_bits_per_elem).
    """
    p, d = tensors.shape
    g = min(p, gpus_per_node)
    n_nodes = p // g
    node_sums = tensors.reshape(n_nodes, g, d).sum(axis=1)

    if n_nodes == 1:
        return node_sums[0] / float(p), 0, 16.0

    acc = np.zeros(d, dtype=np.float64)
    eff_bits = 16.0
    for n in range(n_nodes):
        q_node, eff_bits = quantize_dispatch(
            node_sums[n], fmt=fmt, group_size=group_size, hadamard=hadamard, seed=seed + n
        )
        acc += q_node
    return acc / float(p), 1, eff_bits


# ===========================================================================
# Novel Algorithm 1: HR-EF-AllReduce
# Hadamard-Rotated Residual-Error-Feedback Hierarchical Collective
# ===========================================================================

@dataclass
class HREFAllReduceState:
    """Per-node residual error feedback buffers for HR-EF-AllReduce."""
    n_nodes: int
    dim: int
    fmt: str = "int4"
    block_size: int = 64
    gpus_per_node: int = 8
    use_error_feedback: bool = True
    use_hadamard: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        self.residuals = np.zeros((self.n_nodes, self.dim), dtype=np.float64)
        self.step_count = 0

    def allreduce_mean(self, tensors: np.ndarray) -> tuple[np.ndarray, float]:
        """Run one HR-EF-AllReduce step across P = n_nodes * gpus_per_node ranks."""
        p, d = tensors.shape
        g = min(p, self.gpus_per_node)
        n_nodes = p // g
        assert n_nodes == self.n_nodes and d == self.dim

        # Step 1: Intra-node NVLink exact FP32 reduction
        node_sums = tensors.reshape(n_nodes, g, d).sum(axis=1)

        acc = np.zeros(d, dtype=np.float64)
        eff_bits = 16.0
        for n in range(n_nodes):
            u = node_sums[n] + (self.residuals[n] if self.use_error_feedback else 0.0)
            if self.use_hadamard:
                rot = block_fwht_rotate(u, block_size=self.block_size, seed=self.seed)
                q_rot, eff_bits = quantize_dispatch(
                    rot, fmt=self.fmt, group_size=self.block_size, hadamard=False
                )
                q_val = block_fwht_inverse(q_rot, block_size=self.block_size, seed=self.seed)
            else:
                q_val, eff_bits = quantize_dispatch(
                    u, fmt=self.fmt, group_size=self.block_size, hadamard=False
                )

            if self.use_error_feedback:
                self.residuals[n] = u - q_val
            acc += q_val

        self.step_count += 1
        return acc / float(p), eff_bits


def run_ef_convergence_experiment(
    p: int = 32,
    dim: int = 1024,
    steps: int = 50,
    lr: float = 0.08,
    fmt: str = "int4",
    block_size: int = 64,
    seed: int = 123,
) -> dict[str, dict[str, float]]:
    """Multi-step distributed SGD on a quadratic objective with small gradients + +/-12 sigma outlier channels.

    In each 64-element block, 1 channel carries a large zero-mean-across-nodes +/-12 sigma
    stochastic spike, setting the unrotated INT4 quantization step to ~12/7 = 1.71 while
    the true bulk gradient is ~0.05-0.30 (below half-LSB = 0.857).
      - Without Error Feedback (no_ef_int4): bulk gradients round to 0 -> COMPLETE STALL.
      - With Error Feedback + no Hadamard (no_hadamard_ef_int4): recovers slowly with high variance.
      - With HR-EF-AllReduce (Hadamard + EF): spreads outlier energy across block + conserves
        100% of sub-LSB gradient mass -> converges to exact FP64 optimum!
    """
    rng = np.random.default_rng(seed)
    theta_star = rng.standard_normal(dim) * 0.25
    hess_diag = np.linspace(0.5, 1.5, dim)

    g_node = 8
    n_nodes = p // g_node

    theta_fp64 = np.zeros(dim, dtype=np.float64)
    theta_href = np.zeros(dim, dtype=np.float64)
    theta_noef = np.zeros(dim, dtype=np.float64)
    theta_nohad_ef = np.zeros(dim, dtype=np.float64)

    href_state = HREFAllReduceState(
        n_nodes=n_nodes, dim=dim, fmt=fmt, block_size=block_size,
        gpus_per_node=g_node, use_error_feedback=True, use_hadamard=True, seed=seed,
    )
    noef_state = HREFAllReduceState(
        n_nodes=n_nodes, dim=dim, fmt=fmt, block_size=block_size,
        gpus_per_node=g_node, use_error_feedback=False, use_hadamard=False, seed=seed,
    )
    nohad_ef_state = HREFAllReduceState(
        n_nodes=n_nodes, dim=dim, fmt=fmt, block_size=block_size,
        gpus_per_node=g_node, use_error_feedback=True, use_hadamard=False, seed=seed,
    )

    cons_state = HREFAllReduceState(
        n_nodes=n_nodes, dim=dim, fmt=fmt, block_size=block_size,
        gpus_per_node=g_node, use_error_feedback=True, use_hadamard=True, seed=seed,
    )
    sum_true = np.zeros(dim, dtype=np.float64)
    sum_quant = np.zeros(dim, dtype=np.float64)

    # Fixed outlier channel per 64-element block (zero-mean across nodes, non-zero per node)
    n_blocks = dim // block_size
    outlier_cols = np.array([b * block_size for b in range(n_blocks)])

    for t in range(steps):
        # Construct per-node heavy-tailed gradient noise whose average across nodes is 0,
        # so the exact true mean gradient is preserved, while each node sees a +/-12 sigma spike.
        node_noise = np.zeros((n_nodes, dim), dtype=np.float64)
        node_signs = np.array([1.0 if (n + t) % 2 == 0 else -1.0 for n in range(n_nodes)])
        node_noise[:, outlier_cols] = node_signs[:, None] * 12.0
        # Broadcast node_noise equally across each node's g_node ranks
        rank_noise = np.repeat(node_noise, g_node, axis=0)

        g_true_fp64 = hess_diag * (theta_fp64 - theta_star)
        g_true_href = hess_diag * (theta_href - theta_star)
        g_true_noef = hess_diag * (theta_noef - theta_star)
        g_true_nohad = hess_diag * (theta_nohad_ef - theta_star)

        # Shared stream for exact conservation check
        rank_grads_cons = g_true_fp64[None, :] + rank_noise
        q_cons, _ = cons_state.allreduce_mean(rank_grads_cons)
        sum_true += rank_grads_cons.mean(axis=0)
        sum_quant += q_cons

        q_href, _ = href_state.allreduce_mean(g_true_href[None, :] + rank_noise)
        q_noef, _ = noef_state.allreduce_mean(g_true_noef[None, :] + rank_noise)
        q_nohad, _ = nohad_ef_state.allreduce_mean(g_true_nohad[None, :] + rank_noise)

        theta_fp64 -= lr * g_true_fp64
        theta_href -= lr * q_href
        theta_noef -= lr * q_noef
        theta_nohad_ef -= lr * q_nohad

    def _loss(th: np.ndarray) -> float:
        diff = th - theta_star
        return float(0.5 * np.mean(hess_diag * diff * diff))

    cons_residual = cons_state.residuals.sum(axis=0) / float(p)
    conservation_max_err = float(np.max(np.abs((sum_quant + cons_residual) - sum_true)))

    init_loss = _loss(np.zeros(dim))
    return {
        "init_loss": {"loss": init_loss},
        "fp64_exact": {
            "loss": _loss(theta_fp64),
            "rel_err_to_star": float(np.linalg.norm(theta_fp64 - theta_star) / np.linalg.norm(theta_star)),
        },
        "hr_ef_int4": {
            "loss": _loss(theta_href),
            "rel_err_to_star": float(np.linalg.norm(theta_href - theta_star) / np.linalg.norm(theta_star)),
            "conservation_max_err": conservation_max_err,
        },
        "no_hadamard_ef_int4": {
            "loss": _loss(theta_nohad_ef),
            "rel_err_to_star": float(np.linalg.norm(theta_nohad_ef - theta_star) / np.linalg.norm(theta_star)),
        },
        "no_ef_int4": {
            "loss": _loss(theta_noef),
            "rel_err_to_star": float(np.linalg.norm(theta_noef - theta_star) / np.linalg.norm(theta_star)),
        },
    }


# ===========================================================================
# Novel Algorithm 2: Asym-Q-A2A
# Adaptive Precision Dispatch-Combine for MoE All-to-All
# ===========================================================================

def simulate_moe_all_to_all(
    n_tokens: int = 512,
    d_model: int = 512,
    n_experts: int = 8,
    top_k: int = 2,
    block_size: int = 64,
    seed: int = 77,
) -> dict[str, dict[str, float]]:
    """Simulate a realistic MoE Dispatch -> Expert FFN -> Combine All-to-All layer.

    Compares symmetric vs. asymmetric Dispatch/Combine quantization schemes on heavy-tailed
    post-FFN expert outputs (+/-12 sigma outlier channels + heterogeneous expert norms).
    """
    rng = np.random.default_rng(seed)

    # 1. Post-RMSNorm token representations (bounded dynamic range)
    x = rng.standard_normal((n_tokens, d_model))
    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)

    # 2. Router logits -> top-k experts & softmax gate weights
    logits = rng.standard_normal((n_tokens, n_experts)) * 1.2
    topk_idx = np.argpartition(logits, -top_k, axis=-1)[:, -top_k:]
    topk_logits = np.take_along_axis(logits, topk_idx, axis=-1)
    exp_l = np.exp(topk_logits - np.max(topk_logits, axis=-1, keepdims=True))
    gates = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    # 3. Expert SwiGLU weights + heavy-tailed channel amplification on combine outputs
    d_ff = d_model // 2
    w_up = rng.standard_normal((n_experts, d_model, d_ff)) / np.sqrt(d_model)
    w_gate = rng.standard_normal((n_experts, d_model, d_ff)) / np.sqrt(d_model)
    w_down = rng.standard_normal((n_experts, d_ff, d_model)) / np.sqrt(d_ff)

    # ~1% heavy-tailed output channels (realistic LLM massive activation channels)
    n_out_ch = max(1, d_model // 100)
    outlier_channels = rng.choice(d_model, size=n_out_ch, replace=False)
    ch_scale = np.ones(d_model, dtype=np.float64)
    ch_scale[outlier_channels] = 12.0
    expert_scales = np.linspace(0.6, 2.2, n_experts)

    def _expert_forward(tok_in: np.ndarray, e_id: int) -> np.ndarray:
        h_up = tok_in @ w_up[e_id]
        h_g = tok_in @ w_gate[e_id]
        sig = 1.0 / (1.0 + np.exp(-np.clip(h_g, -20.0, 20.0)))
        act = (h_g * sig) * h_up
        return (act @ w_down[e_id]) * (ch_scale * expert_scales[e_id])

    def _run_scheme(disp_mode: str, comb_mode: str) -> tuple[np.ndarray, float, float]:
        if disp_mode == "fp64":
            x_disp, b_disp = x, 64.0
        elif disp_mode == "bf16":
            x_disp, b_disp = quantize_bf16(x), 16.0
        elif disp_mode == "int4":
            x_disp, b_disp = quantize_int4_groupwise(x, group_size=block_size)
        elif disp_mode == "int4_had":
            x_disp, b_disp = quantize_dispatch(x, fmt="int4", group_size=block_size, hadamard=True, seed=seed)
        elif disp_mode == "fp8_e4m3_tensor":
            x_disp, b_disp = quantize_dispatch(x, fmt="fp8_e4m3_tensor", group_size=block_size, hadamard=False)
        elif disp_mode == "fp8_e4m3_had":
            x_disp, b_disp = quantize_dispatch(x, fmt="fp8_e4m3", group_size=block_size, hadamard=True, seed=seed)
        elif disp_mode == "fp8_e4m3":
            x_disp, b_disp = quantize_dispatch(x, fmt="fp8_e4m3", group_size=block_size, hadamard=False)
        else:
            raise ValueError(disp_mode)

        y_out = np.zeros((n_tokens, d_model), dtype=np.float64)
        b_comb = 16.0
        for e in range(n_experts):
            tok_mask_rows, slot_idx = np.where(topk_idx == e)
            if tok_mask_rows.size == 0:
                continue
            raw_e = _expert_forward(x_disp[tok_mask_rows], e)
            if comb_mode == "fp64":
                q_e, b_comb = raw_e, 64.0
            elif comb_mode == "bf16":
                q_e, b_comb = quantize_bf16(raw_e), 16.0
            elif comb_mode == "int4":
                q_e, b_comb = quantize_int4_groupwise(raw_e, group_size=block_size)
            elif comb_mode == "fp8_e4m3_tensor":
                q_e, b_comb = quantize_dispatch(raw_e, fmt="fp8_e4m3_tensor", group_size=block_size, hadamard=False)
            elif comb_mode == "fp8_e4m3":
                q_e, b_comb = quantize_dispatch(raw_e, fmt="fp8_e4m3", group_size=block_size, hadamard=False)
            elif comb_mode == "fp8_e5m2_outlier":
                q_e, b_comb = quantize_outlier_split(
                    raw_e, outlier_frac=0.01, base_fmt="fp8_e5m2", block_size=block_size
                )
            else:
                raise ValueError(comb_mode)

            w_g = gates[tok_mask_rows, slot_idx][:, None]
            np.add.at(y_out, tok_mask_rows, w_g * q_e)

        return y_out, b_disp, b_comb

    y_ref, _, _ = _run_scheme("fp64", "fp64")

    schemes = {
        "BF16-Sym-A2A": ("bf16", "bf16"),
        "INT4-Sym-A2A": ("int4", "int4"),
        "FP8-E4M3-Tensor-Sym-A2A": ("fp8_e4m3_tensor", "fp8_e4m3_tensor"),
        "FP8-E4M3-Block-Sym-A2A": ("fp8_e4m3", "fp8_e4m3"),
        "Asym-Q-A2A (INT4-Had + BF16)": ("int4_had", "bf16"),
        "Asym-Q-A2A-Outlier (INT4-Had + FP8-E5M2+1%BF16)": ("int4_had", "fp8_e5m2_outlier"),
        "Asym-Q-A2A-FP8 (FP8-E4M3-Had + BF16)": ("fp8_e4m3_had", "bf16"),
        "Reversed-Asym (BF16 + INT4)": ("bf16", "int4"),
    }

    results: dict[str, dict[str, float]] = {}
    for name, (d_m, c_m) in schemes.items():
        y_hat, b_d, b_c = _run_scheme(d_m, c_m)
        m = compute_metrics(y_ref, y_hat)
        non_out = np.ones(d_model, dtype=bool)
        non_out[outlier_channels] = False
        m_bulk = compute_metrics(y_ref[:, non_out], y_hat[:, non_out])
        results[name] = {
            "mse": m["mse"],
            "snr_db": m["snr_db"],
            "bulk_snr_db": m_bulk["snr_db"],
            "rel_l2": m["rel_l2"],
            "dispatch_bits": b_d,
            "combine_bits": b_c,
            "total_bits": b_d + b_c,
            "comm_reduction_vs_bf16": 32.0 / (b_d + b_c),
        }
    return results
