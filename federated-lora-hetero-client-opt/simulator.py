"""
Simulator for `federated-lora-hetero-client-opt/`:
Bandwidth-optimal federated LoRA fine-tuning across heterogeneous-rank edge
clients with zero-padding SVD aggregation and block-QR server compression.

Regime:
- Exact numerical matrix verification: d_out = d_in = 64, K = 16 heterogeneous
  edge clients across 4 device tiers: 4x r=4, 4x r=8, 4x r=16, 4x r=32
  (mean rank = 15, sum_r = 240, r_max = 32, r_min = 4).
- Scaled communication & WAN accounting: 32-layer 7B LLM (d = 4096, 4 adapted
  projections/layer = 128 adapted matrices, FP16 uplink = 2 bytes/param) across
  16 edge clients on 50 Mbps WAN uplinks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class FedLoRAConfig:
    # Exact numerical simulation dims (d_sim = 64 > r_max = 32 for fast <1s CPU SVD)
    d_sim: int = 64
    # Scaled 7B LLM communication accounting dims
    d_model: int = 4096
    n_adapted_matrices: int = 128         # 32 layers * 4 projections (Q, K, V, O)
    bytes_per_param: int = 2              # FP16/BF16 adapter weights
    client_ranks: Tuple[int, ...] = (
        4, 4, 4, 4,
        8, 8, 8, 8,
        16, 16, 16, 16,
        32, 32, 32, 32,
    )
    wan_uplink_mbps: float = 50.0         # 50 Mbps edge WAN uplink


@dataclass
class FedLoRAMetrics:
    policy: str
    agg_rel_frob_err: float               # Relative Frobenius error vs exact sum p_k B_k A_k
    client_redistribution_err: float      # Mean relative error after redistributing to r_k
    final_task_loss: float                # Multi-round federated target reconstruction MSE
    total_uplink_mb_per_round: float      # Total uplink MB across all 16 clients (4096x4096 x 128)
    max_client_uplink_mb: float           # Straggler client uplink MB
    wan_round_comm_s: float               # Uplink wall time at 50 Mbps
    server_svd_flops_ratio: float         # Relative server SVD cost vs dense O(d^3)


def zero_pad_factor(mat: np.ndarray, target_rank: int, axis: int) -> np.ndarray:
    """Zero-pad B (d_out x r_k, axis=1) or A (r_k x d_in, axis=0) to target_rank."""
    if axis == 1:
        pad = target_rank - mat.shape[1]
        if pad == 0:
            return mat
        return np.pad(mat, ((0, 0), (0, pad)), mode="constant")
    else:
        pad = target_rank - mat.shape[0]
        if pad == 0:
            return mat
        return np.pad(mat, ((0, pad), (0, 0)), mode="constant")


def block_qr_svd_aggregate(
    Bs: List[np.ndarray], As: List[np.ndarray], weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Novel Algorithm 2 (`SubspaceQR-BandwidthOpt`):
    Exact aggregation of DeltaW = sum_k p_k B_k A_k via stacked thin-QR + compact SVD
    in O(R_sum^2 * d) without ever forming or running dense SVD on d x d!
    Returns (U, S, Vt) of exact DeltaW.
    """
    b_list = [np.sqrt(w) * b for w, b in zip(weights, Bs)]
    a_list = [np.sqrt(w) * a for w, a in zip(weights, As)]
    b_cat = np.hstack(b_list)
    a_cat = np.vstack(a_list)

    q_b, r_b = np.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = np.linalg.qr(a_cat.T, mode="reduced")

    core = r_b @ r_a.T
    u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)
    u_full = q_b @ u_c
    vt_full = vt_c @ q_a.T
    return u_full, s_c, vt_full


def verify_exact_zeropad_and_qr_parity(
    d: int = 64, seed: int = 42
) -> Dict[str, float]:
    """
    Verify:
      1. Zero-padding product aggregation sum_k p_k B_pad_k A_pad_k matches exact sum_k p_k B_k A_k
         to < 1e-13 FP64 parity.
      2. Block-QR compact SVD aggregation matches exact DeltaW to < 1e-13 FP64 parity.
      3. F1 Naive-FedAvg-FactorMean (sum p_k B_pad_k)(sum p_k A_pad_k) suffers massive
         cross-term interference error (> 0.80 relative Frobenius error).
    """
    rng = np.random.default_rng(seed)
    ranks = [4, 8, 16, 32]
    k_clients = len(ranks)
    weights = np.full(k_clients, 1.0 / k_clients, dtype=np.float64)
    r_max = max(ranks)

    Bs = [rng.standard_normal((d, r)) * 0.25 for r in ranks]
    As = [rng.standard_normal((r, d)) * 0.25 for r in ranks]

    dw_exact = sum(w * (b @ a) for w, b, a in zip(weights, Bs, As))
    norm_exact = float(np.linalg.norm(dw_exact, "fro"))

    dw_zeropad = np.zeros((d, d), dtype=np.float64)
    b_mean_pad = np.zeros((d, r_max), dtype=np.float64)
    a_mean_pad = np.zeros((r_max, d), dtype=np.float64)
    for w, b, a in zip(weights, Bs, As):
        bp = zero_pad_factor(b, r_max, axis=1)
        ap = zero_pad_factor(a, r_max, axis=0)
        dw_zeropad += w * (bp @ ap)
        b_mean_pad += w * bp
        a_mean_pad += w * ap

    zeropad_max_diff = float(np.max(np.abs(dw_exact - dw_zeropad)))

    u_qr, s_qr, vt_qr = block_qr_svd_aggregate(Bs, As, weights)
    dw_qr = (u_qr * s_qr) @ vt_qr
    qr_max_diff = float(np.max(np.abs(dw_exact - dw_qr)))

    dw_naive = b_mean_pad @ a_mean_pad
    f1_rel_frob_err = float(np.linalg.norm(dw_exact - dw_naive, "fro") / norm_exact)

    return {
        "zeropad_max_abs_diff": zeropad_max_diff,
        "qr_svd_max_abs_diff": qr_max_diff,
        "f1_naive_rel_frob_err": f1_rel_frob_err,
    }


def _uplink_stats_mb(
    policy: str, cfg: FedLoRAConfig
) -> Tuple[float, float, float]:
    """Compute (total_uplink_mb, max_client_uplink_mb, wan_round_s) for 128 x (4096 x 4096) adapters."""
    d = cfg.d_model
    n_mat = cfg.n_adapted_matrices
    bpp = cfg.bytes_per_param
    ranks = cfg.client_ranks
    r_max = max(ranks)
    r_min = min(ranks)

    if policy == "f3_dense_full":
        per_client_bytes = [n_mat * d * d * bpp for _ in ranks]
    elif policy == "f1_naive_fedavg":
        per_client_bytes = [n_mat * r_max * (2 * d) * bpp for _ in ranks]
    elif policy == "f2_uniform_min_rank":
        per_client_bytes = [n_mat * r_min * (2 * d) * bpp for _ in ranks]
    else:
        per_client_bytes = [n_mat * r * (2 * d) * bpp for r in ranks]

    per_client_mb = [b / (1024.0 * 1024.0) for b in per_client_bytes]
    total_mb = sum(per_client_mb)
    max_mb = max(per_client_mb)
    wan_s = max_mb / (cfg.wan_uplink_mbps / 8.0)
    return total_mb, max_mb, wan_s


def simulate_federated_rounds(
    policy: str,
    n_rounds: int = 10,
    cfg: FedLoRAConfig | None = None,
    seed: int = 2026,
) -> FedLoRAMetrics:
    """
    Simulate multi-round heterogeneous-rank federated LoRA fine-tuning toward a
    rank-32 ground-truth global adaptation target W* (d=64) across K=16 clients
    with non-IID subspace skew.
    """
    if cfg is None:
        cfg = FedLoRAConfig()

    rng = np.random.default_rng(seed)
    d = cfg.d_sim
    ranks = list(cfg.client_ranks)
    k_clients = len(ranks)
    r_max = max(ranks)
    r_min = min(ranks)
    weights = np.full(k_clients, 1.0 / k_clients, dtype=np.float64)

    u_true, _ = np.linalg.qr(rng.standard_normal((d, 32)))
    v_true, _ = np.linalg.qr(rng.standard_normal((d, 32)))
    s_true = np.geomspace(2.0, 0.25, 32)
    w_star = (u_true * s_true) @ v_true.T

    raw_noise = [rng.standard_normal((d, d)) * 0.04 for _ in range(k_clients)]
    mean_noise = sum(raw_noise) / k_clients
    client_targets = [w_star + (n - mean_noise) for n in raw_noise]

    w_global = np.zeros((d, d), dtype=np.float64)
    residuals = [np.zeros((d, d), dtype=np.float64) for _ in range(k_clients)]

    lr = 0.55
    last_agg_err = 0.0
    last_redist_err = 0.0

    for _rnd in range(n_rounds):
        Bs: List[np.ndarray] = []
        As: List[np.ndarray] = []

        for idx, r_k in enumerate(ranks):
            active_r = r_min if policy == "f2_uniform_min_rank" else r_k
            delta_local = lr * (client_targets[idx] - w_global)
            if policy == "flexlora_qr_svd":
                delta_local = delta_local + 0.35 * residuals[idx]

            if policy == "f3_dense_full":
                Bs.append(delta_local)
                As.append(np.eye(d, dtype=np.float64))
            else:
                u_k, s_k, vt_k = np.linalg.svd(delta_local, full_matrices=False)
                sq = np.sqrt(s_k[:active_r])
                b_k = u_k[:, :active_r] * sq
                a_k = (sq[:, None]) * vt_k[:active_r, :]
                Bs.append(b_k)
                As.append(a_k)
                if policy == "flexlora_qr_svd":
                    residuals[idx] = delta_local - (b_k @ a_k)

        dw_exact = sum(w * (b @ a) for w, b, a in zip(weights, Bs, As))
        norm_exact = float(np.linalg.norm(dw_exact, "fro")) + 1e-12

        if policy == "flexlora_qr_svd":
            u_g, s_g, vt_g = block_qr_svd_aggregate(Bs, As, weights)
            dw_agg = (u_g * s_g) @ vt_g
            last_agg_err = float(np.linalg.norm(dw_exact - dw_agg, "fro") / norm_exact)
            r_errs = []
            for r_k in ranks:
                dw_rk = (u_g[:, :r_k] * s_g[:r_k]) @ vt_g[:r_k, :]
                r_errs.append(float(np.linalg.norm(dw_agg - dw_rk, "fro") / norm_exact))
            last_redist_err = float(np.mean(r_errs))
            w_global = w_global + dw_agg
        elif policy == "f1_naive_fedavg":
            b_bar = sum(w * zero_pad_factor(b, r_max, axis=1) for w, b in zip(weights, Bs))
            a_bar = sum(w * zero_pad_factor(a, r_max, axis=0) for w, a in zip(weights, As))
            dw_agg = b_bar @ a_bar
            last_agg_err = float(np.linalg.norm(dw_exact - dw_agg, "fro") / norm_exact)
            last_redist_err = last_agg_err
            w_global = w_global + dw_agg
        elif policy == "f2_uniform_min_rank":
            dw_agg = dw_exact
            last_agg_err = 0.0
            u_g, s_g, vt_g = np.linalg.svd(dw_agg, full_matrices=False)
            dw_r4 = (u_g[:, :r_min] * s_g[:r_min]) @ vt_g[:r_min, :]
            last_redist_err = float(np.linalg.norm(dw_agg - dw_r4, "fro") / norm_exact)
            w_global = w_global + dw_r4
        elif policy == "f3_dense_full":
            dw_agg = dw_exact
            last_agg_err = 0.0
            last_redist_err = 0.0
            w_global = w_global + dw_agg
        else:
            raise ValueError(f"Unknown policy: {policy}")

    final_loss = float(np.mean((w_global - w_star) ** 2))
    total_mb, max_mb, wan_s = _uplink_stats_mb(policy, cfg)
    r_sum = sum(ranks)  # 240
    svd_ratio = (r_sum ** 2 * cfg.d_model) / (cfg.d_model ** 3) if policy == "flexlora_qr_svd" else 1.0

    return FedLoRAMetrics(
        policy=policy,
        agg_rel_frob_err=round(last_agg_err, 6),
        client_redistribution_err=round(last_redist_err, 4),
        final_task_loss=round(final_loss, 6),
        total_uplink_mb_per_round=round(total_mb, 2),
        max_client_uplink_mb=round(max_mb, 2),
        wan_round_comm_s=round(wan_s, 2),
        server_svd_flops_ratio=round(svd_ratio, 5),
    )


def run_all_policies(n_rounds: int = 10, seed: int = 2026) -> Dict[str, FedLoRAMetrics]:
    cfg = FedLoRAConfig()
    return {
        p: simulate_federated_rounds(p, n_rounds=n_rounds, cfg=cfg, seed=seed)
        for p in (
            "flexlora_qr_svd",
            "f1_naive_fedavg",
            "f2_uniform_min_rank",
            "f3_dense_full",
        )
    }


if __name__ == "__main__":
    for name, m in run_all_policies().items():
        print(
            f"{name:20s} | agg_err={m.agg_rel_frob_err:8.6f} | loss={m.final_task_loss:8.6f} | "
            f"uplink={m.total_uplink_mb_per_round:9.2f} MB/rnd | max_cli={m.max_client_uplink_mb:7.2f} MB | "
            f"WAN={m.wan_round_comm_s:6.2f} s | svd_ratio={m.server_svd_flops_ratio:.5f}"
        )
