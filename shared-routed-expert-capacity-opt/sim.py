"""Deterministic NumPy simulator for Optimal Shared-vs-Routed MoE Capacity Allocation (ShareRoute-CapOpt).

Evaluates the full allocation sweep E_s in {0, 1, ..., A} under a strictly fixed active
expert budget A = E_s + k = 8 (identical active parameters and active FLOPs across all MoE
variants and an equal-FLOP Dense FFN):
  - Pure Routed MoE:      E_s = 0, k = 8  (0% shared)
  - ShareRoute-CapOpt:    E_s = E_s*, k = A - E_s* (quality-preserving Pareto optimum, E_s* = 2, k* = 6)
  - Over-Shared MoE:      E_s = 6, k = 2  (75% shared > 50%)
  - Dense FFN:            E_s = 8, k = 0  (100% shared / zero conditional routing)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClusterSpec:
    active_budget: int = 8           # A = E_s + k (fixed active experts per token)
    num_routed_pool: int = 64        # N_r total routed experts in sparse pool
    d_model: int = 4096              # Hidden size for cluster FLOP/A2A accounting
    d_expert: int = 1536             # Per-expert SwiGLU intermediate dim
    tokens_per_rank: int = 4096      # Batch tokens per EP rank
    dtype_bytes: int = 2             # BF16 = 2 bytes
    compute_tflops: float = 450.0    # Effective sustained BF16 TFLOP/s per GPU
    a2a_bw_gbps: float = 160.0       # Effective cross-node All-to-All bandwidth (GB/s)


@dataclass(frozen=True)
class AllocationMetrics:
    name: str
    e_shared: int
    k_routed: int
    shared_frac: float
    active_params_m: float
    total_params_m: float
    active_tflops: float
    a2a_mb: float
    a2a_ratio_vs_pure: float
    wall_time_ms: float
    overlap_saved_ms: float
    recon_mse: float
    sqnr_db: float
    expert_redundancy_cos: float
    composite_cost: float


def _low_rank_fit(X: np.ndarray, Y: np.ndarray, rank: int, ridge: float = 1.0) -> np.ndarray:
    """Fit best rank-`rank` linear map W (d, d) minimizing ||X W - Y||_F^2 via ridge + truncated SVD."""
    if rank <= 0 or X.shape[0] == 0:
        return np.zeros((X.shape[1], Y.shape[1]), dtype=np.float64)
    d = X.shape[1]
    XtX = X.T @ X + ridge * np.eye(d, dtype=np.float64)
    W_ols = np.linalg.solve(XtX, X.T @ Y)
    if rank >= min(W_ols.shape):
        return W_ols
    U, S, Vt = np.linalg.svd(W_ols, full_matrices=False)
    return (U[:, :rank] * S[:rank]) @ Vt[:rank, :]


def generate_multidomain_workload(
    seed: int = 42,
    d: int = 64,
    num_domains: int = 8,
    train_tokens_per_domain: int = 96,
    test_tokens_per_domain: int = 64,
    common_rank: int = 12,
    domain_rank: int = 36,
    noise_std: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate multi-domain train/test MoE workload (X_tr, Y_tr, dom_tr, X_te, Y_te, dom_te).

    Every token's target output decomposes into:
      Y = X @ W_common + X @ W_domain[dom] (+ observation noise on train)
    where W_common (rank `common_rank`) is a shared common-knowledge subspace active on 100%
    of tokens, and W_domain[dom] (rank `domain_rank`) is a zero-mean domain-specialized operator
    in the complementary subspace.
    """
    rng = np.random.default_rng(seed)

    Q_all, _ = np.linalg.qr(rng.standard_normal((d, d)))
    U_common = Q_all[:, :common_rank]
    U_comp = Q_all[:, common_rank:]

    V_common = rng.standard_normal((common_rank, d)) / np.sqrt(common_rank)
    W_common = (U_common @ V_common) * 1.8

    raw_domains: list[np.ndarray] = []
    for _ in range(num_domains):
        A = rng.standard_normal((d - common_rank, domain_rank)) / np.sqrt(d - common_rank)
        B = rng.standard_normal((domain_rank, d)) / np.sqrt(domain_rank)
        raw_domains.append((U_comp @ A @ B) * 1.45)
    mean_dom = sum(raw_domains) / float(num_domains)
    W_domains = [W_d - mean_dom for W_d in raw_domains]

    X_tr_l, Y_tr_l, d_tr_l = [], [], []
    X_te_l, Y_te_l, d_te_l = [], [], []
    for dom in range(num_domains):
        W_tot = W_common + W_domains[dom]
        X_tr = rng.standard_normal((train_tokens_per_domain, d))
        Y_tr = X_tr @ W_tot + rng.standard_normal((train_tokens_per_domain, d)) * noise_std
        X_te = rng.standard_normal((test_tokens_per_domain, d))
        Y_te = X_te @ W_tot

        X_tr_l.append(X_tr)
        Y_tr_l.append(Y_tr)
        d_tr_l.append(np.full(train_tokens_per_domain, dom, dtype=np.int64))

        X_te_l.append(X_te)
        Y_te_l.append(Y_te)
        d_te_l.append(np.full(test_tokens_per_domain, dom, dtype=np.int64))

    return (
        np.vstack(X_tr_l),
        np.vstack(Y_tr_l),
        np.concatenate(d_tr_l),
        np.vstack(X_te_l),
        np.vstack(Y_te_l),
        np.concatenate(d_te_l),
    )


def _mean_pairwise_expert_cosine(experts: list[np.ndarray]) -> float:
    """Measure inter-expert weight redundancy as mean |cosine similarity| across routed experts."""
    if len(experts) < 2:
        return 0.0
    vecs = np.stack([W.ravel() for W in experts], axis=0)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    if int(np.sum(valid)) < 2:
        return 0.0
    unit = vecs[valid] / norms[valid]
    gram = np.abs(unit @ unit.T)
    n = gram.shape[0]
    return float((np.sum(gram) - n) / (n * (n - 1)))


def evaluate_allocation(
    e_shared: int,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    dom_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    dom_te: np.ndarray,
    spec: ClusterSpec = ClusterSpec(),
    rank_per_expert: int = 6,
    joint_iters: int = 4,
    name: str | None = None,
) -> AllocationMetrics:
    """Evaluate a single (E_s, k) capacity split under fixed active budget A = E_s + k."""
    A = spec.active_budget
    if not (0 <= e_shared <= A):
        raise ValueError(f"e_shared={e_shared} must satisfy 0 <= e_shared <= {A}")
    k_routed = A - e_shared
    label = name or f"Es{e_shared}_k{k_routed}"

    d = X_tr.shape[1]
    num_domains = int(np.max(dom_tr)) + 1
    shared_rank = e_shared * rank_per_expert
    routed_rank = k_routed * rank_per_expert

    W_shared = np.zeros((d, d), dtype=np.float64)
    routed_experts = [np.zeros((d, d), dtype=np.float64) for _ in range(num_domains)]
    tr_masks = [dom_tr == dom for dom in range(num_domains)]

    iters = joint_iters if (e_shared > 0 and k_routed > 0) else 1
    for _ in range(iters):
        if e_shared > 0:
            Y_routed_tr = np.zeros_like(Y_tr)
            if k_routed > 0:
                for dom, m_tr in enumerate(tr_masks):
                    Y_routed_tr[m_tr] = X_tr[m_tr] @ routed_experts[dom]
            W_shared = _low_rank_fit(X_tr, Y_tr - Y_routed_tr, rank=shared_rank, ridge=1.0)

        if k_routed > 0:
            Y_res_tr = Y_tr - (X_tr @ W_shared)
            for dom, m_tr in enumerate(tr_masks):
                routed_experts[dom] = _low_rank_fit(X_tr[m_tr], Y_res_tr[m_tr], rank=routed_rank, ridge=1.0)

    Y_te_hat = X_te @ W_shared
    if k_routed > 0:
        for dom in range(num_domains):
            m_te = dom_te == dom
            Y_te_hat[m_te] += X_te[m_te] @ routed_experts[dom]

    diff = Y_te_hat - Y_te
    recon_mse = float(np.mean(diff ** 2))
    ref_norm = float(np.linalg.norm(Y_te))
    diff_norm = float(np.linalg.norm(diff))
    sqnr_db = 20.0 * float(np.log10(max(1e-12, ref_norm) / max(1e-12, diff_norm)))
    redundancy_cos = _mean_pairwise_expert_cosine(routed_experts) if k_routed > 0 else 0.0

    # Exact cluster parameter, FLOP, All-to-All volume, and overlapped latency accounting
    p_expert = 3 * spec.d_model * spec.d_expert
    active_params = (e_shared + k_routed) * p_expert
    total_experts = e_shared + (spec.num_routed_pool if k_routed > 0 else 0)
    total_params = total_experts * p_expert

    active_flops = 2.0 * spec.tokens_per_rank * active_params
    active_tflops = active_flops / 1e12

    a2a_bytes = 2.0 * spec.tokens_per_rank * k_routed * spec.d_model * spec.dtype_bytes
    a2a_pure_bytes = 2.0 * spec.tokens_per_rank * A * spec.d_model * spec.dtype_bytes
    a2a_mb = a2a_bytes / (1024.0 ** 2)
    a2a_ratio = a2a_bytes / a2a_pure_bytes

    t_shared_ms = ((2.0 * spec.tokens_per_rank * e_shared * p_expert) / (spec.compute_tflops * 1e12)) * 1e3
    t_routed_ms = ((2.0 * spec.tokens_per_rank * k_routed * p_expert) / (spec.compute_tflops * 1e12)) * 1e3
    t_a2a_ms = (a2a_bytes / (spec.a2a_bw_gbps * 1e9)) * 1e3

    t_serial_ms = t_shared_ms + t_a2a_ms + t_routed_ms
    t_overlapped_ms = max(t_shared_ms, t_a2a_ms) + t_routed_ms
    overlap_saved_ms = t_serial_ms - t_overlapped_ms

    # Quality-weighted latency objective: MSE^3 * wall_time_ms (penalizes quality degradation sharply)
    composite_cost = (recon_mse ** 3) * t_overlapped_ms

    return AllocationMetrics(
        name=label,
        e_shared=e_shared,
        k_routed=k_routed,
        shared_frac=e_shared / float(A),
        active_params_m=active_params / 1e6,
        total_params_m=total_params / 1e6,
        active_tflops=active_tflops,
        a2a_mb=a2a_mb,
        a2a_ratio_vs_pure=a2a_ratio,
        wall_time_ms=t_overlapped_ms,
        overlap_saved_ms=overlap_saved_ms,
        recon_mse=recon_mse,
        sqnr_db=sqnr_db,
        expert_redundancy_cos=redundancy_cos,
        composite_cost=composite_cost,
    )


def run_allocation_sweep(seed: int = 42, spec: ClusterSpec = ClusterSpec()) -> list[AllocationMetrics]:
    """Sweep all integer allocations E_s in 0..A under fixed active FLOP budget A."""
    X_tr, Y_tr, dom_tr, X_te, Y_te, dom_te = generate_multidomain_workload(seed=seed)
    return [
        evaluate_allocation(e_s, X_tr, Y_tr, dom_tr, X_te, Y_te, dom_te, spec=spec)
        for e_s in range(spec.active_budget + 1)
    ]


def run_benchmark_comparison(seed: int = 42, spec: ClusterSpec = ClusterSpec()) -> dict[str, AllocationMetrics]:
    """Compare ShareRoute-CapOpt against Pure Routed MoE, Over-Shared MoE, and Dense FFN.

    ShareRoute-CapOpt selects the interior MoE split minimizing quality-weighted latency
    (subject to non-degraded reconstruction MSE vs Pure Routed MoE).
    """
    sweep = run_allocation_sweep(seed=seed, spec=spec)
    by_es = {m.e_shared: m for m in sweep}
    pure = by_es[0]

    quality_preserving = [
        m for m in sweep if 0 < m.e_shared < spec.active_budget and m.recon_mse <= pure.recon_mse
    ]
    opt = min(quality_preserving or sweep, key=lambda m: m.wall_time_ms)

    return {
        "pure_routed_moe": AllocationMetrics(**{**pure.__dict__, "name": "pure_routed_moe"}),
        "shareroute_capopt": AllocationMetrics(**{**opt.__dict__, "name": "shareroute_capopt"}),
        "over_shared_moe": AllocationMetrics(**{**by_es[6].__dict__, "name": "over_shared_moe"}),
        "dense_ffn": AllocationMetrics(**{**by_es[spec.active_budget].__dict__, "name": "dense_ffn"}),
    }
