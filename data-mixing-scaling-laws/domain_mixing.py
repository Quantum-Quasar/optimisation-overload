"""Automated Domain-Mixture Optimization: DoReMi Group-DRO vs. RegMix Proxy Regression.

Implements:
1. Heterogeneous K-domain scaling landscape (Code, Math, Wikipedia, Books, Web-Filtered,
   Noisy-Scrape) with distinct irreducible entropies E_k, scaling exponents (alpha_k, beta_k),
   cross-domain transfer matrix T_{kj}, natural corpus weights, and downstream utility weights.
2. Baselines: Uniform, Proportional (natural corpus), and Oracle (exact target-scale optimum).
3. DoReMi (Xie et al., 2023): Group-DRO mirror-ascent with calibrated reference model, plus
   miscalibrated/raw-loss reference stress test showing collapse onto high-entropy noisy domains.
4. RegMix (Liu et al., 2025): Dirichlet-sampled proxy runs at small scale (N_proxy, D_proxy),
   log-domain Ridge surrogate regression, and top-k / SLSQP optimization, evaluated for
   10x and 100x proxy-to-target transfer.
5. Emergent Domain Phase-Transition Stress Test: Math/Reasoning is flat/unlearnable below
   N_crit = 1.5B and unlocks steep data-scaling above N_crit, breaking small-proxy RegMix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import brentq, minimize


@dataclass(frozen=True)
class DomainSpec:
    name: str
    E: float               # Irreducible entropy (nats)
    A: float               # Parameter scaling amplitude
    B: float               # Data scaling amplitude
    alpha: float           # Parameter scaling exponent
    beta: float            # Data scaling exponent
    D0: float              # Offset tokens (prevents divergence at w_k -> 0)
    natural_weight: float  # Natural corpus proportion p_nat
    eval_weight: float     # Target downstream benchmark utility weight u_k


@dataclass
class MultiDomainLandscape:
    domains: List[DomainSpec]
    transfer_matrix: np.ndarray  # K x K, diagonal = 1.0, off-diagonal T_{kj} >= 0
    # Optional emergent phase-transition parameters for stress test
    emergent_domain_idx: Optional[int] = None
    emergent_N_crit: float = 1.5e9
    emergent_steepness: float = 4.0
    emergent_B_post: float = 520.0
    emergent_beta_post: float = 0.28

    @property
    def K(self) -> int:
        return len(self.domains)

    @property
    def names(self) -> List[str]:
        return [d.name for d in self.domains]

    @property
    def natural_weights(self) -> np.ndarray:
        w = np.array([d.natural_weight for d in self.domains], dtype=np.float64)
        return w / w.sum()

    @property
    def eval_weights(self) -> np.ndarray:
        u = np.array([d.eval_weight for d in self.domains], dtype=np.float64)
        return u / u.sum()

    def _emergent_gate(self, N: float) -> float:
        if self.emergent_domain_idx is None:
            return 0.0
        z = self.emergent_steepness * (np.log10(N) - np.log10(self.emergent_N_crit))
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0))))

    def domain_losses(self, w: np.ndarray, N: float, D: float) -> np.ndarray:
        """Per-domain validation loss L_k(N, D; w) in nats."""
        w = np.clip(np.asarray(w, dtype=np.float64), 1e-6, 1.0)
        w = w / np.sum(w)
        D_eff = D * (self.transfer_matrix @ w)
        losses = np.empty(self.K, dtype=np.float64)
        gate = self._emergent_gate(N)
        for k, d in enumerate(self.domains):
            if self.emergent_domain_idx is not None and k == self.emergent_domain_idx:
                # Below N_crit: flat pre-emergent plateau (almost zero sensitivity to w_math)
                # Above N_crit: steep learnable power-law unlocked with strong sensitivity to D_eff
                loss_pre = d.E + 0.90 + d.A / (N ** d.alpha) + d.B / ((D_eff[k] + d.D0) ** d.beta)
                loss_post = d.E + d.A / (N ** d.alpha) + self.emergent_B_post / ((D_eff[k] + d.D0) ** self.emergent_beta_post)
                losses[k] = (1.0 - gate) * loss_pre + gate * loss_post
            else:
                losses[k] = d.E + d.A / (N ** d.alpha) + d.B / ((D_eff[k] + d.D0) ** d.beta)
        return losses

    def target_loss(self, w: np.ndarray, N: float, D: float) -> float:
        """Weighted downstream evaluation loss sum_k u_k L_k(N, D; w)."""
        return float(np.dot(self.eval_weights, self.domain_losses(w, N, D)))

    def loss_gradient_w(self, w: np.ndarray, N: float, D: float, eps: float = 1e-6) -> np.ndarray:
        """Finite-difference gradient d L_target / d w."""
        w = np.asarray(w, dtype=np.float64)
        grad = np.zeros(self.K, dtype=np.float64)
        for k in range(self.K):
            dw = np.zeros(self.K)
            dw[k] = eps
            grad[k] = (self.target_loss(w + dw, N, D) - self.target_loss(w - dw, N, D)) / (2.0 * eps)
        return grad


def build_default_landscape(emergent_math: bool = False) -> MultiDomainLandscape:
    """Construct a realistic 6-domain pretraining landscape.

    Domains:
      0: Code          (low E, steep beta, high downstream value, 8% natural)
      1: Math          (low E, steep beta — or flat pre-emergent plateau below N_crit)
      2: Wikipedia     (low-mod E, moderate beta, 6% natural)
      3: Books         (moderate E, moderate beta, 12% natural)
      4: Web-Filtered  (moderate E, broad transfer, 45% natural)
      5: Noisy-Scrape  (very high E=3.45, tiny learnable B=2.5, 25% natural, 0% eval weight)
    """
    if not emergent_math:
        math_spec = DomainSpec("Math", E=1.35, A=340.0, B=460.0, alpha=0.33, beta=0.30, D0=2e7, natural_weight=0.04, eval_weight=0.25)
    else:
        # Below N_crit=1.5B, Math has tiny B=3.0 (virtually flat w.r.t. w_math at proxy 100M).
        # Above N_crit, emergent_B_post=520.0, emergent_beta_post=0.28 unlocks steep Math scaling.
        math_spec = DomainSpec("Math", E=1.35, A=340.0, B=3.0, alpha=0.33, beta=0.28, D0=2e7, natural_weight=0.04, eval_weight=0.35)

    domains = [
        DomainSpec("Code",         E=1.20, A=310.0, B=420.0, alpha=0.34, beta=0.30, D0=3e7, natural_weight=0.08, eval_weight=0.25 if not emergent_math else 0.20),
        math_spec,
        DomainSpec("Wikipedia",    E=1.65, A=260.0, B=290.0, alpha=0.34, beta=0.27, D0=2e7, natural_weight=0.06, eval_weight=0.15),
        DomainSpec("Books",        E=1.85, A=290.0, B=320.0, alpha=0.34, beta=0.26, D0=4e7, natural_weight=0.12, eval_weight=0.15),
        DomainSpec("Web-Filtered", E=1.95, A=300.0, B=360.0, alpha=0.34, beta=0.27, D0=5e7, natural_weight=0.45, eval_weight=0.20 if not emergent_math else 0.15),
        DomainSpec("Noisy-Scrape", E=3.45, A=80.0,  B=2.5,   alpha=0.25, beta=0.08, D0=5e7, natural_weight=0.25, eval_weight=0.00),
    ]

    # Positive cross-domain transfer matrix T_{kj} (row k = target domain, col j = source domain)
    T = np.array([
        [1.00, 0.14, 0.04, 0.03, 0.06, 0.01],  # Code benefits from Math, Web
        [0.12, 1.00, 0.04, 0.02, 0.03, 0.00],  # Math benefits slightly from Code
        [0.03, 0.04, 1.00, 0.12, 0.15, 0.02],  # Wikipedia benefits from Web, Books
        [0.02, 0.02, 0.10, 1.00, 0.14, 0.02],  # Books benefits from Web, Wiki
        [0.05, 0.03, 0.14, 0.15, 1.00, 0.04],  # Web-Filtered
        [0.01, 0.00, 0.02, 0.02, 0.05, 1.00],  # Noisy-Scrape
    ], dtype=np.float64)

    return MultiDomainLandscape(
        domains=domains,
        transfer_matrix=T,
        emergent_domain_idx=1 if emergent_math else None,
        emergent_N_crit=1.5e9,
        emergent_steepness=4.0,
        emergent_B_post=520.0,
        emergent_beta_post=0.28,
    )


def solve_oracle_mixture(landscape: MultiDomainLandscape, N: float, D: float) -> Tuple[np.ndarray, float]:
    """Exact target-scale optimum w* = argmin_{w in simplex} L_target(w; N, D)."""
    K = landscape.K
    best_w = None
    best_loss = float("inf")
    starts = [
        np.ones(K) / K,
        landscape.natural_weights,
        np.clip(landscape.eval_weights, 1e-3, 1.0),
    ]
    for w0 in starts:
        w0 = w0 / w0.sum()
        res = minimize(
            lambda w: landscape.target_loss(w, N, D),
            w0,
            method="SLSQP",
            bounds=[(1e-4, 1.0)] * K,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"ftol": 1e-12, "maxiter": 500},
        )
        w_cand = np.clip(res.x, 1e-4, 1.0)
        w_cand /= np.sum(w_cand)
        loss_cand = landscape.target_loss(w_cand, N, D)
        if loss_cand < best_loss:
            best_loss = loss_cand
            best_w = w_cand
    assert best_w is not None
    return best_w, best_loss


def run_doremi(
    landscape: MultiDomainLandscape,
    N_proxy: float,
    D_proxy: float,
    steps: int = 200,
    eta: float = 0.8,
    smoothing_c: float = 1e-3,
    reference_mode: str = "calibrated",
    ref_noise_bias: float = 0.85,
) -> Dict[str, object]:
    """DoReMi Group-DRO (Xie et al., NeurIPS 2023) mirror-ascent domain reweighting.

    reference_mode:
      - "calibrated": Reference model converged at (N_proxy, D_proxy) on balanced reference
        mixture so irreducible entropy E_k cancels cleanly; excess loss reflects learnable
        headroom, automatically down-weighting unlearnable high-entropy Noisy-Scrape.
      - "raw_loss": No reference subtraction (L_k^ref = 0). High-entropy Noisy-Scrape
        dominates excess loss and hijacks the mixture!
      - "miscalibrated_ref": Reference loss underestimated by `ref_noise_bias` on
        Noisy-Scrape, causing DoReMi to severely overweight the unlearnable noisy domain.
    """
    K = landscape.K
    w = np.ones(K, dtype=np.float64) / K
    u_unif = np.ones(K, dtype=np.float64) / K

    if reference_mode == "calibrated":
        w_ref = 0.5 * landscape.natural_weights + 0.5 * u_unif
        L_ref = landscape.domain_losses(w_ref, N_proxy, D_proxy)
    elif reference_mode == "raw_loss":
        L_ref = np.zeros(K, dtype=np.float64)
    elif reference_mode == "miscalibrated_ref":
        w_ref = landscape.natural_weights
        L_ref = landscape.domain_losses(w_ref, N_proxy, D_proxy)
        L_ref[-1] = max(0.0, L_ref[-1] - ref_noise_bias)
    else:
        raise ValueError(f"Unknown reference_mode: {reference_mode}")

    D_step = D_proxy / steps
    cum_D_w = np.full(K, 1e-6 * D_proxy, dtype=np.float64)
    w_hist = np.zeros((steps, K), dtype=np.float64)

    for t in range(steps):
        cum_D_w += D_step * w
        D_t = float(np.sum(cum_D_w))
        w_eff_so_far = cum_D_w / D_t
        L_t = landscape.domain_losses(w_eff_so_far, N_proxy, D_t)
        excess = np.maximum(0.0, L_t - L_ref)
        logits = np.log(np.maximum(w, 1e-12)) + eta * excess
        logits -= np.max(logits)
        w_tilde = np.exp(logits)
        w_tilde /= np.sum(w_tilde)
        w = (1.0 - smoothing_c) * w_tilde + smoothing_c * u_unif
        w_hist[t] = w

    w_bar = np.mean(w_hist, axis=0)
    w_bar /= np.sum(w_bar)
    return {
        "weights": w_bar,
        "final_weights": w,
        "L_ref": L_ref,
        "mode": reference_mode,
    }


def _regmix_features(W: np.ndarray) -> np.ndarray:
    """Feature map for RegMix surrogate: [1, log(w + eps), w, w^2] capturing power-law curvature."""
    W = np.atleast_2d(W)
    W = np.clip(W, 1e-4, 1.0)
    log_w = np.log(W)
    return np.hstack([np.ones((W.shape[0], 1)), log_w, W, W ** 2])


def run_regmix(
    landscape: MultiDomainLandscape,
    N_proxy: float,
    D_proxy: float,
    n_samples: int = 96,
    eval_noise_std: float = 0.002,
    ridge_lambda: float = 1e-3,
    n_sim_candidates: int = 4000,
    top_k: int = 20,
    seed: int = 42,
) -> Dict[str, object]:
    """RegMix (Liu et al., ICLR 2025): Proxy sampling + surrogate regression + simulated optimization."""
    rng = np.random.default_rng(seed)
    K = landscape.K
    W_train = rng.dirichlet(np.full(K, 0.8), size=n_samples)
    y_true = np.array([landscape.target_loss(w, N_proxy, D_proxy) for w in W_train], dtype=np.float64)
    y_obs = y_true + rng.normal(0.0, eval_noise_std, size=n_samples)

    X = _regmix_features(W_train)
    reg = ridge_lambda * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    theta = np.linalg.solve(X.T @ X + reg, X.T @ y_obs)

    y_hat = X @ theta
    ss_res = float(np.sum((y_obs - y_hat) ** 2))
    ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    r2_proxy = 1.0 - ss_res / max(ss_tot, 1e-12)

    def surrogate(w: np.ndarray) -> float:
        w_c = np.clip(w, 1e-4, 1.0)
        w_c = w_c / np.sum(w_c)
        return float((_regmix_features(w_c) @ theta)[0])

    W_cand = rng.dirichlet(np.full(K, 0.7), size=n_sim_candidates)
    y_cand = _regmix_features(W_cand) @ theta
    top_idx = np.argsort(y_cand)[:top_k]
    w_topk = np.mean(W_cand[top_idx], axis=0)
    w_topk /= np.sum(w_topk)

    res = minimize(
        surrogate,
        w_topk,
        method="SLSQP",
        bounds=[(1e-3, 1.0)] * K,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-10, "maxiter": 300},
    )
    w_opt = np.clip(res.x, 1e-3, 1.0)
    w_opt /= np.sum(w_opt)
    return {
        "weights": w_opt,
        "weights_topk": w_topk,
        "proxy_r2": r2_proxy,
        "n_samples": n_samples,
    }


def compute_equivalent_token_multiplier(
    landscape: MultiDomainLandscape,
    w_method: np.ndarray,
    w_baseline: np.ndarray,
    N: float,
    D: float,
) -> float:
    """Compute token/FLOP multiplier s >= 0 such that baseline needs s * D tokens to match w_method."""
    target_val = landscape.target_loss(w_method, N, D)
    base_val = landscape.target_loss(w_baseline, N, D)
    if abs(target_val - base_val) < 1e-12:
        return 1.0

    def f(log_s: float) -> float:
        return landscape.target_loss(w_baseline, N, D * np.exp(log_s)) - target_val

    lo, hi = -6.0, 6.0
    if f(lo) * f(hi) > 0:
        return float(np.exp(hi) if target_val < base_val else np.exp(lo))
    log_s = brentq(f, lo, hi, xtol=1e-10)
    return float(np.exp(log_s))


def evaluate_proxy_to_target_transfer(
    emergent_math: bool = False,
    N_proxy: float = 1e8,
    D_proxy: float = 2e9,
    target_scales: Tuple[Tuple[str, float, float], ...] = (
        ("10x (1B / 20B)", 1e9, 2e10),
        ("100x (10B / 200B)", 1e10, 2e11),
    ),
    seed: int = 42,
) -> Dict[str, object]:
    """Run all mixture methods at proxy scale and evaluate transfer at 10x and 100x target scales."""
    landscape = build_default_landscape(emergent_math=emergent_math)
    K = landscape.K
    w_unif = np.ones(K) / K
    w_prop = landscape.natural_weights
    doremi_cal = run_doremi(landscape, N_proxy, D_proxy, reference_mode="calibrated")
    doremi_raw = run_doremi(landscape, N_proxy, D_proxy, reference_mode="raw_loss")
    doremi_mis = run_doremi(landscape, N_proxy, D_proxy, reference_mode="miscalibrated_ref")
    regmix = run_regmix(landscape, N_proxy, D_proxy, seed=seed)

    methods = {
        "Uniform": w_unif,
        "Proportional": w_prop,
        "DoReMi-Calibrated": doremi_cal["weights"],
        "DoReMi-RawLoss": doremi_raw["weights"],
        "DoReMi-MiscalRef": doremi_mis["weights"],
        "RegMix": regmix["weights"],
    }

    scale_results = {}
    for label, N_t, D_t in target_scales:
        w_oracle, loss_oracle = solve_oracle_mixture(landscape, N_t, D_t)
        rows = {}
        for m_name, w_m in methods.items():
            loss_m = landscape.target_loss(w_m, N_t, D_t)
            speedup = compute_equivalent_token_multiplier(landscape, w_m, w_prop, N_t, D_t)
            rows[m_name] = {
                "target_loss": loss_m,
                "regret_vs_oracle": loss_m - loss_oracle,
                "token_speedup_vs_prop": speedup,
                "noisy_weight": float(w_m[-1]),
                "math_weight": float(w_m[1]),
                "code_weight": float(w_m[0]),
            }
        rows["Oracle"] = {
            "target_loss": loss_oracle,
            "regret_vs_oracle": 0.0,
            "token_speedup_vs_prop": compute_equivalent_token_multiplier(landscape, w_oracle, w_prop, N_t, D_t),
            "noisy_weight": float(w_oracle[-1]),
            "math_weight": float(w_oracle[1]),
            "code_weight": float(w_oracle[0]),
        }
        g_proxy = landscape.loss_gradient_w(regmix["weights"], N_proxy, D_proxy)
        g_target = landscape.loss_gradient_w(regmix["weights"], N_t, D_t)
        scale_results[label] = {
            "N": N_t,
            "D": D_t,
            "oracle_weights": w_oracle,
            "methods": rows,
            "grad_l2_shift": float(np.linalg.norm(g_target - g_proxy)),
            "grad_cosine_sim": float(
                np.dot(g_proxy, g_target) / (np.linalg.norm(g_proxy) * np.linalg.norm(g_target) + 1e-12)
            ),
        }

    return {
        "emergent_math": emergent_math,
        "domain_names": landscape.names,
        "proxy_r2": regmix["proxy_r2"],
        "weights": methods,
        "scales": scale_results,
    }
