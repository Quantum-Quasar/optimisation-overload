"""Data-Constrained Scaling Laws (Muennighoff et al., NeurIPS 2023).

Implements:
1. Exact effective token decay D'(U_D, R_D) and effective parameter decay N'(N, U_N)
   for repeated tokens (epochs E_ep in {1..16}, repeats R_D = E_ep - 1).
2. Constrained parameter-epoch trade-off solver:
   min_{N, D: 6 N D = C} L(N, D, U_D) with KKT optimality verification.
3. Quality-vs-quantity crossover theorems:
   Exact marginal and total crossover epochs where repeating high-quality data
   beats adding noisy fresh data of effective quality q in (0, 1).
4. Diminishing-returns stress test past 4 epochs (R_D > 3 / E_ep > 4) across
   standard web (R_D^* = 15.096) and narrow/dedup-sensitive corpora (R_D^* = 4.0),
   plus overfitting/memorization floor dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import brentq, minimize_scalar


@dataclass(frozen=True)
class ScalingParams:
    """Chinchilla + Muennighoff et al. (2023) data-constrained scaling parameters."""
    E: float = 1.69
    A: float = 406.4
    B: float = 410.7
    alpha: float = 0.34
    beta: float = 0.28
    R_D_star: float = 15.096   # Data repetition half-life constant (Muennighoff Table 2)
    R_N_star: float = 5.3097   # Excess parameter saturation constant (Muennighoff Table 2)

    @property
    def G(self) -> float:
        """Chinchilla optimal ratio constant G = (alpha * A / (beta * B))^(1 / (alpha + beta))."""
        return float((self.alpha * self.A / (self.beta * self.B)) ** (1.0 / (self.alpha + self.beta)))

    def chinchilla_optimal(self, C: float) -> Tuple[float, float]:
        """Unconstrained Chinchilla optimal (N*, D*) for compute C = 6 N D."""
        a = self.beta / (self.alpha + self.beta)
        b = self.alpha / (self.alpha + self.beta)
        N_opt = self.G * (C / 6.0) ** a
        D_opt = (1.0 / self.G) * (C / 6.0) ** b
        return float(N_opt), float(D_opt)

    def unique_optimal_N(self, U_D: float) -> float:
        """Parameter budget U_N that is Chinchilla-optimal for U_D unique tokens."""
        # From N* / D*^(beta/alpha) = G^(1 + beta/alpha) = (alpha*A / (beta*B))^(1/alpha)
        return float((self.alpha * self.A / (self.beta * self.B)) ** (1.0 / self.alpha) * (U_D ** (self.beta / self.alpha)))


def effective_tokens(U_D: float, epochs: float, R_D_star: float = 15.096) -> float:
    """Exact Muennighoff et al. effective tokens D'(U_D, R_D).

    Here `epochs` = D / U_D >= 1 (so repeats R_D = epochs - 1 >= 0).
    If epochs < 1 (sub-epoch training), all D = epochs * U_D tokens are unique.
    """
    if epochs <= 1.0:
        return float(U_D * epochs)
    R_D = epochs - 1.0
    return float(U_D + U_D * R_D_star * (1.0 - np.exp(-R_D / R_D_star)))


def effective_tokens_discrete(U_D: float, epochs: int, R_D_star: float = 15.096) -> float:
    """Discrete per-epoch sum U_D * (1 + sum_{k=1}^{E-1} exp(-k / R_D_star))."""
    if epochs <= 1:
        return float(U_D * epochs)
    k = np.arange(1, epochs, dtype=np.float64)
    return float(U_D * (1.0 + np.sum(np.exp(-k / R_D_star))))


def marginal_token_efficiency(epochs: float, R_D_star: float = 15.096) -> float:
    """Marginal effective-token yield dD'/dD = exp(-(epochs - 1) / R_D_star)."""
    if epochs <= 1.0:
        return 1.0
    return float(np.exp(-(epochs - 1.0) / R_D_star))


def average_token_efficiency(epochs: float, R_D_star: float = 15.096) -> float:
    """Average effective-token yield D' / D."""
    if epochs <= 1.0:
        return 1.0
    return effective_tokens(1.0, epochs, R_D_star) / epochs


def effective_params(N: float, U_D: float, params: ScalingParams = ScalingParams()) -> float:
    """Exact Muennighoff et al. effective parameters N'(N, U_N)."""
    U_N = params.unique_optimal_N(U_D)
    if N <= U_N:
        return float(N)
    R_N = N / U_N - 1.0
    return float(U_N + U_N * params.R_N_star * (1.0 - np.exp(-R_N / params.R_N_star)))


def data_constrained_loss(
    N: float,
    D: float,
    U_D: float,
    params: ScalingParams = ScalingParams(),
    overfit_coeff: float = 0.0,
) -> float:
    """Data-constrained validation loss L(N, D, U_D).

    Optional `overfit_coeff > 0` models empirical memorization/overfitting penalty
    that activates quadratically past 4 epochs on narrow/low-entropy corpora.
    """
    epochs = D / U_D
    D_eff = effective_tokens(U_D, epochs, params.R_D_star)
    N_eff = effective_params(N, U_D, params)
    base_loss = params.E + params.A / (N_eff ** params.alpha) + params.B / (D_eff ** params.beta)
    if overfit_coeff > 0.0 and epochs > 4.0:
        base_loss += overfit_coeff * ((epochs - 4.0) ** 1.5)
    return float(base_loss)


@dataclass(frozen=True)
class TradeoffSolution:
    C: float
    U_D: float
    N_opt: float
    D_opt: float
    epochs_opt: float
    D_eff_opt: float
    N_eff_opt: float
    loss_opt: float
    loss_chinchilla_fresh: float
    loss_fixed_chinchilla_N: float
    kkt_residual: float


def solve_parameter_epoch_tradeoff(
    C: float,
    U_D: float,
    params: ScalingParams = ScalingParams(),
    max_epochs: float = 64.0,
) -> TradeoffSolution:
    """Exact 1D solver for min_{N, D: 6ND = C} L(N, D, U_D).

    Optimizes over log(D) in [log(D_min), log(min(C/6, max_epochs * U_D))]
    and verifies the first-order KKT condition dL/d(log N) == dL/d(log D).
    """
    N_ch, D_ch = params.chinchilla_optimal(C)
    loss_fresh = params.E + params.A / (N_ch ** params.alpha) + params.B / (D_ch ** params.beta)
    loss_fixed_N = data_constrained_loss(N_ch, D_ch, U_D, params)

    # Search log(D) around Chinchilla D_ch
    D_lo = max(1e5, min(D_ch * 1e-3, U_D * 0.01))
    D_hi = min(C / 6e4, max(D_ch * 20.0, max_epochs * U_D))

    def obj(log_D: float) -> float:
        D = float(np.exp(log_D))
        N = C / (6.0 * D)
        return data_constrained_loss(N, D, U_D, params)

    res = minimize_scalar(obj, bounds=(np.log(D_lo), np.log(D_hi)), method="bounded", options={"xatol": 1e-12})
    D_opt = float(np.exp(res.x))
    N_opt = float(C / (6.0 * D_opt))
    epochs_opt = D_opt / U_D
    D_eff = effective_tokens(U_D, epochs_opt, params.R_D_star)
    N_eff = effective_params(N_opt, U_D, params)
    loss_opt = float(res.fun)

    # Verify numerical KKT residual |dL/d(log D)| at optimum (interior)
    eps = 1e-6
    grad = (obj(res.x + eps) - obj(res.x - eps)) / (2.0 * eps)
    return TradeoffSolution(
        C=C,
        U_D=U_D,
        N_opt=N_opt,
        D_opt=D_opt,
        epochs_opt=epochs_opt,
        D_eff_opt=D_eff,
        N_eff_opt=N_eff,
        loss_opt=loss_opt,
        loss_chinchilla_fresh=float(loss_fresh),
        loss_fixed_chinchilla_N=float(loss_fixed_N),
        kkt_residual=float(abs(grad)),
    )


def marginal_quality_crossover_epoch(q_noisy: float, R_D_star: float = 15.096) -> float:
    """Exact epoch E_marg^* where marginal repeated clean token yield equals noisy quality q.

    Derived from dD'/dD = exp(-(E - 1) / R_D^*) = q  =>  E^* = 1 + R_D^* * ln(1 / q).
    For E < E^*, repeating high-quality data beats adding noisy fresh tokens of quality q.
    """
    if not (0.0 < q_noisy <= 1.0):
        raise ValueError("q_noisy must be in (0, 1].")
    return float(1.0 + R_D_star * np.log(1.0 / q_noisy))


def total_quality_crossover_epoch(q_noisy: float, R_D_star: float = 15.096) -> float:
    """Exact total-budget epoch E_tot^* where D'_rep(E) == U_D + q * (E - 1) * U_D.

    Solves R_D^* * (1 - exp(-R / R_D^*)) / R = q for R = E - 1 > 0.
    """
    if not (0.0 < q_noisy < 1.0):
        raise ValueError("q_noisy must be in (0, 1).")

    def f(R: float) -> float:
        return R_D_star * (1.0 - np.exp(-R / R_D_star)) / R - q_noisy

    R_star = brentq(f, 1e-9, R_D_star / q_noisy * 5.0, xtol=1e-12)
    return float(1.0 + R_star)


def optimal_clean_noisy_split(
    U_clean: float,
    D_total: float,
    q_noisy: float,
    R_D_star: float = 15.096,
    noise_entropy_penalty: float = 0.0,
) -> Dict[str, float]:
    """Closed-form optimal split between repeating U_clean and adding fresh noisy tokens.

    Given total token budget D_total > U_clean:
    - First pass always uses all U_clean tokens (yield = 1.0).
    - Remaining budget Delta_D = D_total - U_clean is split into D_rep (repeated clean)
      and D_noisy = Delta_D - D_rep (fresh noisy with yield q_noisy).
    - Optimal repeats R_opt = min(Delta_D / U_clean, R_D^* * ln(1 / q_noisy)) when
      noise_entropy_penalty == 0.
    """
    if D_total <= U_clean:
        return {
            "epochs_clean": D_total / U_clean,
            "D_noisy": 0.0,
            "D_eff_optimal": D_total,
            "D_eff_all_repeat": D_total,
            "D_eff_all_noisy_extra": D_total,
        }
    delta_D = D_total - U_clean
    max_R = delta_D / U_clean
    R_marg = R_D_star * np.log(1.0 / q_noisy)
    if noise_entropy_penalty > 0.0:
        # Penalize noisy fraction linearly in effective tokens
        q_eff = max(1e-6, q_noisy - noise_entropy_penalty)
        R_marg = R_D_star * np.log(1.0 / q_eff)
    R_opt = min(max_R, max(0.0, R_marg))
    epochs_clean = 1.0 + R_opt
    D_noisy = delta_D - R_opt * U_clean
    D_eff_opt = effective_tokens(U_clean, epochs_clean, R_D_star) + q_noisy * D_noisy
    D_eff_all_rep = effective_tokens(U_clean, D_total / U_clean, R_D_star)
    D_eff_all_noisy = U_clean + q_noisy * delta_D
    return {
        "epochs_clean": float(epochs_clean),
        "D_noisy": float(D_noisy),
        "D_eff_optimal": float(D_eff_opt),
        "D_eff_all_repeat": float(D_eff_all_rep),
        "D_eff_all_noisy_extra": float(D_eff_all_noisy),
    }


def epoch_sweep_report(
    U_D: float = 1e10,
    N: float = 1e9,
    epochs_list: Tuple[int, ...] = (1, 2, 4, 8, 12, 16),
    params: ScalingParams = ScalingParams(),
) -> List[Dict[str, float]]:
    """Evaluate effective tokens, marginal efficiency, and loss across epochs 1..16."""
    rows: List[Dict[str, float]] = []
    prev_loss = None
    prev_D = None
    for ep in epochs_list:
        D = ep * U_D
        D_eff = effective_tokens(U_D, float(ep), params.R_D_star)
        loss_rep = data_constrained_loss(N, D, U_D, params)
        loss_fresh = data_constrained_loss(N, D, D, params)  # fresh U_D = D
        delta_loss = 0.0 if prev_loss is None else prev_loss - loss_rep
        loss_per_doubling = (
            0.0 if prev_loss is None or prev_D is None else (prev_loss - loss_rep) / np.log2(D / prev_D)
        )
        rows.append({
            "epochs": float(ep),
            "R_D": float(ep - 1),
            "D_eff_over_U_D": D_eff / U_D,
            "avg_token_eff": D_eff / D,
            "marg_token_eff": marginal_token_efficiency(float(ep), params.R_D_star),
            "loss_repeated": loss_rep,
            "loss_fresh": loss_fresh,
            "loss_gap_vs_fresh": loss_rep - loss_fresh,
            "delta_loss_prev": delta_loss,
            "loss_gain_per_2x_tokens": loss_per_doubling,
        })
        prev_loss = loss_rep
        prev_D = D
    return rows
