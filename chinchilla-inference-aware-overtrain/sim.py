"""Deterministic Inference-Amortized Overtraining Scaling Law Simulator (InfAware-Chinchilla).

Jointly minimizes total lifecycle compute:
    C_tot(N; D_inf) = C_train(N, D(N)) + C_inf(N, D_inf) = 6 * N * D(N) + 2 * N * D_inf
subject to an iso-loss constraint from the Chinchilla parametric scaling law:
    L(N, D) = E + A / N^alpha + B / D^beta = L*

Compares InfAware-Chinchilla against:
  1. Classic Chinchilla (D_inf = 0 optimum, ~20:1 tokens/param)
  2. Fixed 100:1 Overtrain (D = 100 * N on the iso-loss contour)
  3. Naive Smallest-Model (N = 1.05 * N_min(L*) on the iso-loss contour)
across serving lifetime demands D_inf in [10^10, 10^14] tokens (10B to 100T).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar


@dataclass(frozen=True)
class ScalingLawParams:
    """Chinchilla parametric loss constants (Besiroglu et al. 2024 replication of Hoffmann et al. 2022).

    At L* = 2.00, the D_inf = 0 compute-optimal ratio is D*/N* = 20.21:1
    (N* = 10.59B parameters, D* = 214.11B tokens).
    """

    E: float = 1.6934
    A: float = 482.01
    B: float = 2085.43
    alpha: float = 0.3478
    beta: float = 0.3658
    c_train_coeff: float = 6.0  # 6 N D FLOPs for training (forward + backward)
    c_inf_coeff: float = 2.0    # 2 N D_inf FLOPs for dense inference (forward only)


@dataclass(frozen=True)
class PolicyResult:
    """Evaluated model/data configuration on an iso-loss contour at serving volume D_inf."""

    policy: str
    L_target: float
    D_inf: float
    N: float
    D: float
    ratio_D_over_N: float
    loss_achieved: float
    C_train: float
    C_inf: float
    C_tot: float
    kkt_residual: float


DEFAULT_PARAMS = ScalingLawParams()
DEFAULT_L_TARGET = 2.00
SERVING_DEMANDS = [0.0, 1e10, 1e11, 1e12, 1e13, 1e14]


def loss(N: float, D: float, params: ScalingLawParams = DEFAULT_PARAMS) -> float:
    """Evaluate parametric loss L(N, D) = E + A / N^alpha + B / D^beta."""
    if N <= 0.0 or D <= 0.0:
        raise ValueError("N and D must be strictly positive.")
    return params.E + params.A * (N ** (-params.alpha)) + params.B * (D ** (-params.beta))


def n_min_for_loss(L_target: float, params: ScalingLawParams = DEFAULT_PARAMS) -> float:
    """Theoretical minimum parameter count N_min(L*) = (A / (L* - E))^(1/alpha) as D -> infinity."""
    dL = L_target - params.E
    if dL <= 0.0:
        raise ValueError(f"L_target ({L_target}) must exceed irreducible loss E ({params.E}).")
    return float((params.A / dL) ** (1.0 / params.alpha))


def d_for_loss(N: float, L_target: float, params: ScalingLawParams = DEFAULT_PARAMS) -> float:
    """Exact training tokens D(N) required to achieve L(N, D) = L* for given N > N_min(L*)."""
    dL = L_target - params.E
    rem = dL - params.A * (N ** (-params.alpha))
    if rem <= 0.0:
        raise ValueError(f"N={N:.4e} is at or below N_min={n_min_for_loss(L_target, params):.4e}.")
    return float((params.B / rem) ** (1.0 / params.beta))


def lifecycle_compute(
    N: float, D: float, D_inf: float, params: ScalingLawParams = DEFAULT_PARAMS
) -> Tuple[float, float, float]:
    """Return (C_train, C_inf, C_tot) in FLOPs."""
    c_train = params.c_train_coeff * N * D
    c_inf = params.c_inf_coeff * N * D_inf
    return c_train, c_inf, c_train + c_inf


def breakeven_serving_volume(
    N1: float, D1: float, N2: float, D2: float, params: ScalingLawParams = DEFAULT_PARAMS
) -> float:
    """Exact serving volume D_inf* where smaller overtrained model (N2, D2) breaks even with (N1, D1).

    For N2 < N1 and N2*D2 > N1*D1:
        D_inf* = (c_train / c_inf) * (N2*D2 - N1*D1) / (N1 - N2)
               = 3 * (N2*D2 - N1*D1) / (N1 - N2)  (for 6ND + 2ND_inf).
    """
    if N2 >= N1:
        raise ValueError("Require N2 < N1 for overtraining break-even.")
    ratio = params.c_train_coeff / params.c_inf_coeff
    return float(ratio * (N2 * D2 - N1 * D1) / (N1 - N2))


def kkt_residual(
    N: float, L_target: float, D_inf: float, params: ScalingLawParams = DEFAULT_PARAMS
) -> float:
    """First-order KKT optimality residual along the iso-loss contour:

        g(N) = (alpha / beta) * (A N^-alpha) / (B D(N)^-beta) - (1 + (c_inf / c_train) * D_inf / D(N))

    Because (A N^-alpha)/(dL - A N^-alpha) is strictly decreasing in N and D(N) is strictly
    decreasing in N, g(N) is strictly decreasing on (N_min, inf) with a unique root N*(D_inf).
    """
    D = d_for_loss(N, L_target, params)
    term_n = params.A * (N ** (-params.alpha))
    term_d = params.B * (D ** (-params.beta))
    lhs = (params.alpha / params.beta) * (term_n / term_d)
    rhs = 1.0 + (params.c_inf_coeff / params.c_train_coeff) * (D_inf / D)
    return float(lhs - rhs)


def _make_result(
    policy: str, L_target: float, D_inf: float, N: float, D: float, params: ScalingLawParams
) -> PolicyResult:
    c_train, c_inf, c_tot = lifecycle_compute(N, D, D_inf, params)
    return PolicyResult(
        policy=policy,
        L_target=L_target,
        D_inf=D_inf,
        N=N,
        D=D,
        ratio_D_over_N=D / N,
        loss_achieved=loss(N, D, params),
        C_train=c_train,
        C_inf=c_inf,
        C_tot=c_tot,
        kkt_residual=kkt_residual(N, L_target, D_inf, params),
    )


def solve_classic_chinchilla(
    L_target: float = DEFAULT_L_TARGET,
    D_inf: float = 0.0,
    params: ScalingLawParams = DEFAULT_PARAMS,
) -> PolicyResult:
    """Exact training-compute-optimal Chinchilla point (D_inf = 0 optimum), evaluated at D_inf."""
    dL = L_target - params.E
    N_c = float((params.A * (params.alpha + params.beta) / (params.beta * dL)) ** (1.0 / params.alpha))
    D_c = float((params.B * (params.alpha + params.beta) / (params.alpha * dL)) ** (1.0 / params.beta))
    return _make_result("Classic Chinchilla (20:1)", L_target, D_inf, N_c, D_c, params)


def solve_infaware_chinchilla(
    L_target: float = DEFAULT_L_TARGET,
    D_inf: float = 0.0,
    params: ScalingLawParams = DEFAULT_PARAMS,
) -> PolicyResult:
    """Exact global minimizer of C_tot(N; D_inf) = 6 N D(N) + 2 N D_inf on L(N, D) = L*."""
    if D_inf < 0.0:
        raise ValueError("D_inf must be non-negative.")
    chin = solve_classic_chinchilla(L_target, D_inf, params)
    if D_inf == 0.0:
        return _make_result("InfAware-Chinchilla", L_target, 0.0, chin.N, chin.D, params)

    n_min = n_min_for_loss(L_target, params)
    # Parameterize N = n_min * (1 + exp(u)) to resolve arbitrarily tight proximity to N_min without underflow.
    u_hi = float(np.log(chin.N / n_min - 1.0))
    u_lo = u_hi - 2.0
    while True:
        n_lo = n_min * (1.0 + np.exp(u_lo))
        if kkt_residual(n_lo, L_target, D_inf, params) > 0.0:
            break
        u_lo -= 4.0
        if u_lo < -35.0:
            raise RuntimeError("Failed to bracket KKT root above N_min.")

    u_star = brentq(
        lambda u: kkt_residual(n_min * (1.0 + np.exp(u)), L_target, D_inf, params),
        u_lo,
        u_hi,
        xtol=1e-14,
        rtol=1e-14,
        maxiter=200,
    )
    n_star = float(n_min * (1.0 + np.exp(u_star)))
    d_star = d_for_loss(n_star, L_target, params)
    return _make_result("InfAware-Chinchilla", L_target, D_inf, n_star, d_star, params)


def solve_fixed_ratio(
    L_target: float = DEFAULT_L_TARGET,
    D_inf: float = 0.0,
    ratio: float = 100.0,
    params: ScalingLawParams = DEFAULT_PARAMS,
    policy_name: str | None = None,
) -> PolicyResult:
    """Solve L(N, ratio * N) = L* for a fixed overtraining ratio D/N = ratio."""
    if ratio <= 0.0:
        raise ValueError("ratio must be strictly positive.")
    n_min = n_min_for_loss(L_target, params)
    n_lo = n_min * (1.0 + 1e-12)
    n_hi = n_min * 10.0
    while loss(n_hi, ratio * n_hi, params) > L_target:
        n_hi *= 2.0

    n_sol = float(
        brentq(
            lambda n: loss(n, ratio * n, params) - L_target,
            n_lo,
            n_hi,
            xtol=1e-14,
            rtol=1e-14,
            maxiter=200,
        )
    )
    d_sol = ratio * n_sol
    label = policy_name if policy_name is not None else f"Fixed {int(ratio)}:1 Overtrain"
    return _make_result(label, L_target, D_inf, n_sol, d_sol, params)


def solve_naive_smallest(
    L_target: float = DEFAULT_L_TARGET,
    D_inf: float = 0.0,
    margin: float = 0.05,
    params: ScalingLawParams = DEFAULT_PARAMS,
) -> PolicyResult:
    """Naive smallest-model heuristic: N = (1 + margin) * N_min(L*) on the iso-loss contour."""
    n_min = n_min_for_loss(L_target, params)
    n_val = n_min * (1.0 + margin)
    d_val = d_for_loss(n_val, L_target, params)
    return _make_result(f"Naive Smallest (+{int(margin * 100)}% N_min)", L_target, D_inf, n_val, d_val, params)


def cross_check_direct_minimizer(
    L_target: float, D_inf: float, params: ScalingLawParams = DEFAULT_PARAMS
) -> Tuple[float, float]:
    """Independent verification via direct bounded scalar minimization of log(C_tot) in u = log(N/N_min - 1)."""
    n_min = n_min_for_loss(L_target, params)
    chin = solve_classic_chinchilla(L_target, D_inf, params)
    u_hi = float(np.log(chin.N / n_min - 1.0)) + 0.5
    res = minimize_scalar(
        lambda u: np.log(
            lifecycle_compute(
                n_min * (1.0 + np.exp(u)),
                d_for_loss(n_min * (1.0 + np.exp(u)), L_target, params),
                D_inf,
                params,
            )[2]
        ),
        bounds=(-15.0, u_hi),
        method="bounded",
        options={"xatol": 1e-12},
    )
    n_opt = float(n_min * (1.0 + np.exp(res.x)))
    d_opt = d_for_loss(n_opt, L_target, params)
    return n_opt, lifecycle_compute(n_opt, d_opt, D_inf, params)[2]


def run_benchmark_sweep(
    L_target: float = DEFAULT_L_TARGET,
    demands: List[float] | None = None,
    params: ScalingLawParams = DEFAULT_PARAMS,
) -> List[Dict[str, PolicyResult]]:
    """Run all four policies across serving demands D_inf."""
    if demands is None:
        demands = list(SERVING_DEMANDS)
    rows: List[Dict[str, PolicyResult]] = []
    for d_inf in demands:
        rows.append(
            {
                "infaware": solve_infaware_chinchilla(L_target, d_inf, params),
                "chinchilla": solve_classic_chinchilla(L_target, d_inf, params),
                "fixed100": solve_fixed_ratio(L_target, d_inf, 100.0, params),
                "smallest": solve_naive_smallest(L_target, d_inf, 0.05, params),
            }
        )
    return rows


def run_graveyard_experiments(
    L_target: float = DEFAULT_L_TARGET, params: ScalingLawParams = DEFAULT_PARAMS
) -> Dict[str, Dict[str, float]]:
    """Quantify failure modes of four rejected naive designs for graveyard.md."""
    chin_0 = solve_classic_chinchilla(L_target, 0.0, params)
    fixed100_0 = solve_fixed_ratio(L_target, 0.0, 100.0, params)
    d_be_100 = breakeven_serving_volume(chin_0.N, chin_0.D, fixed100_0.N, fixed100_0.D, params)

    # 1. Naive Smallest-Model (+5% above N_min)
    sm_1e10 = solve_naive_smallest(L_target, 1e10, 0.05, params)
    opt_1e10 = solve_infaware_chinchilla(L_target, 1e10, params)
    sm_1e12 = solve_naive_smallest(L_target, 1e12, 0.05, params)
    opt_1e12 = solve_infaware_chinchilla(L_target, 1e12, params)
    sm_1e14 = solve_naive_smallest(L_target, 1e14, 0.05, params)
    opt_1e14 = solve_infaware_chinchilla(L_target, 1e14, params)

    # 2. Fixed 100:1 Overtrain
    f100_1e10 = solve_fixed_ratio(L_target, 1e10, 100.0, params)
    f100_1e11 = solve_fixed_ratio(L_target, 1e11, 100.0, params)
    opt_1e11 = solve_infaware_chinchilla(L_target, 1e11, params)
    f100_1e14 = solve_fixed_ratio(L_target, 1e14, 100.0, params)

    # 3. Linear-Ratio Heuristic: D/N = r_chin + D_inf / (3 * N_chin)
    lin_ratio_1e14 = chin_0.ratio_D_over_N + 1e14 / (3.0 * chin_0.N)
    lin_1e14 = solve_fixed_ratio(L_target, 1e14, lin_ratio_1e14, params, "Linear-Ratio")
    lin_ratio_1e13 = chin_0.ratio_D_over_N + 1e13 / (3.0 * chin_0.N)
    lin_1e13 = solve_fixed_ratio(L_target, 1e13, lin_ratio_1e13, params, "Linear-Ratio")
    opt_1e13 = solve_infaware_chinchilla(L_target, 1e13, params)

    # 4. Mispriced 1:1 Inference-to-Training FLOP Heuristic (assumes C_inf = 6 N D_inf instead of 2 N D_inf)
    mispriced_params = ScalingLawParams(
        E=params.E, A=params.A, B=params.B, alpha=params.alpha, beta=params.beta,
        c_train_coeff=6.0, c_inf_coeff=6.0,
    )
    misp_1e12_design = solve_infaware_chinchilla(L_target, 1e12, mispriced_params)
    _, _, misp_1e12_true_c = lifecycle_compute(misp_1e12_design.N, misp_1e12_design.D, 1e12, params)
    misp_1e13_design = solve_infaware_chinchilla(L_target, 1e13, mispriced_params)
    _, _, misp_1e13_true_c = lifecycle_compute(misp_1e13_design.N, misp_1e13_design.D, 1e13, params)

    return {
        "naive_smallest_model": {
            "N_B": sm_1e10.N / 1e9,
            "D_T": sm_1e10.D / 1e12,
            "ratio": sm_1e10.ratio_D_over_N,
            "overhead_vs_opt_at_1e10_x": sm_1e10.C_tot / opt_1e10.C_tot,
            "overhead_vs_opt_at_1e12_x": sm_1e12.C_tot / opt_1e12.C_tot,
            "overhead_vs_opt_at_1e14_x": sm_1e14.C_tot / opt_1e14.C_tot,
        },
        "fixed_100_overtrain": {
            "breakeven_D_inf": d_be_100,
            "overhead_vs_opt_at_1e10_pct": (f100_1e10.C_tot / opt_1e10.C_tot - 1.0) * 100.0,
            "overhead_vs_opt_at_1e11_pct": (f100_1e11.C_tot / opt_1e11.C_tot - 1.0) * 100.0,
            "overhead_vs_opt_at_1e14_pct": (f100_1e14.C_tot / opt_1e14.C_tot - 1.0) * 100.0,
        },
        "linear_ratio_extrapolation": {
            "ratio_at_1e13": lin_ratio_1e13,
            "overhead_vs_opt_at_1e13_pct": (lin_1e13.C_tot / opt_1e13.C_tot - 1.0) * 100.0,
            "ratio_at_1e14": lin_ratio_1e14,
            "overhead_vs_opt_at_1e14_pct": (lin_1e14.C_tot / opt_1e14.C_tot - 1.0) * 100.0,
        },
        "mispriced_1to1_flops": {
            "design_ratio_at_1e12": misp_1e12_design.ratio_D_over_N,
            "true_opt_ratio_at_1e12": opt_1e12.ratio_D_over_N,
            "overhead_vs_opt_at_1e12_pct": (misp_1e12_true_c / opt_1e12.C_tot - 1.0) * 100.0,
            "overhead_vs_opt_at_1e13_pct": (misp_1e13_true_c / opt_1e13.C_tot - 1.0) * 100.0,
        },
    }


def main() -> None:
    params = DEFAULT_PARAMS
    L_star = DEFAULT_L_TARGET
    n_min = n_min_for_loss(L_star, params)
    chin0 = solve_classic_chinchilla(L_star, 0.0, params)
    f100_0 = solve_fixed_ratio(L_star, 0.0, 100.0, params)
    d_be_100 = breakeven_serving_volume(chin0.N, chin0.D, f100_0.N, f100_0.D, params)

    print(f"=== InfAware-Chinchilla Benchmark (L* = {L_star:.2f}, N_min = {n_min/1e9:.3f}B) ===")
    print(f"Classic Chinchilla (D_inf=0): N={chin0.N/1e9:.3f}B, D={chin0.D/1e9:.2f}B, D/N={chin0.ratio_D_over_N:.2f}:1")
    print(f"Fixed 100:1 vs Classic Chinchilla break-even D_inf* = {d_be_100:.3e} tokens ({d_be_100/1e12:.3f}T)\n")

    header = (
        f"{'D_inf':>9} | {'InfAware N*':>11} | {'D*/N*':>9} | {'InfAware C_tot':>14} | "
        f"{'vs Chin':>8} | {'vs 100:1':>8} | {'vs Small':>9} | {'|KKT|':>9}"
    )
    print(header)
    print("-" * len(header))

    rows = run_benchmark_sweep(L_star, SERVING_DEMANDS, params)
    for r in rows:
        opt = r["infaware"]
        ch = r["chinchilla"]
        f100 = r["fixed100"]
        sm = r["smallest"]
        sav_ch = (1.0 - opt.C_tot / ch.C_tot) * 100.0
        sav_100 = (1.0 - opt.C_tot / f100.C_tot) * 100.0
        sav_sm = (1.0 - opt.C_tot / sm.C_tot) * 100.0
        d_str = "0" if opt.D_inf == 0 else f"{opt.D_inf:.0e}"
        print(
            f"{d_str:>9} | {opt.N/1e9:9.3f}B | {opt.ratio_D_over_N:7.1f}:1 | "
            f"{opt.C_tot:14.4e} | {sav_ch:7.2f}% | {sav_100:7.2f}% | {sav_sm:8.2f}% | {abs(opt.kkt_residual):9.2e}"
        )

    print("\n=== Sensitivity Across Target Losses (at D_inf = 1e14 tokens = 100T) ===")
    for lt in [2.10, 2.00, 1.90]:
        opt = solve_infaware_chinchilla(lt, 1e14, params)
        ch = solve_classic_chinchilla(lt, 1e14, params)
        sav = (1.0 - opt.C_tot / ch.C_tot) * 100.0
        print(
            f"L*={lt:.2f}: Chin N={ch.N/1e9:.2f}B ({ch.ratio_D_over_N:.1f}:1) -> "
            f"InfAware N*={opt.N/1e9:.2f}B ({opt.ratio_D_over_N:.1f}:1), savings={sav:.2f}%"
        )

    print("\n=== Graveyard Failure Metrics ===")
    gy = run_graveyard_experiments(L_star, params)
    for k, v in gy.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
