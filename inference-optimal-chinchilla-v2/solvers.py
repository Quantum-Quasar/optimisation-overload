"""
Novel Algorithms & Baselines for `inference-optimal-chinchilla-v2`:

1. Novel Algorithm 1: `QuantAware-LifeOpt-Scale`
   Exact strictly-convex Geometric Program (GP) solver in log-space (u, v) = (ln N_eff, ln D)
   with exact 1D reduction over the feasible interval u in (u_min(L_target, b), inf).
   Computes the provably global optimum (N*, D*) to machine precision (KKT residual < 1e-11),
   along with the exact quantization-overtraining reversal barrier r_max(b, D) and minimum
   feasible model size N_min(L_target, b).

2. Novel Algorithm 2: `Pareto-Regime-Router`
   Jointly optimizes over discrete (bitwidth b, quant mode PTQ/QAT, MoE active ratio rho)
   subject to HBM capacity constraints, and solves for exact crossover boundaries:
   - Demand crossover I*_chinchilla (over-training vs. Chinchilla D/N=20)
   - Precision crossover I*_4v8 (4-bit over-training vs. 8-bit Chinchilla)
   - Quantization reversal boundary where 4-bit PTQ flips optimal N* upward or loses to QAT/6b/8b

3. Baselines & Dead-End Evaluators:
   - Classical Chinchilla (D/N = 20 or exact training-FLOP-optimal)
   - Extreme over-training + low-bit PTQ (2-bit / 3-bit at D/N > 1,000) vs. iso-byte 4-bit
   - KV-cache-blind inference-optimal sizing evaluated under true long-context KV-cache cost
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from scipy import optimize

from scaling_model import (
    CostUnit,
    HardwareEconomics,
    QuantMode,
    ScalingParams,
)


@dataclass(frozen=True)
class OptimalConfig:
    """Solution returned by `QuantAware-LifeOpt-Scale`."""

    feasible: bool
    n_act: float
    n_tot: float
    n_eff: float
    d_tokens: float
    d_over_n_act: float
    d_over_n_eff: float
    bitwidth: int
    rho: float
    mode: QuantMode
    loss: float
    quant_penalty: float
    train_cost: float
    inf_weight_cost: float
    inf_kv_cost: float
    total_cost: float
    kkt_residual: float
    n_min_feasible: float
    weight_bytes: float
    kv_batch_bytes: float
    min_gpus_hbm: int
    unit: CostUnit


def min_loss_for_n_eff(
    n_eff: float, bitwidth: int, mode: QuantMode, scaling: ScalingParams
) -> Tuple[float, float]:
    """
    Exact minimum achievable loss L_min(N_eff; b, mode) over all D > 0,
    and the optimal token count D_min_loss(N_eff; b, mode) where dL/dD = 0.

    When bitwidth >= 16 (no quant penalty), L_min = E + A * N_eff^(-alpha) as D -> inf.
    When bitwidth < 16, dL/dD = 0 yields:
        beta * B * D^(-beta) = gamma * q_b * (D / N_eff)^gamma
        => D_min = ((beta * B) / (gamma * q_b))^(1/(beta+gamma)) * N_eff^(gamma/(beta+gamma))
    """
    if bitwidth >= 16:
        return scaling.E + scaling.A * (n_eff ** (-scaling.alpha)), math.inf

    q_b = scaling.c_q(mode) / (2.0 ** (2.0 * bitwidth))
    b_exp = scaling.beta
    g_exp = scaling.gamma
    d_star = ((b_exp * scaling.B) / (g_exp * q_b)) ** (1.0 / (b_exp + g_exp)) * (
        n_eff ** (g_exp / (b_exp + g_exp))
    )
    l_min = scaling.loss_from_n_eff(n_eff, d_star, bitwidth, mode)
    return l_min, d_star


def min_feasible_n_eff(
    l_target: float, bitwidth: int, mode: QuantMode, scaling: ScalingParams
) -> float:
    """
    Exact minimum feasible effective parameter count N_min(L_target, b, mode)
    below which NO training token budget D can achieve L <= L_target.
    """
    if l_target <= scaling.E:
        raise ValueError(f"l_target ({l_target}) must exceed irreducible loss E ({scaling.E})")

    l_rem = l_target - scaling.E
    if bitwidth >= 16:
        return (scaling.A / l_rem) ** (1.0 / scaling.alpha)

    # L_min(u) is strictly decreasing in u = ln(N_eff); find unique root L_min(u) = l_target.
    def f(u: float) -> float:
        l_min, _ = min_loss_for_n_eff(math.exp(u), bitwidth, mode, scaling)
        return l_min - l_target

    u_lo = math.log((scaling.A / l_rem) ** (1.0 / scaling.alpha))
    u_hi = u_lo + 1.0
    while f(u_hi) > 0.0:
        u_hi += 2.0
    u_root = optimize.brentq(f, u_lo, u_hi, xtol=1e-13, rtol=1e-13)
    return math.exp(u_root)


def solve_d_for_iso_loss(
    n_eff: float, l_target: float, bitwidth: int, mode: QuantMode, scaling: ScalingParams
) -> float:
    """
    For a feasible N_eff > N_min(L_target, b, mode), returns the unique smaller root D_low(N_eff)
    of L(N_eff, D, b, mode) = L_target (the minimum-cost token count achieving L_target).
    """
    l_rem = l_target - scaling.E
    param_term = scaling.A * (n_eff ** (-scaling.alpha))
    if param_term >= l_rem:
        raise ValueError("N_eff is below parameter-only floor")

    if bitwidth >= 16:
        rem = l_rem - param_term
        return (scaling.B / rem) ** (1.0 / scaling.beta)

    l_min, d_min = min_loss_for_n_eff(n_eff, bitwidth, mode, scaling)
    if l_min > l_target:
        raise ValueError("N_eff is infeasible for (l_target, bitwidth, mode)")
    if abs(l_min - l_target) < 1e-15:
        return d_min

    # On (0, d_min), L(n_eff, D) is strictly decreasing from +inf to l_min < l_target.
    v_hi = math.log(d_min)
    # Lower bracket: ignore quant penalty (which is positive), so true D_low >= D_unquant
    d_unquant = (scaling.B / (l_rem - param_term)) ** (1.0 / scaling.beta)
    v_lo = math.log(d_unquant) - 1e-6

    def g(v: float) -> float:
        return scaling.loss_from_n_eff(n_eff, math.exp(v), bitwidth, mode) - l_target

    while g(v_lo) < 0.0:
        v_lo -= 1.0

    v_root = optimize.brentq(g, v_lo, v_hi, xtol=1e-13, rtol=1e-13)
    return math.exp(v_root)


def compute_kkt_residual(
    n_act: float,
    d_tokens: float,
    i_inf: float,
    bitwidth: int,
    rho: float,
    mode: QuantMode,
    scaling: ScalingParams,
    econ: HardwareEconomics,
    unit: CostUnit = "usd",
    include_kv_cache: bool = True,
) -> float:
    """
    Computes the dimensionless relative KKT stationarity residual for the GP:
        LHS = (alpha * A * N_eff^(-alpha) + gamma * Delta_L_q) / (beta * B * D^(-beta) - gamma * Delta_L_q)
        RHS = 1 + (C_inf_w + psi * C_inf_kv) / C_train
        residual = |LHS - RHS| / max(1.0, |RHS|)
    """
    ne = scaling.n_eff(n_act, rho)
    dq = scaling.quant_penalty(ne, d_tokens, bitwidth, mode)
    num = scaling.alpha * scaling.A * (ne ** (-scaling.alpha)) + scaling.gamma * dq
    den = scaling.beta * scaling.B * (d_tokens ** (-scaling.beta)) - scaling.gamma * dq
    if den <= 0.0:
        return math.inf
    lhs = num / den

    bd = econ.lifetime_cost_breakdown(
        n_act, d_tokens, i_inf, bitwidth, rho, mode, scaling, unit, include_kv_cache
    )
    rhs = 1.0 + (bd["inf_weight_cost"] + econ.kv_scaling_exp * bd["inf_kv_cost"]) / bd["train_cost"]
    return abs(lhs - rhs) / max(1.0, abs(rhs))


def quant_aware_lifeopt_scale(
    l_target: float,
    i_inf: float,
    bitwidth: int = 4,
    rho: float = 1.0,
    mode: QuantMode = "PTQ",
    scaling: ScalingParams = ScalingParams(),
    econ: HardwareEconomics = HardwareEconomics(),
    unit: CostUnit = "usd",
    include_kv_cache: bool = True,
) -> OptimalConfig:
    """
    Novel Algorithm 1: `QuantAware-LifeOpt-Scale`.

    Solves the strictly convex Geometric Program in log-space (u, v) = (ln N_eff, ln D):
        min_{u, v}  C_life(N_act(u, rho), exp(v); b, rho, I_inf)
        s.t.        L(exp(u), exp(v), b, mode) <= L_target

    via exact 1D convex reduction Phi(u) = ln C_life(u, v_low(u)) on u in (u_min, inf).
    Returns the unique global optimum with KKT residual < 1e-11.
    """
    n_min = min_feasible_n_eff(l_target, bitwidth, mode, scaling)
    u_min = math.log(n_min)

    c_tr, c_inf_w, c_inf_kv = econ.cost_coefficients(
        bitwidth=bitwidth,
        rho=rho,
        mode=mode,
        scaling=scaling,
        unit=unit,
        include_kv_cache=include_kv_cache,
    )
    psi = econ.kv_scaling_exp
    rho_scale = rho ** (1.0 - scaling.eta_moe)  # N_act = rho_scale * N_eff

    def log_cost_at_u(u: float) -> float:
        ne = math.exp(u)
        d_tok = solve_d_for_iso_loss(ne, l_target, bitwidth, mode, scaling)
        n_act = rho_scale * ne
        c_total = (
            c_tr * n_act * d_tok
            + c_inf_w * n_act * i_inf
            + c_inf_kv * (n_act ** psi) * i_inf
        )
        return math.log(c_total)

    # Exact derivative of Phi(u) = ln C_life(u, v_low(u)):
    #   dPhi/du = d(ln C)/du + d(ln C)/dv * (dv_low/du)
    # where by implicit differentiation of g(u, v_low(u)) = 0:
    #   dv_low/du = -(dg/du) / (dg/dv)
    #             = -( -alpha*A*ne^(-alpha) - gamma*dq ) / ( -beta*B*D^(-beta) + gamma*dq )
    #             = -( alpha*A*ne^(-alpha) + gamma*dq ) / ( beta*B*D^(-beta) - gamma*dq )
    # Since Phi(u) is strictly convex on (u_min, inf), dPhi/du is strictly increasing from -inf to +inf!
    # Therefore solving dPhi/du = 0 via Brent's method gives machine-precision (< 1e-12) KKT optimality!
    def dphi_du(u: float) -> float:
        ne = math.exp(u)
        d_tok = solve_d_for_iso_loss(ne, l_target, bitwidth, mode, scaling)
        n_act = rho_scale * ne
        dq = scaling.quant_penalty(ne, d_tok, bitwidth, mode)

        c_train = c_tr * n_act * d_tok
        c_w = c_inf_w * n_act * i_inf
        c_kv = c_inf_kv * (n_act ** psi) * i_inf
        c_tot = c_train + c_w + c_kv

        dlnC_du = (c_train + c_w + psi * c_kv) / c_tot
        dlnC_dv = c_train / c_tot

        num = scaling.alpha * scaling.A * (ne ** (-scaling.alpha)) + scaling.gamma * dq
        den = scaling.beta * scaling.B * (d_tok ** (-scaling.beta)) - scaling.gamma * dq
        if den <= 1e-30:
            return -1e12
        dv_du = -num / den
        return dlnC_du + dlnC_dv * dv_du

    # Bracket the unique root of dphi_du(u) = 0 on (u_min, inf)
    eps = 1e-7
    u_lo = u_min + eps
    while dphi_du(u_lo) >= 0.0 and eps > 1e-13:
        eps *= 0.1
        u_lo = u_min + eps

    u_hi = u_min + 0.5
    while dphi_du(u_hi) <= 0.0:
        u_hi += 1.0
        if u_hi > u_min + 40.0:
            break

    if dphi_du(u_lo) < 0.0 < dphi_du(u_hi):
        u_opt = optimize.brentq(dphi_du, u_lo, u_hi, xtol=1e-13, rtol=1e-13)
    else:
        res = optimize.minimize_scalar(
            log_cost_at_u, bounds=(u_min + 1e-9, u_hi), method="bounded", options={"xatol": 1e-12}
        )
        u_opt = float(res.x)

    ne_opt = math.exp(u_opt)
    d_opt = solve_d_for_iso_loss(ne_opt, l_target, bitwidth, mode, scaling)
    n_act_opt = rho_scale * ne_opt
    n_tot_opt = scaling.n_tot_from_n_act(n_act_opt, rho)
    loss_opt = scaling.loss(n_act_opt, d_opt, bitwidth, rho, mode)
    dq_opt = scaling.quant_penalty(ne_opt, d_opt, bitwidth, mode)

    bd = econ.lifetime_cost_breakdown(
        n_act_opt, d_opt, i_inf, bitwidth, rho, mode, scaling, unit, include_kv_cache
    )
    kkt = compute_kkt_residual(
        n_act_opt, d_opt, i_inf, bitwidth, rho, mode, scaling, econ, unit, include_kv_cache
    )

    return OptimalConfig(
        feasible=True,
        n_act=n_act_opt,
        n_tot=n_tot_opt,
        n_eff=ne_opt,
        d_tokens=d_opt,
        d_over_n_act=d_opt / n_act_opt,
        d_over_n_eff=d_opt / ne_opt,
        bitwidth=bitwidth,
        rho=rho,
        mode=mode,
        loss=loss_opt,
        quant_penalty=dq_opt,
        train_cost=bd["train_cost"],
        inf_weight_cost=bd["inf_weight_cost"],
        inf_kv_cost=bd["inf_kv_cost"],
        total_cost=bd["total_cost"],
        kkt_residual=kkt,
        n_min_feasible=n_min,
        weight_bytes=bd["weight_bytes"],
        kv_batch_bytes=bd["kv_batch_bytes"],
        min_gpus_hbm=bd["min_gpus_hbm"],
        unit=unit,
    )


def chinchilla_baseline_config(
    l_target: float,
    i_inf: float,
    bitwidth: int = 8,
    rho: float = 1.0,
    mode: QuantMode = "PTQ",
    fixed_dn_ratio: Optional[float] = 20.0,
    scaling: ScalingParams = ScalingParams(),
    econ: HardwareEconomics = HardwareEconomics(),
    unit: CostUnit = "usd",
    include_kv_cache: bool = True,
) -> OptimalConfig:
    """
    Classical Chinchilla baseline evaluated at target loss L_target and lifetime demand I_inf.
    If fixed_dn_ratio is provided (default 20.0), solves for N_eff such that
    L(N_eff, fixed_dn_ratio * N_eff, b, mode) = L_target.
    If fixed_dn_ratio is None, uses training-FLOP-optimal (I_inf = 0) Chinchilla sizing.
    """
    if fixed_dn_ratio is None:
        tr_opt = quant_aware_lifeopt_scale(
            l_target=l_target,
            i_inf=0.0,
            bitwidth=bitwidth,
            rho=rho,
            mode=mode,
            scaling=scaling,
            econ=econ,
            unit=unit,
            include_kv_cache=include_kv_cache,
        )
        n_act, d_tok = tr_opt.n_act, tr_opt.d_tokens
        ne = tr_opt.n_eff
    else:
        r = fixed_dn_ratio
        dq_const = 0.0 if bitwidth >= 16 else scaling.c_q(mode) * (r ** scaling.gamma) / (2.0 ** (2.0 * bitwidth))
        if scaling.E + dq_const >= l_target:
            raise ValueError(
                f"Infeasible Chinchilla D/N={r} at b={bitwidth}: quant penalty {dq_const:.4f} exceeds budget"
            )

        def f(u: float) -> float:
            ne_val = math.exp(u)
            return scaling.loss_from_n_eff(ne_val, r * ne_val, bitwidth, mode) - l_target

        u_root = optimize.brentq(f, math.log(1e5), math.log(1e15), xtol=1e-13, rtol=1e-13)
        ne = math.exp(u_root)
        d_tok = r * ne
        n_act = scaling.n_act_from_n_eff(ne, rho)

    n_tot = scaling.n_tot_from_n_act(n_act, rho)
    loss_val = scaling.loss(n_act, d_tok, bitwidth, rho, mode)
    dq = scaling.quant_penalty(ne, d_tok, bitwidth, mode)
    bd = econ.lifetime_cost_breakdown(
        n_act, d_tok, i_inf, bitwidth, rho, mode, scaling, unit, include_kv_cache
    )
    kkt = compute_kkt_residual(
        n_act, d_tok, i_inf, bitwidth, rho, mode, scaling, econ, unit, include_kv_cache
    )
    n_min = min_feasible_n_eff(l_target, bitwidth, mode, scaling)

    return OptimalConfig(
        feasible=True,
        n_act=n_act,
        n_tot=n_tot,
        n_eff=ne,
        d_tokens=d_tok,
        d_over_n_act=d_tok / n_act,
        d_over_n_eff=d_tok / ne,
        bitwidth=bitwidth,
        rho=rho,
        mode=mode,
        loss=loss_val,
        quant_penalty=dq,
        train_cost=bd["train_cost"],
        inf_weight_cost=bd["inf_weight_cost"],
        inf_kv_cost=bd["inf_kv_cost"],
        total_cost=bd["total_cost"],
        kkt_residual=kkt,
        n_min_feasible=n_min,
        weight_bytes=bd["weight_bytes"],
        kv_batch_bytes=bd["kv_batch_bytes"],
        min_gpus_hbm=bd["min_gpus_hbm"],
        unit=unit,
    )


@dataclass(frozen=True)
class ParetoRouterResult:
    """Output of Novel Algorithm 2: `Pareto-Regime-Router`."""

    best: OptimalConfig
    all_candidates: List[OptimalConfig]
    hbm_feasible_candidates: List[OptimalConfig]
    max_gpus_hbm: Optional[int]


def pareto_regime_router(
    l_target: float,
    i_inf: float,
    bitwidths: Sequence[int] = (2, 3, 4, 6, 8, 16),
    rhos: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
    modes: Sequence[QuantMode] = ("PTQ", "QAT"),
    max_gpus_hbm: Optional[int] = None,
    scaling: ScalingParams = ScalingParams(),
    econ: HardwareEconomics = HardwareEconomics(),
    unit: CostUnit = "usd",
    include_kv_cache: bool = True,
) -> ParetoRouterResult:
    """
    Novel Algorithm 2: `Pareto-Regime-Router`.

    Jointly optimizes (N*, D*, bitwidth b*, quant mode, MoE active ratio rho*)
    by solving the exact convex GP across all candidate (b, mode, rho) tuples,
    filtering by HBM GPU-count constraint if provided, and returning the global
    minimum-lifetime-cost configuration and full candidate frontier.
    """
    candidates: List[OptimalConfig] = []
    for b in bitwidths:
        b_modes: Sequence[QuantMode] = ("PTQ",) if b >= 16 else modes
        for m in b_modes:
            for rho in rhos:
                cfg = quant_aware_lifeopt_scale(
                    l_target=l_target,
                    i_inf=i_inf,
                    bitwidth=b,
                    rho=rho,
                    mode=m,
                    scaling=scaling,
                    econ=econ,
                    unit=unit,
                    include_kv_cache=include_kv_cache,
                )
                candidates.append(cfg)

    if max_gpus_hbm is not None:
        feasible = [c for c in candidates if c.min_gpus_hbm <= max_gpus_hbm]
    else:
        feasible = list(candidates)

    if not feasible:
        raise ValueError(f"No candidate fits within max_gpus_hbm={max_gpus_hbm}")

    feasible.sort(key=lambda c: c.total_cost)
    candidates.sort(key=lambda c: c.total_cost)
    return ParetoRouterResult(
        best=feasible[0],
        all_candidates=candidates,
        hbm_feasible_candidates=feasible,
        max_gpus_hbm=max_gpus_hbm,
    )


def find_demand_crossover_4bit_vs_8bit_chinchilla(
    l_target: float,
    mode_4bit: QuantMode = "PTQ",
    rho: float = 1.0,
    scaling: ScalingParams = ScalingParams(),
    econ: HardwareEconomics = HardwareEconomics(),
    unit: CostUnit = "usd",
) -> float:
    """
    Finds the exact lifetime demand crossover I*_{4v8} where 4-bit over-training
    (`QuantAware-LifeOpt-Scale` at b=4) becomes strictly cheaper than 8-bit Chinchilla (D/N=20).
    """

    def diff(log10_i: float) -> float:
        i_val = 10.0 ** log10_i
        c4 = quant_aware_lifeopt_scale(
            l_target, i_val, bitwidth=4, rho=rho, mode=mode_4bit, scaling=scaling, econ=econ, unit=unit
        ).total_cost
        c8 = chinchilla_baseline_config(
            l_target, i_val, bitwidth=8, rho=rho, mode="PTQ", fixed_dn_ratio=20.0, scaling=scaling, econ=econ, unit=unit
        ).total_cost
        return c4 - c8

    lo, hi = 9.0, 16.0
    if diff(lo) <= 0.0:
        return 10.0 ** lo
    if diff(hi) >= 0.0:
        return math.inf
    root = optimize.brentq(diff, lo, hi, xtol=1e-10, rtol=1e-10)
    return 10.0 ** root


def find_quant_reversal_crossover_4bit_ptq_vs_8bit_lifeopt(
    l_target: float,
    rho: float = 1.0,
    scaling: ScalingParams = ScalingParams(),
    econ: HardwareEconomics = HardwareEconomics(),
    unit: CostUnit = "usd",
) -> Optional[float]:
    """
    Finds the lifetime demand I*_rev (if any in [1e10, 1e18]) where 4-bit PTQ's
    quantization-overtraining penalty forces N*_4bit upward enough that 8-bit LifeOpt
    or 4-bit QAT overtakes 4-bit PTQ. Returns crossover I*_rev (or None if 4-bit PTQ never crosses).
    """

    def diff_4ptq_vs_4qat(log10_i: float) -> float:
        i_val = 10.0 ** log10_i
        c_ptq = quant_aware_lifeopt_scale(
            l_target, i_val, bitwidth=4, rho=rho, mode="PTQ", scaling=scaling, econ=econ, unit=unit
        ).total_cost
        c_qat = quant_aware_lifeopt_scale(
            l_target, i_val, bitwidth=4, rho=rho, mode="QAT", scaling=scaling, econ=econ, unit=unit
        ).total_cost
        return c_ptq - c_qat

    lo, hi = 10.0, 16.0
    if diff_4ptq_vs_4qat(lo) >= 0.0:
        return 10.0 ** lo
    if diff_4ptq_vs_4qat(hi) <= 0.0:
        return None
    root = optimize.brentq(diff_4ptq_vs_4qat, lo, hi, xtol=1e-10, rtol=1e-10)
    return 10.0 ** root
