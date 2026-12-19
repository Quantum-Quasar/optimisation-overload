"""Joint token-budget KKT water-filling allocator across text-bytes, audio-RVQ, and video-patches.

Solves the strictly concave maximization problem:
    max_{n_t, n_a, n_v}  sum_{m in {t,a,v}} w_m * log(1 + (n_m - l_m) / s_m)
    s.t.  n_t + n_a + n_v <= B
          l_m <= n_m <= u_m    for each modality m in {t, a, v}

By KKT conditions, the unique global optimum has exact closed-form water-filling:
    n_m*(lambda) = clip(l_m + w_m / lambda - s_m, l_m, u_m)
with dual multiplier lambda > 0 found by exact bisection on sum_m n_m*(lambda) = B.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ModalityConstraint:
    name: str
    weight: float  # Utility weight w_m > 0
    scale: float  # Diminishing-returns scale s_m > 0
    lower: int  # Modality fidelity floor l_m >= 0
    upper: int  # Natural/raw ceiling u_m >= l_m


@dataclass(frozen=True)
class KKTAllocation:
    allocations: Dict[str, int]
    dual_lambda: float
    total_allocated: int
    budget: int
    feasible: bool
    kkt_residual: float
    total_utility: float


def _continuous_alloc(c: ModalityConstraint, lam: float) -> float:
    raw = c.lower + (c.weight / max(lam, 1e-12)) - c.scale
    return max(float(c.lower), min(float(c.upper), raw))


def utility_value(constraints: List[ModalityConstraint], alloc: Dict[str, int]) -> float:
    import math

    total = 0.0
    for c in constraints:
        n = float(alloc[c.name])
        total += c.weight * math.log(1.0 + max(0.0, n - c.lower) / max(c.scale, 1e-9))
    return total


def solve_kkt_budget(
    constraints: List[ModalityConstraint],
    budget: int,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> KKTAllocation:
    """Solve the joint multimodal token-budget KKT problem deterministically."""
    sum_lower = sum(c.lower for c in constraints)
    sum_upper = sum(c.upper for c in constraints)

    if sum_lower > budget:
        # Infeasible: floors exceed total budget
        alloc = {c.name: c.lower for c in constraints}
        return KKTAllocation(
            allocations=alloc,
            dual_lambda=float("inf"),
            total_allocated=sum_lower,
            budget=budget,
            feasible=False,
            kkt_residual=float(sum_lower - budget),
            total_utility=utility_value(constraints, alloc),
        )

    if sum_upper <= budget:
        alloc = {c.name: c.upper for c in constraints}
        return KKTAllocation(
            allocations=alloc,
            dual_lambda=0.0,
            total_allocated=sum_upper,
            budget=budget,
            feasible=True,
            kkt_residual=0.0,
            total_utility=utility_value(constraints, alloc),
        )

    # Bracket dual multiplier lambda > 0
    lam_lo = 1e-9
    lam_hi = max(c.weight / max(c.scale, 1e-9) for c in constraints) * 10.0 + 1.0
    while sum(_continuous_alloc(c, lam_hi) for c in constraints) > budget:
        lam_hi *= 2.0

    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        s = sum(_continuous_alloc(c, lam_mid) for c in constraints)
        if abs(s - budget) <= tol:
            lam_lo = lam_hi = lam_mid
            break
        if s > budget:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid

    lam_star = 0.5 * (lam_lo + lam_hi)
    cont = {c.name: _continuous_alloc(c, lam_star) for c in constraints}
    kkt_residual = abs(sum(cont.values()) - budget)

    # Largest-remainder integer rounding preserving l_m <= n_m <= u_m and sum == budget
    int_alloc = {c.name: int(cont[c.name]) for c in constraints}
    rem_budget = budget - sum(int_alloc.values())
    fracs: List[Tuple[float, str]] = [
        (cont[c.name] - int_alloc[c.name], c.name) for c in constraints
    ]
    fracs.sort(key=lambda x: (-x[0], x[1]))  # Deterministic tie-break

    cmap = {c.name: c for c in constraints}
    idx = 0
    while rem_budget > 0 and idx < len(fracs):
        name = fracs[idx][1]
        if int_alloc[name] < cmap[name].upper:
            int_alloc[name] += 1
            rem_budget -= 1
        idx += 1

    # Fallback sweep if rounding hits upper caps
    if rem_budget > 0:
        for c in constraints:
            room = c.upper - int_alloc[c.name]
            add = min(room, rem_budget)
            int_alloc[c.name] += add
            rem_budget -= add
            if rem_budget == 0:
                break

    total_alloc = sum(int_alloc.values())
    return KKTAllocation(
        allocations=int_alloc,
        dual_lambda=lam_star,
        total_allocated=total_alloc,
        budget=budget,
        feasible=(total_alloc <= budget and all(c.lower <= int_alloc[c.name] <= c.upper for c in constraints)),
        kkt_residual=kkt_residual,
        total_utility=utility_value(constraints, int_alloc),
    )


def verify_kkt_optimality(
    constraints: List[ModalityConstraint],
    alloc: Dict[str, int],
    dual_lambda: float,
    budget: int,
) -> Dict[str, float]:
    """Check KKT primal feasibility, complementary slackness, and stationarity gaps."""
    total = sum(alloc.values())
    primal_violation = max(0, total - budget)
    bound_violation = 0
    max_stationarity_gap = 0.0

    for c in constraints:
        n = float(alloc[c.name])
        if n < c.lower:
            bound_violation += int(c.lower - n)
        if n > c.upper:
            bound_violation += int(n - c.upper)
        # Marginal utility at continuous solution
        if c.lower < n < c.upper and dual_lambda > 0.0:
            marg = c.weight / (c.scale + (n - c.lower))
            max_stationarity_gap = max(max_stationarity_gap, abs(marg - dual_lambda))

    return {
        "primal_violation": float(primal_violation),
        "bound_violation": float(bound_violation),
        "max_stationarity_gap": max_stationarity_gap,
    }
