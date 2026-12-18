"""Exact ODE solvers for Flow-Matching / DiT trajectory integration.

Implements:
  - RK4 (4th-order Runge-Kutta) for high-precision ground-truth trajectories
  - Euler (1st-order, 1 NFE/step)
  - Heun / RK2 (2nd-order predictor-corrector, 2 NFE/step)
  - DPM-Solver++ 2M (2nd-order multistep solver for Flow-Matching ODE, 1 NFE/step)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from dit_flow_env import MultiModalDiTFlow


@dataclass
class SolverResult:
    x1: np.ndarray
    nfe: int
    effective_cost: float
    steps: int
    solver_name: str
    trajectory: list[np.ndarray] | None = None


def integrate_rk4(
    flow: MultiModalDiTFlow,
    x0: np.ndarray,
    steps: int = 500,
) -> SolverResult:
    """4th-order Runge-Kutta reference integrator (4 NFE/step)."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = x0.copy()
    nfe = 0
    for k in range(steps):
        t = float(ts[k])
        dt = float(ts[k + 1] - ts[k])
        k1 = flow.velocity(x, t)
        k2 = flow.velocity(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = flow.velocity(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = flow.velocity(x + dt * k3, t + dt)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        nfe += 4
    return SolverResult(
        x1=x, nfe=nfe, effective_cost=float(nfe), steps=steps, solver_name=f"RK4-{steps}"
    )


def integrate_euler(
    flow: MultiModalDiTFlow,
    x0: np.ndarray,
    steps: int = 50,
    record_trajectory: bool = False,
) -> SolverResult:
    """1st-order Euler ODE solver (1 NFE/step)."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = x0.copy()
    traj = [x.copy()] if record_trajectory else None
    for k in range(steps):
        t = float(ts[k])
        dt = float(ts[k + 1] - ts[k])
        v = flow.velocity(x, t)
        x = x + dt * v
        if traj is not None:
            traj.append(x.copy())
    return SolverResult(
        x1=x,
        nfe=steps,
        effective_cost=float(steps),
        steps=steps,
        solver_name=f"Euler-{steps}",
        trajectory=traj,
    )


def integrate_heun(
    flow: MultiModalDiTFlow,
    x0: np.ndarray,
    steps: int = 50,
) -> SolverResult:
    """2nd-order Heun (explicit trapezoidal RK2) solver (2 NFE/step, except final step)."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = x0.copy()
    nfe = 0
    for k in range(steps):
        t = float(ts[k])
        t_next = float(ts[k + 1])
        dt = t_next - t
        v1 = flow.velocity(x, t)
        nfe += 1
        x_pred = x + dt * v1
        if k < steps - 1:
            v2 = flow.velocity(x_pred, t_next)
            nfe += 1
            x = x + 0.5 * dt * (v1 + v2)
        else:
            # Final step can still evaluate v2 at t=1.0 (analytic velocity is well-defined)
            v2 = flow.velocity(x_pred, t_next)
            nfe += 1
            x = x + 0.5 * dt * (v1 + v2)
    return SolverResult(
        x1=x, nfe=nfe, effective_cost=float(nfe), steps=steps, solver_name=f"Heun-{steps}"
    )


def integrate_dpm_solver_pp_2m(
    flow: MultiModalDiTFlow,
    x0: np.ndarray,
    steps: int = 50,
    record_trajectory: bool = False,
) -> SolverResult:
    """2nd-order multistep DPM-Solver++ (2M) for linear-interpolant Flow Matching.

    Uses 1 NFE per step by combining the current velocity v_k with the previous
    step's velocity v_{k-1} via 2nd-order multistep Adams-Bashforth / DPM-2M
    extrapolation:
        v_eff = v_k + (dt_k / (2 * dt_{k-1})) * (v_k - v_{k-1})
    """
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = x0.copy()
    traj = [x.copy()] if record_trajectory else None
    v_prev: np.ndarray | None = None
    dt_prev: float | None = None

    for k in range(steps):
        t = float(ts[k])
        dt = float(ts[k + 1] - ts[k])
        v_curr = flow.velocity(x, t)
        if v_prev is None or dt_prev is None:
            v_eff = v_curr
        else:
            r = dt / (2.0 * dt_prev)
            v_eff = v_curr + r * (v_curr - v_prev)
        x = x + dt * v_eff
        v_prev = v_curr
        dt_prev = dt
        if traj is not None:
            traj.append(x.copy())

    return SolverResult(
        x1=x,
        nfe=steps,
        effective_cost=float(steps),
        steps=steps,
        solver_name=f"DPM-Solver++2M-{steps}",
        trajectory=traj,
    )
