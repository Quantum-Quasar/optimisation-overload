"""Rectified Flow (2-Reflow) & Consistency/Shortcut Step Distillation + Hybrid Caching.

Implements:
  1. Consistency / Shortcut Step Distillation (T=50 -> {1, 2, 4, 8} macro-steps)
     initialized from the teacher DiT velocity backbone and fine-tuned on held-in
     teacher ODE trajectories, evaluated out-of-sample.
  2. Rectified Flow (2-Reflow) trajectory straightening trained on (x_0, x_1^teacher)
     linear chords z_t = (1-t) x_0 + t x_1^teacher, measurably reducing curvature.
  3. Hybrid Compositions:
     - 2-Reflow + TaylorSeer (m=1, 2): exploits straightened trajectories for extra
       NFE reduction on moderate-step (T=12) Reflow models.
     - TeaCache stacked on 4-step Distilled Model: demonstrates the zero-temporal-
       redundancy dead end (at safe delta -> 0 skips / overhead slowdown; at
       forced delta -> catastrophic FID/L2 worse than native 2-step distillation).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from dit_flow_env import MultiModalDiTFlow
from solvers import integrate_dpm_solver_pp_2m
from caching import (
    TeaCacheCalibrator,
    OVERHEAD_TEACACHE_SKIP,
    OVERHEAD_TAYLOR_SKIP,
    _taylor_backward_extrapolate,
)


@dataclass
class DistillationResult:
    x1: np.ndarray
    nfe: int
    effective_cost: float
    speedup_vs_t50: float
    steps: int
    method_name: str
    skipped_steps: int = 0
    mean_adj_rel_l1: float = 0.0


class _RFFStudentBasis:
    """Deterministic Random Fourier + teacher-backbone feature map for student velocity."""

    def __init__(self, dim: int, n_rff: int = 256, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 0.35, size=(dim, n_rff))
        self.b1 = rng.uniform(0.0, 2.0 * np.pi, size=(n_rff,))
        self.W2 = rng.normal(0.0, 0.15, size=(dim, n_rff // 2))
        self.b2 = rng.normal(0.0, 0.2, size=(n_rff // 2,))

    def features(self, x: np.ndarray, t: float, v_base: np.ndarray) -> np.ndarray:
        """Construct nonlinear feature matrix Phi(x, t) of shape (N, P)."""
        N = x.shape[0]
        rff = np.cos(x @ self.W1 + self.b1) * np.sqrt(2.0 / self.W1.shape[1])
        th = np.tanh(x @ self.W2 + self.b2)
        t_feat = np.full((N, 3), [t, t * t, np.sin(np.pi * t)], dtype=np.float64)
        ones = np.ones((N, 1), dtype=np.float64)
        return np.concatenate([x, v_base, rff, th, t_feat, ones], axis=1)


def _fit_ridge(Phi: np.ndarray, Y: np.ndarray, lam: float = 2e-1) -> np.ndarray:
    """Closed-form L2-regularized linear solve (Phi^T Phi + lam I)^{-1} Phi^T Y."""
    P = Phi.shape[1]
    A = Phi.T @ Phi + lam * np.eye(P, dtype=np.float64)
    B = Phi.T @ Y
    return np.linalg.solve(A, B)


class ConsistencyDistilledModel:
    """Macro-step Consistency / Shortcut Distilled student for S in {1, 2, 4, 8} steps.

    Initialized from the pretrained teacher DiT velocity field and fine-tuned on
    each macro-step [t_j, t_{j+1}] to predict the exact chord velocity
    (x_{t_{j+1}}^teacher - x_{t_j}^teacher) / (t_{j+1} - t_j).
    """

    def __init__(
        self,
        flow: MultiModalDiTFlow,
        steps: int,
        teacher_traj: list[np.ndarray],
        n_rff: int = 256,
        ridge_lam: float = 2e-1,
        seed: int = 2026,
    ) -> None:
        self.flow = flow
        self.steps = steps
        self.basis = _RFFStudentBasis(flow.cfg.dim, n_rff=n_rff, seed=seed)
        self.weights: list[np.ndarray] = []

        t_teacher = len(teacher_traj) - 1
        self.grid_idx = np.round(np.linspace(0, t_teacher, steps + 1)).astype(int)
        self.ts = self.grid_idx / float(t_teacher)

        for j in range(steps):
            idx_a = int(self.grid_idx[j])
            idx_b = int(self.grid_idx[j + 1])
            t_a = float(self.ts[j])
            dt = float(self.ts[j + 1] - self.ts[j])

            x_a = teacher_traj[idx_a]
            x_b = teacher_traj[idx_b]
            v_target = (x_b - x_a) / dt
            v_base = flow.velocity(x_a, t_a)
            Phi = self.basis.features(x_a, t_a, v_base)
            W = _fit_ridge(Phi, v_target - v_base, lam=ridge_lam)
            self.weights.append(W)

    def step_velocity(self, x: np.ndarray, j: int) -> np.ndarray:
        t_a = float(self.ts[j])
        v_base = self.flow.velocity(x, t_a)
        Phi = self.basis.features(x, t_a, v_base)
        return v_base + Phi @ self.weights[j]

    def sample(self, x0: np.ndarray, baseline_steps: int = 50) -> DistillationResult:
        x = x0.copy()
        for j in range(self.steps):
            dt = float(self.ts[j + 1] - self.ts[j])
            v = self.step_velocity(x, j)
            x = x + dt * v
        return DistillationResult(
            x1=x,
            nfe=self.steps,
            effective_cost=float(self.steps),
            speedup_vs_t50=baseline_steps / float(self.steps),
            steps=self.steps,
            method_name=f"ConsistencyDistill(S={self.steps})",
        )

    def sample_with_teacache(
        self,
        x0: np.ndarray,
        delta: float,
        calibrator: TeaCacheCalibrator,
        baseline_steps: int = 50,
        force_last: bool = False,
    ) -> DistillationResult:
        """Stack TeaCache on top of a few-step distilled model (stress test / dead end)."""
        x = x0.copy()
        acc_rel_l1 = 0.0
        m_prev: np.ndarray | None = None
        v_cache: np.ndarray | None = None
        nfe = 0
        skipped = 0
        adj_l1s: list[float] = []

        for j in range(self.steps):
            t_a = float(self.ts[j])
            dt = float(self.ts[j + 1] - self.ts[j])
            m_curr = self.flow.modulated_input(x, t_a)

            should_compute = (j == 0) or (force_last and j == self.steps - 1)
            if not should_compute and m_prev is not None:
                rel_in = float(
                    np.mean(
                        np.sum(np.abs(m_curr - m_prev), axis=-1)
                        / (np.sum(np.abs(m_prev), axis=-1) + 1e-8)
                    )
                )
                est_out = calibrator.predict(rel_in)
                adj_l1s.append(est_out)
                acc_rel_l1 += est_out
                if acc_rel_l1 >= delta:
                    should_compute = True
                    acc_rel_l1 = 0.0

            if should_compute or v_cache is None:
                v_cache = self.step_velocity(x, j)
                nfe += 1
            else:
                skipped += 1

            m_prev = m_curr
            x = x + dt * v_cache

        # Even non-skipped steps incur the TeaCache modulated-input check overhead (~0.025 NFE)
        eff_cost = nfe + (self.steps - 1) * OVERHEAD_TEACACHE_SKIP
        return DistillationResult(
            x1=x,
            nfe=nfe,
            effective_cost=eff_cost,
            speedup_vs_t50=baseline_steps / eff_cost,
            steps=self.steps,
            skipped_steps=skipped,
            mean_adj_rel_l1=float(np.mean(adj_l1s)) if adj_l1s else 0.0,
            method_name=f"Distill(S={self.steps})+TeaCache(d={delta:.2f})",
        )


class RectifiedFlowModel:
    """2-Rectified Flow (Reflow) straightened velocity model trained on (x_0, x_1^teacher) chords.

    Fits a time-continuous velocity field v_reflow(z_t, t) ~= E[x_1^teacher - x_0 | z_t]
    along straight-line interpolations z_t = (1-t) x_0 + t x_1^teacher.
    """

    def __init__(
        self,
        flow: MultiModalDiTFlow,
        x0_train: np.ndarray,
        x1_teacher: np.ndarray,
        n_time_samples: int = 12,
        n_rff: int = 256,
        ridge_lam: float = 3e-1,
        seed: int = 2027,
    ) -> None:
        self.flow = flow
        self.basis = _RFFStudentBasis(flow.cfg.dim, n_rff=n_rff, seed=seed)
        self.t_knots = np.linspace(0.0, 1.0, n_time_samples, endpoint=False)
        self.weights_by_knot: list[np.ndarray] = []

        chord_v = x1_teacher - x0_train
        for t in self.t_knots:
            t_f = float(t)
            z_t = (1.0 - t_f) * x0_train + t_f * x1_teacher
            v_base = flow.velocity(z_t, t_f)
            Phi = self.basis.features(z_t, t_f, v_base)
            W = _fit_ridge(Phi, chord_v - v_base, lam=ridge_lam)
            self.weights_by_knot.append(W)

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        """Evaluate straightened 2-Reflow velocity at (x, t) via linear knot interpolation."""
        t_c = float(np.clip(t, 0.0, 1.0))
        v_base = self.flow.velocity(x, t_c)
        Phi = self.basis.features(x, t_c, v_base)

        idx_hi = int(np.searchsorted(self.t_knots, t_c, side="right"))
        if idx_hi <= 0:
            W = self.weights_by_knot[0]
        elif idx_hi >= len(self.t_knots):
            W = self.weights_by_knot[-1]
        else:
            idx_lo = idx_hi - 1
            t_lo = float(self.t_knots[idx_lo])
            t_hi = float(self.t_knots[idx_hi])
            alpha = (t_c - t_lo) / (t_hi - t_lo + 1e-12)
            W = (1.0 - alpha) * self.weights_by_knot[idx_lo] + alpha * self.weights_by_knot[idx_hi]
        return v_base + Phi @ W

    def measure_curvature(self, x0: np.ndarray, steps: int = 12) -> float:
        """Mean trajectory curvature ||dv/dt||_2 of the 2-Reflow straightened ODE."""
        ts = np.linspace(0.0, 1.0, steps + 1)
        dt = 1.0 / steps
        x = x0.copy()
        vs = []
        for k in range(steps):
            v = self.velocity(x, float(ts[k]))
            vs.append(v)
            x = x + dt * v
        vs_arr = np.stack(vs, axis=0)
        dv_dt = (vs_arr[1:] - vs_arr[:-1]) / dt
        return float(np.mean(np.linalg.norm(dv_dt, axis=-1)))

    def sample(
        self,
        x0: np.ndarray,
        steps: int = 8,
        baseline_steps: int = 50,
    ) -> DistillationResult:
        """Standard Euler rollout of 2-Reflow model."""
        ts = np.linspace(0.0, 1.0, steps + 1)
        x = x0.copy()
        for k in range(steps):
            dt = float(ts[k + 1] - ts[k])
            v = self.velocity(x, float(ts[k]))
            x = x + dt * v
        return DistillationResult(
            x1=x,
            nfe=steps,
            effective_cost=float(steps),
            speedup_vs_t50=baseline_steps / float(steps),
            steps=steps,
            method_name=f"Reflow2(S={steps})",
        )

    def sample_with_taylorseer(
        self,
        x0: np.ndarray,
        steps: int = 12,
        interval: int = 2,
        order: int = 1,
        warmup_steps: int = 2,
        tail_steps: int = 0,
        baseline_steps: int = 50,
    ) -> DistillationResult:
        """Hybrid 2-Reflow + TaylorSeer: extrapolate straightened velocity across steps."""
        ts = np.linspace(0.0, 1.0, steps + 1)
        x = x0.copy()
        computed_map: dict[int, tuple[float, np.ndarray]] = {}
        nfe = 0
        skipped = 0
        last_refresh_k = 0

        for k in range(steps):
            t = float(ts[k])
            dt = float(ts[k + 1] - ts[k])
            in_warmup = k < warmup_steps
            in_tail = k >= (steps - tail_steps)
            is_refresh = in_warmup or in_tail or (k == 0) or ((k - warmup_steps) % interval == 0)

            if is_refresh:
                v_curr = self.velocity(x, t)
                computed_map[k] = (t, v_curr)
                last_refresh_k = k
                nfe += 1
            else:
                st_t: list[float] = []
                st_f: list[np.ndarray] = []
                for m_idx in range(order, -1, -1):
                    kk = last_refresh_k - m_idx * interval
                    if kk in computed_map:
                        tk, fk = computed_map[kk]
                        st_t.append(tk)
                        st_f.append(fk)
                v_curr = _taylor_backward_extrapolate(st_t, st_f, t, order)
                skipped += 1

            x = x + dt * v_curr

        eff_cost = nfe + skipped * OVERHEAD_TAYLOR_SKIP
        return DistillationResult(
            x1=x,
            nfe=nfe,
            effective_cost=eff_cost,
            speedup_vs_t50=baseline_steps / eff_cost,
            steps=steps,
            skipped_steps=skipped,
            method_name=f"HybridReflow2(S={steps})+TaylorSeer(m={order},N={interval})",
        )


def train_distillation_suite(
    flow: MultiModalDiTFlow,
    n_train: int = 1024,
    teacher_steps: int = 50,
    seed: int = 101,
) -> tuple[dict[int, ConsistencyDistilledModel], RectifiedFlowModel]:
    """Train Consistency/Shortcut students for S in {1, 2, 4, 8} and a 2-Reflow model."""
    x0_train = flow.sample_prior(n_train, seed=seed)
    teacher = integrate_dpm_solver_pp_2m(
        flow, x0_train, steps=teacher_steps, record_trajectory=True
    )
    assert teacher.trajectory is not None

    consistency_models = {
        s: ConsistencyDistilledModel(flow, steps=s, teacher_traj=teacher.trajectory)
        for s in (1, 2, 4, 8)
    }
    reflow_model = RectifiedFlowModel(
        flow, x0_train=x0_train, x1_teacher=teacher.x1
    )
    return consistency_models, reflow_model
