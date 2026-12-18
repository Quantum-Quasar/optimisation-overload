"""Training-free feature caching & extrapolation algorithms for DiT / Flow-Matching ODEs.

Implements:
  1. Uniform Step Skipping / Stride Caching (0th-order hold every S steps)
  2. TeaCache (timestep-embedding-modulated relative L1 with calibrated degree-4
     polynomial rescaling and cumulative error threshold delta)
  3. TaylorSeer (m-th order Taylor-series feature extrapolation using backward
     finite differences for m in {1, 2, 3, 4})
  4. Curvature-Protected TaylorSeer (full compute in early high-curvature & late
     high-frequency windows + stride-aligned m=2 TaylorSeer in the smooth interior)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from dit_flow_env import MultiModalDiTFlow

OVERHEAD_UNIFORM_SKIP = 0.002
OVERHEAD_TEACACHE_SKIP = 0.025
OVERHEAD_TAYLOR_SKIP = 0.005


@dataclass
class CachingResult:
    x1: np.ndarray
    nfe: int
    skipped_steps: int
    total_steps: int
    effective_cost: float
    speedup: float
    computed_indices: list[int]
    method_name: str


@dataclass(frozen=True)
class TeaCacheCalibrator:
    """Calibrated degree-4 polynomial rescaler with safe monotonic tail extension."""
    coeffs: np.ndarray
    x_min: float
    x_max: float
    y_max: float
    tail_slope: float

    def predict(self, rel_in: float) -> float:
        if rel_in <= self.x_max:
            return float(max(0.0, np.polyval(self.coeffs, max(rel_in, self.x_min))))
        # Safe linear continuation beyond calibration range so large steps never wrap negative
        return float(max(0.0, self.y_max + self.tail_slope * (rel_in - self.x_max)))


def _step_ode(
    x: np.ndarray,
    v_curr: np.ndarray,
    dt: float,
    solver: str,
    v_prev: np.ndarray | None,
    dt_prev: float | None,
) -> np.ndarray:
    """Single ODE step using Euler or DPM-Solver++ 2M."""
    if solver == "dpm2m" and v_prev is not None and dt_prev is not None:
        r = dt / (2.0 * dt_prev)
        v_eff = v_curr + r * (v_curr - v_prev)
        return x + dt * v_eff
    return x + dt * v_curr


def run_uniform_stride_cache(
    flow: MultiModalDiTFlow,
    x0: np.ndarray,
    steps: int = 50,
    stride: int = 2,
    solver: str = "euler",
    noise_std: float = 0.0,
    noise_seed: int = 7,
) -> CachingResult:
    """Uniform stride caching: compute full velocity every `stride` steps, reuse in between."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = x0.copy()
    rng = np.random.default_rng(noise_seed)

    v_cache: np.ndarray | None = None
    v_prev: np.ndarray | None = None
    dt_prev: float | None = None
    computed: list[int] = []

    for k in range(steps):
        t = float(ts[k])
        dt = float(ts[k + 1] - ts[k])
        if k % stride == 0 or v_cache is None:
            v_cache = flow.velocity(x, t, noise_std=noise_std, rng=rng)
            computed.append(k)
        x = _step_ode(x, v_cache, dt, solver, v_prev, dt_prev)
        v_prev = v_cache
        dt_prev = dt

    nfe = len(computed)
    skipped = steps - nfe
    eff_cost = nfe + skipped * OVERHEAD_UNIFORM_SKIP
    return CachingResult(
        x1=x,
        nfe=nfe,
        skipped_steps=skipped,
        total_steps=steps,
        effective_cost=eff_cost,
        speedup=steps / eff_cost,
        computed_indices=computed,
        method_name=f"UniformStride(S={stride},{solver})",
    )


def calibrate_teacache_poly(
    flow: MultiModalDiTFlow,
    x0_calib: np.ndarray,
    steps: int = 50,
    degree: int = 4,
) -> TeaCacheCalibrator:
    """Fit TeaCache's polynomial rescaling mapping modulated-input rel-L1 -> output rel-L1."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = x0_calib.copy()
    in_deltas = []
    out_deltas = []

    m_prev: np.ndarray | None = None
    v_prev: np.ndarray | None = None

    for k in range(steps):
        t = float(ts[k])
        dt = float(ts[k + 1] - ts[k])
        m_curr = flow.modulated_input(x, t)
        v_curr = flow.velocity(x, t)
        if m_prev is not None and v_prev is not None:
            rel_in = float(
                np.mean(
                    np.sum(np.abs(m_curr - m_prev), axis=-1)
                    / (np.sum(np.abs(m_prev), axis=-1) + 1e-8)
                )
            )
            rel_out = float(
                np.mean(
                    np.sum(np.abs(v_curr - v_prev), axis=-1)
                    / (np.sum(np.abs(v_prev), axis=-1) + 1e-8)
                )
            )
            in_deltas.append(rel_in)
            out_deltas.append(rel_out)
        m_prev = m_curr
        v_prev = v_curr
        x = x + dt * v_curr

    xs = np.array(in_deltas, dtype=np.float64)
    ys = np.array(out_deltas, dtype=np.float64)
    deg = min(degree, max(1, len(xs) - 1))
    coeffs = np.polyfit(xs, ys, deg=deg)
    x_min = float(np.min(xs))
    x_max = float(np.max(xs))
    y_max = float(max(0.0, np.polyval(coeffs, x_max)))
    # Positive average slope for out-of-domain linear continuation
    lin_slope = float(max(0.5, np.mean(ys) / (np.mean(xs) + 1e-8)))
    return TeaCacheCalibrator(
        coeffs=coeffs,
        x_min=x_min,
        x_max=x_max,
        y_max=y_max,
        tail_slope=lin_slope,
    )


def run_teacache(
    flow: MultiModalDiTFlow,
    x0: np.ndarray,
    delta: float,
    calibrator: TeaCacheCalibrator,
    steps: int = 50,
    solver: str = "euler",
    force_last: bool = True,
    noise_std: float = 0.0,
    noise_seed: int = 7,
) -> CachingResult:
    """TeaCache: timestep-embedding-modulated relative L1 residual caching."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = x0.copy()
    rng = np.random.default_rng(noise_seed)

    acc_rel_l1 = 0.0
    m_prev: np.ndarray | None = None
    v_cache: np.ndarray | None = None
    v_prev: np.ndarray | None = None
    dt_prev: float | None = None
    computed: list[int] = []

    for k in range(steps):
        t = float(ts[k])
        dt = float(ts[k + 1] - ts[k])
        m_curr = flow.modulated_input(x, t)

        should_compute = (k == 0) or (force_last and k == steps - 1)
        if not should_compute and m_prev is not None:
            rel_in = float(
                np.mean(
                    np.sum(np.abs(m_curr - m_prev), axis=-1)
                    / (np.sum(np.abs(m_prev), axis=-1) + 1e-8)
                )
            )
            est_out = calibrator.predict(rel_in)
            acc_rel_l1 += est_out
            if acc_rel_l1 >= delta:
                should_compute = True
                acc_rel_l1 = 0.0

        if should_compute or v_cache is None:
            v_cache = flow.velocity(x, t, noise_std=noise_std, rng=rng)
            computed.append(k)

        m_prev = m_curr
        x = _step_ode(x, v_cache, dt, solver, v_prev, dt_prev)
        v_prev = v_cache
        dt_prev = dt

    nfe = len(computed)
    skipped = steps - nfe
    eff_cost = nfe + skipped * OVERHEAD_TEACACHE_SKIP
    return CachingResult(
        x1=x,
        nfe=nfe,
        skipped_steps=skipped,
        total_steps=steps,
        effective_cost=eff_cost,
        speedup=steps / eff_cost,
        computed_indices=computed,
        method_name=f"TeaCache(delta={delta:.2f},{solver})",
    )


def _taylor_backward_extrapolate(
    history_t: list[float],
    history_f: list[np.ndarray],
    t_target: float,
    order: int,
) -> np.ndarray:
    """m-th order Taylor extrapolation using backward finite differences.

    For uniform refresh spacing h = t_n - t_{n-1}, computes:
        F(t_n + dt) ~= sum_{k=0}^{m} (1 / k!) * (dt / h)^k * nabla^k F_n
    When spacing is non-uniform, falls back to exact Newton divided differences
    evaluated at t_target so the polynomial degree matches `order`.
    """
    n_hist = len(history_f)
    eff_order = min(order, n_hist - 1)
    if eff_order <= 0:
        return history_f[-1]

    ts_used = history_t[-(eff_order + 1) :]
    fs_used = history_f[-(eff_order + 1) :]
    hs = np.diff(ts_used)
    is_uniform = bool(np.allclose(hs, hs[-1], rtol=1e-4, atol=1e-9))

    if is_uniform:
        h = float(hs[-1])
        r = (t_target - ts_used[-1]) / h
        diffs = list(fs_used)
        pred = fs_used[-1].copy()
        r_pow = 1.0
        fact = 1.0
        for k in range(1, eff_order + 1):
            diffs = [diffs[i + 1] - diffs[i] for i in range(len(diffs) - 1)]
            r_pow *= r
            fact *= k
            pred = pred + (r_pow / fact) * diffs[-1]
        return pred

    # Non-uniform spacing: Newton divided differences
    dd = [f.copy() for f in fs_used]
    coeffs = [dd[-1]]
    for k in range(1, eff_order + 1):
        new_dd = []
        for i in range(len(dd) - 1):
            denom = ts_used[i + k] - ts_used[i]
            new_dd.append((dd[i + 1] - dd[i]) / denom)
        dd = new_dd
        coeffs.append(dd[-1])

    pred = coeffs[0].copy()
    basis = 1.0
    for k in range(1, eff_order + 1):
        basis *= t_target - ts_used[-(k)]
        pred = pred + basis * coeffs[k]
    return pred


def run_taylorseer(
    flow: MultiModalDiTFlow,
    x0: np.ndarray,
    interval: int = 4,
    order: int = 2,
    steps: int = 50,
    solver: str = "euler",
    warmup_steps: int = 0,
    tail_steps: int = 0,
    stride_aligned_history: bool = True,
    noise_std: float = 0.0,
    noise_seed: int = 7,
) -> CachingResult:
    """TaylorSeer: m-th order Taylor-series feature extrapolation across refresh intervals.

    When warmup_steps > 0 or tail_steps > 0, protects the early high-curvature
    window [0, warmup_steps) and late high-frequency detail window [steps - tail_steps, steps)
    with full compute while running m-th order TaylorSeer in the smooth interior.

    `stride_aligned_history=True` ensures the Taylor finite-difference stencil uses
    stride-spaced points (h = N * dt, so r = dt/h < 1) when exiting warmup rather
    than consecutive 1-step points (h = dt, where r = N-1 >> 1 triggers Runge blowup).
    """
    ts = np.linspace(0.0, 1.0, steps + 1)
    x = x0.copy()
    rng = np.random.default_rng(noise_seed)

    # Full cache of computed (k, t, F) so stride-aligned stencil can select k, k-N, k-2N...
    computed_map: dict[int, tuple[float, np.ndarray]] = {}
    history_t: list[float] = []
    history_f: list[np.ndarray] = []
    computed: list[int] = []
    v_prev: np.ndarray | None = None
    dt_prev: float | None = None
    last_refresh_k: int = 0

    for k in range(steps):
        t = float(ts[k])
        dt = float(ts[k + 1] - ts[k])

        in_warmup = k < warmup_steps
        in_tail = k >= (steps - tail_steps)
        is_refresh = (
            in_warmup
            or in_tail
            or (k == 0)
            or ((k - warmup_steps) % interval == 0)
        )

        if is_refresh:
            v_curr = flow.velocity(x, t, noise_std=noise_std, rng=rng)
            computed_map[k] = (t, v_curr)
            last_refresh_k = k
            history_t.append(t)
            history_f.append(v_curr)
            if len(history_t) > order + 1:
                history_t.pop(0)
                history_f.pop(0)
            computed.append(k)
        else:
            if stride_aligned_history:
                # Select stride-spaced knots: last_refresh_k, last_refresh_k - interval, ...
                st_t: list[float] = []
                st_f: list[np.ndarray] = []
                for m_idx in range(order, -1, -1):
                    kk = last_refresh_k - m_idx * interval
                    if kk in computed_map:
                        tk, fk = computed_map[kk]
                        st_t.append(tk)
                        st_f.append(fk)
                v_curr = _taylor_backward_extrapolate(st_t, st_f, t, order)
            else:
                v_curr = _taylor_backward_extrapolate(history_t, history_f, t, order)

        x = _step_ode(x, v_curr, dt, solver, v_prev, dt_prev)
        v_prev = v_curr
        dt_prev = dt

    nfe = len(computed)
    skipped = steps - nfe
    eff_cost = nfe + skipped * OVERHEAD_TAYLOR_SKIP
    tag = (
        f"CurvProtTaylorSeer(m={order},N={interval},w={warmup_steps},t={tail_steps},{solver})"
        if (warmup_steps > 0 or tail_steps > 0)
        else f"TaylorSeer(m={order},N={interval},{solver})"
    )
    if not stride_aligned_history:
        tag += "[unaligned]"
    return CachingResult(
        x1=x,
        nfe=nfe,
        skipped_steps=skipped,
        total_steps=steps,
        effective_cost=eff_cost,
        speedup=steps / eff_cost,
        computed_indices=computed,
        method_name=tag,
    )


def theoretical_fd_noise_amplification(order: int, max_ratio: float) -> float:
    """Worst-case L_inf noise amplification factor for m-th order backward Taylor extrapolation.

    For perturbation |eps_j| <= eps on cached features, |nabla^k eps| <= 2^k * eps,
    so the k-th term amplifies noise by (2 * r)^k / k! and total worst-case
    amplification is sum_{k=0}^{order} (2 * max_ratio)^k / k!.
    """
    total = 0.0
    fact = 1.0
    for k in range(order + 1):
        if k > 0:
            fact *= k
        total += ((2.0 * max_ratio) ** k) / fact
    return total
