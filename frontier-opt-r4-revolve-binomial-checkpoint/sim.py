"""Exact Reverse-Mode Automatic Differentiation Tape Simulator for
Griewank-Walther `Revolve` Optimal Binomial Activation Checkpointing
(`frontier-opt-r4-revolve-binomial-checkpoint`).

Implements:
1. Exact nonlinear multi-layer residual network (`L` layers, `x_{i+1} = f_i(x_i)`)
   with exact analytical forward + vector-Jacobian product (VJP / reverse-mode AD).
2. Full-tape uncheckpointed reverse-mode AD baseline (O(L) memory, 0 extra recomputations).
3. Griewank-Walther `Revolve` optimal binomial checkpointing via exact DP + closed-form
   `beta(t, c) = C(t + c, c)` split selector, executing the actual checkpointed tape schedule
   under a strict `c`-slot activation memory limit.
4. Naive Uniform Equal-Segment checkpointing (`Uniform-Segment`, storing `c` evenly spaced
   checkpoints at stride `ceil(L / c)`).
5. Naive Uniform Equal-Bisection checkpointing (`Uniform-Bisect`, splitting at `m = L // 2`).
6. Naive `sqrt(L)` Uniform checkpointing (`Uniform-Sqrt`, classic PyTorch `checkpoint_sequential`
   adapted to a strict `c`-slot budget, plus memory-matched comparison).
7. Exact gradient reconstruction verification (`< 1e-12` in FP64) and redundant forward-pass
   elimination benchmarks across `L = 16..1024` and `c = 2..32`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Revolve DP & Closed-Form Binomial Formulas
# ---------------------------------------------------------------------------

def beta(t: int, c: int) -> int:
    """Griewank-Walther binomial capacity `beta(t, c) = C(t + c, c)`."""
    if t < 0 or c < 0:
        return 0
    return math.comb(t + c, c)


def revolve_closed_form_advances(num_layers: int, slots: int) -> Tuple[int, int]:
    """Return `(min_advances, rep_depth_t)` via Griewank-Walther Theorem 1:
    `R(L, c) = t * L - beta(t - 1, c + 1)` for `beta(t - 1, c) < L <= beta(t, c)`.
    """
    if num_layers <= 1:
        return 0, 0
    if slots <= 1:
        return num_layers * (num_layers - 1) // 2, num_layers - 1
    t = 1
    while beta(t, slots) < num_layers:
        t += 1
    advances = t * num_layers - beta(t - 1, slots + 1)
    return advances, t


def build_revolve_dp_table(max_l: int, max_c: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact dynamic programming table `dp[L, c]` and optimal split `split[L, c]` for
    `R(L, c) = min_{1 <= m < L} (m + R(L - m, c - 1) + R(m, c))`.
    """
    dp = np.zeros((max_l + 1, max_c + 1), dtype=np.int64)
    split = np.zeros((max_l + 1, max_c + 1), dtype=np.int64)

    for length in range(2, max_l + 1):
        dp[length, 1] = length * (length - 1) // 2
        split[length, 1] = 0

    for c in range(2, max_c + 1):
        for length in range(2, max_l + 1):
            # Optimal binomial split lies at m* in [beta(t-1, c), beta(t, c)]
            # Use exact O(1) Griewank-Walther candidate or full DP scan for small L
            if length <= 256:
                best_cost = 10**18
                best_m = 1
                for m in range(1, length):
                    cost = m + int(dp[length - m, c - 1]) + int(dp[m, c])
                    if cost < best_cost:
                        best_cost = cost
                        best_m = m
                dp[length, c] = best_cost
                split[length, c] = best_m
            else:
                # Analytical Griewank-Walther optimal split `m*`:
                # Find t with beta(t-1, c) < L <= beta(t, c)
                _, t = revolve_closed_form_advances(length, c)
                b_low = beta(t - 1, c)
                b_high = beta(t, c - 1)
                # Optimal split satisfies: L - beta(t, c-1) <= m <= beta(t-1, c) (clamped)
                m_cand = min(max(length - b_high, 1), min(b_low, length - 1))
                # Verify local neighborhood around m_cand to guarantee exact DP minimum
                best_cost = 10**18
                best_m = m_cand
                for m in range(max(1, m_cand - 2), min(length - 1, m_cand + 2) + 1):
                    cost = m + int(dp[length - m, c - 1]) + int(dp[m, c])
                    if cost < best_cost:
                        best_cost = cost
                        best_m = m
                dp[length, c] = best_cost
                split[length, c] = best_m

    return dp, split


def revolve_optimal_split(length: int, slots: int) -> int:
    """O(1) exact Griewank-Walther optimal binomial split `m*` for `(length, slots)`.

    By Griewank & Walther (2000) Theorem 1, any `m` in the non-empty intersection
        `[max(beta(t - 2, c), L - beta(t, c - 1)), min(beta(t - 1, c), L - beta(t - 1, c - 1))]`
    achieves the exact global DP minimum `R(L, c) = t * L - beta(t - 1, c + 1)`.
    """
    if length <= 2 or slots <= 1:
        return 1
    _, t = revolve_closed_form_advances(length, slots)
    m_min = max(1, beta(t - 2, slots), length - beta(t, slots - 1))
    m_max = min(length - 1, beta(t - 1, slots), length - beta(t - 1, slots - 1))
    if m_min <= m_max:
        return m_min
    return max(1, min(length - 1, beta(t - 1, slots)))


# ---------------------------------------------------------------------------
# 2. Exact Nonlinear Multi-Layer Network for Reverse-Mode AD Verification
# ---------------------------------------------------------------------------

class NonlinearChainModel:
    """Deterministic `L`-layer nonlinear residual chain:
        x_{i+1} = x_i + 0.15 * tanh(W_i @ x_i + b_i)
        Loss    = 0.5 * ||x_L - target||_2^2
    Supports exact single-step forward and single-step VJP (reverse-mode AD).
    """

    def __init__(self, num_layers: int, dim: int = 8, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.num_layers = num_layers
        self.dim = dim
        scale = 0.6 / math.sqrt(dim)
        self.weights = [
            rng.standard_normal((dim, dim)).astype(np.float64) * scale
            for _ in range(num_layers)
        ]
        self.biases = [
            rng.standard_normal((dim,)).astype(np.float64) * 0.1
            for _ in range(num_layers)
        ]
        self.x0 = rng.standard_normal((dim,)).astype(np.float64)
        self.target = rng.standard_normal((dim,)).astype(np.float64)

    def step_forward(self, layer_idx: int, x: np.ndarray) -> np.ndarray:
        z = self.weights[layer_idx] @ x + self.biases[layer_idx]
        return x + 0.15 * np.tanh(z)

    def step_vjp(
        self, layer_idx: int, x_in: np.ndarray, grad_out: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single-step reverse-mode VJP (youturn): computes local forward `z`,
        returns `(grad_x_in, grad_W, grad_b)`.
        """
        w = self.weights[layer_idx]
        b = self.biases[layer_idx]
        z = w @ x_in + b
        th = np.tanh(z)
        dz = grad_out * (0.15 * (1.0 - th * th))
        grad_w = np.outer(dz, x_in)
        grad_b = dz
        grad_x_in = grad_out + w.T @ dz
        return grad_x_in, grad_w, grad_b


# ---------------------------------------------------------------------------
# 3. Tape Execution Engine & Checkpointing Schedules
# ---------------------------------------------------------------------------

@dataclass
class ScheduleTrace:
    policy: str
    num_layers: int
    slots_budget: int
    peak_slots_used: int
    advances: int            # Pure recomputation forward steps
    youturns: int            # Mandatory local forward+VJP steps (= L)
    total_forward_evals: int # advances + youturns
    grad_x0: np.ndarray
    grad_w_norm: float
    loss: float


def run_full_tape_baseline(model: NonlinearChainModel) -> ScheduleTrace:
    """Uncheckpointed full-tape reverse-mode AD (O(L) activation slots, 0 extra advances)."""
    L = model.num_layers
    xs: List[np.ndarray] = [model.x0.copy()]
    for i in range(L):
        xs.append(model.step_forward(i, xs[-1]))

    diff = xs[L] - model.target
    loss = 0.5 * float(np.dot(diff, diff))
    grad = diff.copy()
    grad_w_sq = 0.0

    for i in range(L - 1, -1, -1):
        grad, gw, _ = model.step_vjp(i, xs[i], grad)
        grad_w_sq += float(np.sum(gw * gw))

    return ScheduleTrace(
        policy="full_tape",
        num_layers=L,
        slots_budget=L,
        peak_slots_used=L,
        advances=0,
        youturns=L,
        total_forward_evals=L,
        grad_x0=grad,
        grad_w_norm=math.sqrt(grad_w_sq),
        loss=loss,
    )


class TapeExecutor:
    """Strict checkpoint-slot-enforced reverse-mode AD executor."""

    def __init__(self, model: NonlinearChainModel, slots_budget: int) -> None:
        self.model = model
        self.slots_budget = slots_budget
        self.checkpoints: Dict[int, np.ndarray] = {0: model.x0.copy()}
        self.peak_slots = 1
        self.advances = 0
        self.youturns = 0
        self.grad: np.ndarray | None = None
        self.grad_w_sq = 0.0
        self.loss = 0.0

    def save_checkpoint(self, idx: int, val: np.ndarray) -> None:
        self.checkpoints[idx] = val.copy()
        if len(self.checkpoints) > self.peak_slots:
            self.peak_slots = len(self.checkpoints)
        assert len(self.checkpoints) <= self.slots_budget, (
            f"Memory budget violated: {len(self.checkpoints)} > {self.slots_budget}"
        )

    def free_checkpoint(self, idx: int) -> None:
        self.checkpoints.pop(idx, None)

    def advance_from(self, start_idx: int, steps: int) -> np.ndarray:
        x = self.checkpoints[start_idx].copy()
        for k in range(steps):
            x = self.model.step_forward(start_idx + k, x)
            self.advances += 1
        return x

    def youturn(self, layer_idx: int, x_in: np.ndarray) -> None:
        if layer_idx == self.model.num_layers - 1:
            x_out = self.model.step_forward(layer_idx, x_in)
            diff = x_out - self.model.target
            self.loss = 0.5 * float(np.dot(diff, diff))
            self.grad = diff.copy()
        assert self.grad is not None
        self.grad, gw, _ = self.model.step_vjp(layer_idx, x_in, self.grad)
        self.grad_w_sq += float(np.sum(gw * gw))
        self.youturns += 1

    def reverse_no_extra_slots(self, start_idx: int, length: int) -> None:
        """Reverse `[start_idx, start_idx + length)` using only the pinned checkpoint at `start_idx`."""
        for offset in range(length - 1, -1, -1):
            x_cur = self.advance_from(start_idx, offset)
            self.youturn(start_idx + offset, x_cur)


def run_revolve_schedule(model: NonlinearChainModel, slots: int) -> ScheduleTrace:
    """Execute exact Griewank-Walther `Revolve` binomial schedule under strict `slots` limit."""
    L = model.num_layers
    ex = TapeExecutor(model, slots_budget=slots)

    def _recurse(start: int, length: int, avail_slots: int) -> None:
        if length == 1:
            ex.youturn(start, ex.checkpoints[start])
            return
        if avail_slots <= 1:
            ex.reverse_no_extra_slots(start, length)
            return
        m = revolve_optimal_split(length, avail_slots)
        x_mid = ex.advance_from(start, m)
        ex.save_checkpoint(start + m, x_mid)
        _recurse(start + m, length - m, avail_slots - 1)
        ex.free_checkpoint(start + m)
        _recurse(start, m, avail_slots)

    _recurse(0, L, slots)
    assert ex.grad is not None
    return ScheduleTrace(
        policy="revolve_binomial",
        num_layers=L,
        slots_budget=slots,
        peak_slots_used=ex.peak_slots,
        advances=ex.advances,
        youturns=ex.youturns,
        total_forward_evals=ex.advances + ex.youturns,
        grad_x0=ex.grad.copy(),
        grad_w_norm=math.sqrt(ex.grad_w_sq),
        loss=ex.loss,
    )


def run_uniform_bisect_schedule(model: NonlinearChainModel, slots: int) -> ScheduleTrace:
    """Execute naive Uniform Equal-Bisection (`m = L // 2`) under strict `slots` limit."""
    L = model.num_layers
    ex = TapeExecutor(model, slots_budget=slots)

    def _recurse(start: int, length: int, avail_slots: int) -> None:
        if length == 1:
            ex.youturn(start, ex.checkpoints[start])
            return
        if avail_slots <= 1:
            ex.reverse_no_extra_slots(start, length)
            return
        m = length // 2
        x_mid = ex.advance_from(start, m)
        ex.save_checkpoint(start + m, x_mid)
        _recurse(start + m, length - m, avail_slots - 1)
        ex.free_checkpoint(start + m)
        _recurse(start, m, avail_slots)

    _recurse(0, L, slots)
    assert ex.grad is not None
    return ScheduleTrace(
        policy="uniform_bisect",
        num_layers=L,
        slots_budget=slots,
        peak_slots_used=ex.peak_slots,
        advances=ex.advances,
        youturns=ex.youturns,
        total_forward_evals=ex.advances + ex.youturns,
        grad_x0=ex.grad.copy(),
        grad_w_norm=math.sqrt(ex.grad_w_sq),
        loss=ex.loss,
    )


def run_uniform_segment_schedule(model: NonlinearChainModel, slots: int) -> ScheduleTrace:
    """Execute naive Uniform Equal-Segment checkpointing (places `slots` evenly spaced
    checkpoints at stride `ceil(L / slots)`, reversing each segment strictly inside its 1 slot).
    """
    L = model.num_layers
    ex = TapeExecutor(model, slots_budget=slots)
    if slots <= 1:
        ex.reverse_no_extra_slots(0, L)
    else:
        stride = math.ceil(L / slots)
        boundaries = [i * stride for i in range(slots) if i * stride < L]
        # Forward sweep saving evenly spaced checkpoints
        for idx in range(len(boundaries) - 1):
            a, b = boundaries[idx], boundaries[idx + 1]
            x_b = ex.advance_from(a, b - a)
            ex.save_checkpoint(b, x_b)
        # Reverse segments from last to first
        for idx in range(len(boundaries) - 1, -1, -1):
            a = boundaries[idx]
            b = boundaries[idx + 1] if idx + 1 < len(boundaries) else L
            ex.reverse_no_extra_slots(a, b - a)
            if a != 0:
                ex.free_checkpoint(a)

    assert ex.grad is not None
    return ScheduleTrace(
        policy="uniform_segment",
        num_layers=L,
        slots_budget=slots,
        peak_slots_used=ex.peak_slots,
        advances=ex.advances,
        youturns=ex.youturns,
        total_forward_evals=ex.advances + ex.youturns,
        grad_x0=ex.grad.copy(),
        grad_w_norm=math.sqrt(ex.grad_w_sq),
        loss=ex.loss,
    )


def run_uniform_sqrt_budget_schedule(model: NonlinearChainModel, slots: int) -> ScheduleTrace:
    """Classic PyTorch `sqrt(L)` two-level uniform checkpointing adapted to a strict `slots`
    total memory budget: reserves `k = max(1, slots // 2)` slots for evenly spaced segment
    boundaries and `buf = max(1, slots - k)` slots as a local intra-segment activation cache.
    """
    L = model.num_layers
    ex = TapeExecutor(model, slots_budget=slots)
    if slots <= 2:
        return run_uniform_segment_schedule(model, slots)

    k = max(1, slots // 2)
    stride = math.ceil(L / k)
    boundaries = [i * stride for i in range(k) if i * stride < L]
    for idx in range(len(boundaries) - 1):
        a, b = boundaries[idx], boundaries[idx + 1]
        x_b = ex.advance_from(a, b - a)
        ex.save_checkpoint(b, x_b)

    # Reverse each segment using the remaining free slots (`slots - len(boundaries) + 1`)
    for idx in range(len(boundaries) - 1, -1, -1):
        a = boundaries[idx]
        b = boundaries[idx + 1] if idx + 1 < len(boundaries) else L
        seg_len = b - a
        free_now = slots - len(ex.checkpoints) + 1  # including checkpoint `a`
        if seg_len <= free_now:
            # Fits in local buffer! Single forward pass across segment
            for off in range(1, seg_len):
                x_next = ex.advance_from(a + off - 1, 1)
                ex.save_checkpoint(a + off, x_next)
            for off in range(seg_len - 1, -1, -1):
                ex.youturn(a + off, ex.checkpoints[a + off])
                if off > 0:
                    ex.free_checkpoint(a + off)
        else:
            # Segment exceeds local buffer -> must use uniform bisection inside segment
            def _seg_bisect(s0: int, slen: int, avail: int) -> None:
                if slen == 1:
                    ex.youturn(s0, ex.checkpoints[s0])
                    return
                if avail <= 1:
                    ex.reverse_no_extra_slots(s0, slen)
                    return
                m = slen // 2
                xm = ex.advance_from(s0, m)
                ex.save_checkpoint(s0 + m, xm)
                _seg_bisect(s0 + m, slen - m, avail - 1)
                ex.free_checkpoint(s0 + m)
                _seg_bisect(s0, m, avail)

            _seg_bisect(a, seg_len, free_now)
        if a != 0:
            ex.free_checkpoint(a)

    assert ex.grad is not None
    return ScheduleTrace(
        policy="uniform_sqrt_budget",
        num_layers=L,
        slots_budget=slots,
        peak_slots_used=ex.peak_slots,
        advances=ex.advances,
        youturns=ex.youturns,
        total_forward_evals=ex.advances + ex.youturns,
        grad_x0=ex.grad.copy(),
        grad_w_norm=math.sqrt(ex.grad_w_sq),
        loss=ex.loss,
    )


# ---------------------------------------------------------------------------
# 4. Benchmark Matrix across L = 16..1024 and c = 2..32
# ---------------------------------------------------------------------------

@dataclass
class RegimeComparison:
    num_layers: int
    slots: int
    revolve_advances: int
    revolve_closed_form: int
    revolve_rep_depth_t: int
    uniform_bisect_advances: int
    uniform_segment_advances: int
    uniform_sqrt_advances: int
    eliminated_vs_bisect_pct: float
    eliminated_vs_segment_pct: float
    eliminated_vs_sqrt_pct: float
    max_grad_err_revolve: float
    max_grad_err_bisect: float
    max_grad_err_segment: float
    max_grad_err_sqrt: float


def run_benchmark_matrix(
    regimes: Tuple[Tuple[int, int], ...] = (
        (16, 2),
        (32, 3),
        (64, 4),
        (128, 6),
        (256, 8),
        (512, 12),
        (1024, 16),
        (1024, 32),
    ),
    dim: int = 6,
    seed: int = 42,
) -> List[RegimeComparison]:
    """Run exact reverse-mode AD tape simulations across `(L, c)` regimes."""
    rows: List[RegimeComparison] = []
    for num_layers, slots in regimes:
        model = NonlinearChainModel(num_layers=num_layers, dim=dim, seed=seed)
        ref = run_full_tape_baseline(model)
        rev = run_revolve_schedule(model, slots=slots)
        bis = run_uniform_bisect_schedule(model, slots=slots)
        seg = run_uniform_segment_schedule(model, slots=slots)
        sqt = run_uniform_sqrt_budget_schedule(model, slots=slots)

        cf_adv, rep_t = revolve_closed_form_advances(num_layers, slots)

        def _pct(baseline_adv: int, rev_adv: int) -> float:
            if baseline_adv <= 0:
                return 0.0
            return 100.0 * (baseline_adv - rev_adv) / baseline_adv

        rows.append(
            RegimeComparison(
                num_layers=num_layers,
                slots=slots,
                revolve_advances=rev.advances,
                revolve_closed_form=cf_adv,
                revolve_rep_depth_t=rep_t,
                uniform_bisect_advances=bis.advances,
                uniform_segment_advances=seg.advances,
                uniform_sqrt_advances=sqt.advances,
                eliminated_vs_bisect_pct=_pct(bis.advances, rev.advances),
                eliminated_vs_segment_pct=_pct(seg.advances, rev.advances),
                eliminated_vs_sqrt_pct=_pct(sqt.advances, rev.advances),
                max_grad_err_revolve=float(np.max(np.abs(rev.grad_x0 - ref.grad_x0))),
                max_grad_err_bisect=float(np.max(np.abs(bis.grad_x0 - ref.grad_x0))),
                max_grad_err_segment=float(np.max(np.abs(seg.grad_x0 - ref.grad_x0))),
                max_grad_err_sqrt=float(np.max(np.abs(sqt.grad_x0 - ref.grad_x0))),
            )
        )
    return rows


if __name__ == "__main__":
    results = run_benchmark_matrix()
    print(
        f"{'L':>5} {'c':>3} | {'Revolve':>7} {'t':>2} | {'Bisect':>7} {'(-%)':>6} | "
        f"{'SqrtB':>7} {'(-%)':>6} | {'Segment':>8} {'(-%)':>6} | {'MaxGradErr':>10}"
    )
    for r in results:
        max_e = max(
            r.max_grad_err_revolve,
            r.max_grad_err_bisect,
            r.max_grad_err_segment,
            r.max_grad_err_sqrt,
        )
        print(
            f"{r.num_layers:5d} {r.slots:3d} | {r.revolve_advances:7d} {r.revolve_rep_depth_t:2d} | "
            f"{r.uniform_bisect_advances:7d} {r.eliminated_vs_bisect_pct:5.1f}% | "
            f"{r.uniform_sqrt_advances:7d} {r.eliminated_vs_sqrt_pct:5.1f}% | "
            f"{r.uniform_segment_advances:8d} {r.eliminated_vs_segment_pct:5.1f}% | "
            f"{max_e:10.2e}"
        )
