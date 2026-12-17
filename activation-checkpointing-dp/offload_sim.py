"""Discrete-event 3-stream simulator for Synchronous & Asynchronous CPU Activation Offloading.

Models concurrent Compute, D2H (PCIe/NVLink-C2C), and H2D streams across all N Transformer
layers with exact in-flight staging HBM accounting and DMA backpressure stalls.
"""

from __future__ import annotations

from dataclasses import dataclass

from dp_solver import compute_layer_bwd_time_s, compute_layer_fwd_time_s
from hardware import HardwareSpec
from model_graph import TransformerGraph


@dataclass(frozen=True)
class LayerOffloadPlan:
    """Per-layer memory & compute plan for offload/hybrid simulation."""

    keep_bytes: int             # Permanently kept in HBM until this layer's backward completes
    offload_bytes: int          # Offloaded to host CPU RAM after fwd, prefetched before bwd
    active_peak_bytes: int      # Peak HBM needed by this layer itself during backward
                                # (includes keep_bytes, prefetched offload_bytes, and recomp gap)
    recompute_flops: float      # Recomputed FLOPs during backward of this layer
    recompute_time_s: float     # Recomputed roofline wall-clock time (s) during backward


@dataclass(frozen=True)
class OffloadSimResult:
    """Exact discrete-event simulation result for a training step."""

    strategy: str
    feasible: bool
    peak_hbm_bytes: int
    hbm_cap_bytes: int | None
    total_step_time_s: float
    base_time_s: float
    recompute_time_s: float
    dma_stall_time_s: float
    total_d2h_bytes: int
    total_h2d_bytes: int
    recompute_flops: float
    base_flops: float
    tensor_core_util_ratio: float   # base_time / total_step_time (1.0 = zero overhead/stall)

    @property
    def slowdown_vs_base(self) -> float:
        return self.total_step_time_s / self.base_time_s if self.base_time_s > 0 else 1.0

    @property
    def overhead_pct(self) -> float:
        return 100.0 * (self.slowdown_vs_base - 1.0)


def zero_stall_offload_bytes_per_layer(
    graph: TransformerGraph,
    hw: HardwareSpec,
) -> int:
    """Analytical closed-form maximum offload bytes per layer with zero async DMA stall.

    In steady-state async pipelining, D2H of layer l-1 overlaps with forward compute of layer l
    (T_fwd), while H2D of layer l-1 overlaps with backward compute of layer l (T_bwd >= 2*T_fwd).
    Therefore D2H in forward is the tighter bottleneck:
        t_setup + M_offload / B_dma_eff <= T_fwd
        => M_offload_max = floor(max(0, T_fwd - t_setup) * B_dma_eff)
    """
    t_fwd = compute_layer_fwd_time_s(graph, hw)
    usable_s = max(0.0, t_fwd - hw.dma_setup_us * 1e-6)
    return int(usable_s * hw.effective_dma_bps)


def simulate_sync_offload(
    graph: TransformerGraph,
    hw: HardwareSpec,
    plans: tuple[LayerOffloadPlan, ...],
    hbm_cap_bytes: int | None = None,
    strategy: str = "sync_cpu_offload",
) -> OffloadSimResult:
    """Simulate synchronous (blocking / un-overlapped) CPU activation offloading.

    In forward, Compute stalls after each layer l < N-1 while D2H completes.
    In backward, Compute stalls before each layer l < N-1 while H2D completes.
    (Layer N-1 does not need offloading since backward begins immediately on it.)
    """
    N = graph.num_layers
    assert len(plans) == N
    t_fwd_layer = compute_layer_fwd_time_s(graph, hw)
    t_bwd_layer = compute_layer_bwd_time_s(graph, hw)
    base_time = N * (t_fwd_layer + t_bwd_layer)

    t = 0.0
    dma_stall = 0.0
    total_d2h = 0
    total_h2d = 0
    total_recomp_time = 0.0
    total_recomp_flops = 0.0

    # Forward pass
    res_hbm = 0
    peak_hbm = 0
    for l in range(N):
        p = plans[l]
        # During forward of layer l, resident layers 0..l-1 + layer l's kept & offload outputs
        fwd_peak_l = res_hbm + p.keep_bytes + p.offload_bytes
        if fwd_peak_l > peak_hbm:
            peak_hbm = fwd_peak_l
        t += t_fwd_layer
        if l < N - 1 and p.offload_bytes > 0:
            dt = hw.dma_time_s(p.offload_bytes)
            t += dt
            dma_stall += dt
            total_d2h += p.offload_bytes
        res_hbm += p.keep_bytes

    # Backward pass (N-1 down to 0)
    prefix_keep = [0] * N
    acc = 0
    for l in range(N):
        prefix_keep[l] = acc
        acc += plans[l].keep_bytes

    for l in range(N - 1, -1, -1):
        p = plans[l]
        if l < N - 1 and p.offload_bytes > 0:
            dt = hw.dma_time_s(p.offload_bytes)
            t += dt
            dma_stall += dt
            total_h2d += p.offload_bytes
        bwd_peak_l = prefix_keep[l] + p.active_peak_bytes
        if bwd_peak_l > peak_hbm:
            peak_hbm = bwd_peak_l
        t += p.recompute_time_s + t_bwd_layer
        total_recomp_time += p.recompute_time_s
        total_recomp_flops += p.recompute_flops

    feasible = True if hbm_cap_bytes is None else (peak_hbm <= hbm_cap_bytes)
    return OffloadSimResult(
        strategy=strategy,
        feasible=feasible,
        peak_hbm_bytes=peak_hbm,
        hbm_cap_bytes=hbm_cap_bytes,
        total_step_time_s=t,
        base_time_s=base_time,
        recompute_time_s=total_recomp_time,
        dma_stall_time_s=dma_stall,
        total_d2h_bytes=total_d2h,
        total_h2d_bytes=total_h2d,
        recompute_flops=total_recomp_flops,
        base_flops=graph.total_base_flops,
        tensor_core_util_ratio=base_time / t if t > 0 else 1.0,
    )


def simulate_async_offload(
    graph: TransformerGraph,
    hw: HardwareSpec,
    plans: tuple[LayerOffloadPlan, ...],
    hbm_cap_bytes: int | None = None,
    strategy: str = "async_cpu_offload",
) -> OffloadSimResult:
    """Exact 3-stream discrete-event simulator for async overlapped CPU offloading.

    - Forward (l = 0..N-1):
        * Bounded 1-layer in-flight D2H staging buffer: layer l-1's D2H overlaps with
          layer l's forward compute. Before layer l enqueues its own D2H (releasing l-1's
          staging buffer), if D2H(l-1) is still running, compute stalls until D2H(l-1) finishes.
        * Layer N-1 is never offloaded (used immediately by backward layer N-1).
    - Backward (l = N-1..0):
        * Double-buffered 1-layer H2D prefetch: while layer l executes backward (recomp + bwd),
          H2D prefetches layer l-1's offloaded activations into a 1-layer staging slot.
        * Layer l-1's backward waits only if H2D(l-1) finishes after layer l's backward.
    """
    N = graph.num_layers
    assert len(plans) == N
    t_fwd_layer = compute_layer_fwd_time_s(graph, hw)
    t_bwd_layer = compute_layer_bwd_time_s(graph, hw)
    base_time = N * (t_fwd_layer + t_bwd_layer)

    t_compute = 0.0
    t_d2h = 0.0
    t_h2d = 0.0
    dma_stall = 0.0
    total_d2h = 0
    total_h2d = 0
    total_recomp_time = 0.0
    total_recomp_flops = 0.0

    d2h_done_time = [0.0] * N
    prefix_keep = [0] * N
    acc = 0
    for l in range(N):
        prefix_keep[l] = acc
        acc += plans[l].keep_bytes

    peak_hbm = 0

    # --- Forward Pass ---
    prev_inflight_offload = 0
    for l in range(N):
        p = plans[l]
        # During forward of layer l:
        # resident keep[0..l-1] + previous layer's in-flight D2H buffer + current layer's outputs
        fwd_peak_l = prefix_keep[l] + prev_inflight_offload + p.keep_bytes + p.offload_bytes
        if fwd_peak_l > peak_hbm:
            peak_hbm = fwd_peak_l

        # Run forward compute of layer l
        t_compute += t_fwd_layer

        # Enforce 1-layer in-flight D2H buffer bound: wait for layer l-1's D2H to finish
        # before enqueuing layer l's D2H (so staging memory never exceeds 1 prior layer).
        if l > 0 and d2h_done_time[l - 1] > t_compute:
            dma_stall += d2h_done_time[l - 1] - t_compute
            t_compute = d2h_done_time[l - 1]

        # Enqueue async D2H for layer l (skip final layer N-1)
        if l < N - 1 and p.offload_bytes > 0:
            d2h_start = max(t_d2h, t_compute)
            dt = hw.dma_time_s(p.offload_bytes)
            t_d2h = d2h_start + dt
            d2h_done_time[l] = t_d2h
            total_d2h += p.offload_bytes
            prev_inflight_offload = p.offload_bytes
        else:
            d2h_done_time[l] = t_compute
            prev_inflight_offload = 0

    # --- Backward Pass (N-1 down to 0) ---
    h2d_done_time = [0.0] * N
    # Layer N-1 was kept in HBM, so no H2D needed for N-1
    h2d_done_time[N - 1] = t_compute

    for l in range(N - 1, -1, -1):
        p = plans[l]

        # Wait for layer l's H2D prefetch if it hasn't arrived yet
        if h2d_done_time[l] > t_compute:
            dma_stall += h2d_done_time[l] - t_compute
            t_compute = h2d_done_time[l]

        # Issue async H2D prefetch for layer l-1 while layer l runs backward
        prefetch_buf = 0
        if l > 0 and plans[l - 1].offload_bytes > 0:
            prefetch_buf = plans[l - 1].offload_bytes
            h2d_start = max(t_h2d, t_compute, d2h_done_time[l - 1])
            dt = hw.dma_time_s(prefetch_buf)
            t_h2d = h2d_start + dt
            h2d_done_time[l - 1] = t_h2d
            total_h2d += prefetch_buf
        elif l > 0:
            h2d_done_time[l - 1] = t_compute

        # Peak HBM during backward of layer l:
        # resident keep[0..l-1] + active_peak[l] + double-buffered prefetch slot for l-1
        bwd_peak_l = prefix_keep[l] + p.active_peak_bytes + prefetch_buf
        if bwd_peak_l > peak_hbm:
            peak_hbm = bwd_peak_l

        t_compute += p.recompute_time_s + t_bwd_layer
        total_recomp_time += p.recompute_time_s
        total_recomp_flops += p.recompute_flops

    feasible = True if hbm_cap_bytes is None else (peak_hbm <= hbm_cap_bytes)
    return OffloadSimResult(
        strategy=strategy,
        feasible=feasible,
        peak_hbm_bytes=peak_hbm,
        hbm_cap_bytes=hbm_cap_bytes,
        total_step_time_s=t_compute,
        base_time_s=base_time,
        recompute_time_s=total_recomp_time,
        dma_stall_time_s=dma_stall,
        total_d2h_bytes=total_d2h,
        total_h2d_bytes=total_h2d,
        recompute_flops=total_recomp_flops,
        base_flops=graph.total_base_flops,
        tensor_core_util_ratio=base_time / t_compute if t_compute > 0 else 1.0,
    )


def make_full_offload_plans(graph: TransformerGraph) -> tuple[LayerOffloadPlan, ...]:
    """Plan that offloads ALL interior activations of every layer (keeping only x_l in HBM)."""
    x_b = graph.layer_input_bytes
    interior_b = graph.per_layer_activation_bytes
    N = graph.num_layers
    plans: list[LayerOffloadPlan] = []
    for l in range(N):
        if l < N - 1:
            plans.append(
                LayerOffloadPlan(
                    keep_bytes=x_b,
                    offload_bytes=interior_b,
                    active_peak_bytes=x_b + interior_b,
                    recompute_flops=0.0,
                    recompute_time_s=0.0,
                )
            )
        else:
            # Final layer N-1 stays in HBM (no offload needed)
            plans.append(
                LayerOffloadPlan(
                    keep_bytes=x_b + interior_b,
                    offload_bytes=0,
                    active_peak_bytes=x_b + interior_b,
                    recompute_flops=0.0,
                    recompute_time_s=0.0,
                )
            )
    return tuple(plans)
