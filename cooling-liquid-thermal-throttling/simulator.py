"""
Coupled Macro-Thermal & Micro-Electrical 72-GPU NVL72 Rack Simulator.

Simulates synchronous 72-GPU training steps over a multi-minute thermal transient
(default 180 s = 4x coolant thermal time constant tau_coolant = 45 s) with:
  - Per-GPU 2-node thermal RC + exponential leakage ODE (RK4, dt = 0.1 s)
  - Shared CDU liquid coolant loop with inertia tau_coolant = 45 s and pipe
    transport delay tau_delay = 8 s (ring buffer)
  - Hardware PROCHOT cliff (85 C -> 0.40x clock clamp until 79 C recovery)
  - Exact sub-tick phase transition carryover (zero dt quantization penalty on stagger)
  - 72-GPU synchronous barrier straggler coupling:
      step_time = max_i(t_gemm_i) + t_comm + stagger_overhead
  - Sub-millisecond electrical ramp-transient resolver (dt = 0.1 ms) for
    All-Reduce -> GEMM power step dP/dt (kW/ms) and PSU/breaker oversubscription.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List

from controllers import BaseRackController
from rack_physics import (
    NVL72RackSpec,
    generate_gpu_thermal_profile,
    gpu_power_w,
    rk4_step_2node_gpu,
    simulate_electrical_ramp_transient,
)


@dataclass
class SimulationResult:
    controller: str
    duration_s: float
    completed_steps: int
    effective_goodput_pflops: float
    goodput_tflops_per_kw: float
    avg_rack_power_kw: float
    peak_rack_power_kw: float
    peak_dp_dt_kw_per_ms: float
    prochot_events: int
    prochot_gpu_seconds: float
    max_junction_temp_c: float
    step_peak_temp_p2p_c: float
    breaker_cap_violations: int
    mean_step_time_ms: float
    p99_step_time_ms: float
    max_barrier_straggler_ratio: float
    stagger_groups: int
    stagger_overhead_ms: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "controller": self.controller,
            "duration_s": round(self.duration_s, 2),
            "completed_steps": self.completed_steps,
            "effective_goodput_pflops": round(self.effective_goodput_pflops, 3),
            "goodput_tflops_per_kw": round(self.goodput_tflops_per_kw, 3),
            "avg_rack_power_kw": round(self.avg_rack_power_kw, 3),
            "peak_rack_power_kw": round(self.peak_rack_power_kw, 3),
            "peak_dp_dt_kw_per_ms": round(self.peak_dp_dt_kw_per_ms, 4),
            "prochot_events": self.prochot_events,
            "prochot_gpu_seconds": round(self.prochot_gpu_seconds, 3),
            "max_junction_temp_c": round(self.max_junction_temp_c, 3),
            "step_peak_temp_p2p_c": round(self.step_peak_temp_p2p_c, 3),
            "breaker_cap_violations": self.breaker_cap_violations,
            "mean_step_time_ms": round(self.mean_step_time_ms, 2),
            "p99_step_time_ms": round(self.p99_step_time_ms, 2),
            "max_barrier_straggler_ratio": round(self.max_barrier_straggler_ratio, 3),
            "stagger_groups": self.stagger_groups,
            "stagger_overhead_ms": round(self.stagger_overhead_ms, 3),
        }


def run_rack_simulation(
    controller: BaseRackController,
    spec: NVL72RackSpec | None = None,
    duration_s: float = 180.0,
    dt_s: float = 0.1,
    seed: int = 42,
    tau_delay_override_s: float | None = None,
) -> SimulationResult:
    """Run deterministic coupled thermal-electrical 72-GPU NVL72 rack simulation."""
    if spec is None:
        spec = NVL72RackSpec()

    controller.reset()
    r_jc, r_cf = generate_gpu_thermal_profile(spec, seed=seed)
    n = spec.num_gpus

    t_cool_out = 36.0
    t_j = [52.0] * n
    t_cp = [42.0] * n
    in_prochot = [False] * n

    tau_delay = spec.tau_delay_s if tau_delay_override_s is None else tau_delay_override_s
    delay_steps = max(1, int(round(tau_delay / dt_s)))
    coolant_pipe: Deque[float] = deque([t_cool_out] * delay_steps, maxlen=delay_steps)

    work_required = spec.gemm_time_nom_s * spec.f_max_mhz
    gpu_work_done = [0.0] * n
    in_comm_phase = False
    comm_elapsed = 0.0
    step_start_t = 0.0

    completed_steps = 0
    step_times_ms: List[float] = []
    max_straggler_ratio = 1.0

    total_energy_j = 0.0
    peak_rack_power_w = 0.0
    breaker_cap_violations = 0
    prochot_events = 0
    prochot_gpu_seconds = 0.0
    max_junction_temp_c = max(t_j)

    hot_idx = max(range(n), key=lambda i: r_jc[i] + r_cf[i])
    current_step_hot_peak = t_j[hot_idx]
    steady_step_peaks: List[float] = []

    peak_dp_dt_kw_per_ms = 0.0
    stagger_groups = 1
    stagger_overhead_ms = 0.0
    first_transition_evaluated = False

    exp_cool = math.exp(-dt_s / spec.tau_coolant_s)
    num_ticks = int(round(duration_s / dt_s))

    for tick in range(num_ticks):
        t_s = tick * dt_s
        t_cool_in = coolant_pipe[0] if tau_delay > 0.0 else t_cool_out

        ctrl_out = controller.compute_clocks(
            t_s=t_s,
            t_j=t_j,
            t_cp=t_cp,
            t_cool_in=t_cool_in,
            t_cool_cdu_out=t_cool_out,
            r_jc=r_jc,
            r_cf=r_cf,
            spec=spec,
        )
        stagger_groups = ctrl_out.num_stagger_groups
        stagger_overhead_ms = (stagger_groups - 1) * ctrl_out.group_stagger_ms

        eff_clocks = [0.0] * n
        for i in range(n):
            if not in_prochot[i] and t_j[i] >= spec.t_prochot_c:
                in_prochot[i] = True
                prochot_events += 1
            elif in_prochot[i] and t_j[i] <= spec.t_prochot_recover_c:
                in_prochot[i] = False

            if in_prochot[i]:
                eff_clocks[i] = min(ctrl_out.target_clocks_mhz[i], spec.f_prochot_mhz)
                prochot_gpu_seconds += dt_s
            else:
                eff_clocks[i] = ctrl_out.target_clocks_mhz[i]

        rack_gpu_power_w = 0.0
        q_total_to_coolant_w = 0.0
        active_gemm_flags = [False] * n

        if not in_comm_phase:
            for i in range(n):
                is_gemm = gpu_work_done[i] < work_required
                active_gemm_flags[i] = is_gemm
                p_i = gpu_power_w(eff_clocks[i], t_j[i], spec, is_gemm=is_gemm)
                rack_gpu_power_w += p_i
                if is_gemm:
                    gpu_work_done[i] += eff_clocks[i] * dt_s
        else:
            for i in range(n):
                p_i = gpu_power_w(eff_clocks[i], t_j[i], spec, is_gemm=False)
                rack_gpu_power_w += p_i

        p_rack_w = spec.p_aux_w + rack_gpu_power_w
        total_energy_j += p_rack_w * dt_s
        if p_rack_w > peak_rack_power_w:
            peak_rack_power_w = p_rack_w
        if p_rack_w > spec.p_rack_cap_w + 1e-6:
            breaker_cap_violations += 1

        for i in range(n):
            tj_next, tcp_next, q_cool = rk4_step_2node_gpu(
                t_j=t_j[i],
                t_cp=t_cp[i],
                t_cool_in=t_cool_in,
                f_mhz=eff_clocks[i],
                r_jc=r_jc[i],
                r_cf=r_cf[i],
                dt=dt_s,
                spec=spec,
                is_gemm=active_gemm_flags[i],
            )
            t_j[i] = tj_next
            t_cp[i] = tcp_next
            q_total_to_coolant_w += q_cool
            if tj_next > max_junction_temp_c:
                max_junction_temp_c = tj_next

        if t_j[hot_idx] > current_step_hot_peak:
            current_step_hot_peak = t_j[hot_idx]

        t_cool_eq = spec.t_facility_c + q_total_to_coolant_w / spec.g_cdu_w_per_k
        t_cool_out = t_cool_eq + (t_cool_out - t_cool_eq) * exp_cool
        coolant_pipe.append(t_cool_out)

        # Synchronous 72-GPU barrier & All-Reduce phase transitions with sub-tick carryover
        if not in_comm_phase:
            if all(w >= work_required for w in gpu_work_done):
                in_comm_phase = True
                # Sub-tick residual time after the slowest GPU finished GEMM
                min_excess_work = min(gpu_work_done[i] - work_required for i in range(n))
                slowest_idx = min(range(n), key=lambda i: gpu_work_done[i])
                excess_t = min_excess_work / max(1.0, eff_clocks[slowest_idx])
                comm_elapsed = min(dt_s, max(0.0, excess_t))
                min_clk = min(eff_clocks)
                max_clk = max(eff_clocks)
                if min_clk > 0:
                    ratio = max_clk / min_clk
                    if ratio > max_straggler_ratio:
                        max_straggler_ratio = ratio
        else:
            comm_elapsed += dt_s
            comm_total_s = spec.comm_time_nom_s + stagger_overhead_ms / 1000.0
            if comm_elapsed >= comm_total_s - 1e-9:
                overshoot_s = max(0.0, comm_elapsed - comm_total_s)
                exact_finish_t = t_s + dt_s - overshoot_s
                completed_steps += 1
                step_time_ms = (exact_finish_t - step_start_t) * 1000.0
                step_times_ms.append(step_time_ms)
                if t_s >= 60.0:
                    steady_step_peaks.append(current_step_hot_peak)
                current_step_hot_peak = t_j[hot_idx]
                step_start_t = exact_finish_t
                # Carry over sub-tick overshoot into next step's GEMM work
                gpu_work_done = [eff_clocks[i] * overshoot_s for i in range(n)]
                in_comm_phase = False

                if not first_transition_evaluated or completed_steps % 25 == 0:
                    avg_p_comm = sum(
                        gpu_power_w(eff_clocks[i], t_j[i], spec, is_gemm=False)
                        for i in range(n)
                    ) / n
                    avg_p_gemm = sum(
                        gpu_power_w(eff_clocks[i], t_j[i], spec, is_gemm=True)
                        for i in range(n)
                    ) / n
                    ramp = simulate_electrical_ramp_transient(
                        spec=spec,
                        p_comm_gpu_w=avg_p_comm,
                        p_gemm_gpu_w=avg_p_gemm,
                        num_stagger_groups=stagger_groups,
                        group_stagger_ms=ctrl_out.group_stagger_ms,
                    )
                    if ramp["peak_dp_dt_kw_per_ms"] > peak_dp_dt_kw_per_ms:
                        peak_dp_dt_kw_per_ms = ramp["peak_dp_dt_kw_per_ms"]
                    if ramp["p_peak_kw"] * 1000.0 > peak_rack_power_w:
                        peak_rack_power_w = ramp["p_peak_kw"] * 1000.0
                    first_transition_evaluated = True

    avg_rack_power_kw = (total_energy_j / duration_s) / 1000.0
    frac_step = min(gpu_work_done) / work_required if not in_comm_phase else 1.0
    total_effective_steps = completed_steps + frac_step * (
        spec.gemm_time_nom_s / (spec.gemm_time_nom_s + spec.comm_time_nom_s)
    )
    tflops_per_step = spec.num_gpus * spec.peak_tflops_per_gpu * spec.gemm_time_nom_s
    effective_goodput_tflops = (total_effective_steps * tflops_per_step) / duration_s
    effective_goodput_pflops = effective_goodput_tflops / 1000.0
    goodput_tflops_per_kw = effective_goodput_tflops / max(1e-6, avg_rack_power_kw)

    if step_times_ms:
        sorted_st = sorted(step_times_ms)
        mean_st = sum(sorted_st) / len(sorted_st)
        p99_idx = min(len(sorted_st) - 1, int(0.99 * len(sorted_st)))
        p99_st = sorted_st[p99_idx]
    else:
        mean_st = duration_s * 1000.0
        p99_st = duration_s * 1000.0

    step_peak_p2p = (
        max(steady_step_peaks) - min(steady_step_peaks)
        if len(steady_step_peaks) >= 2
        else 0.0
    )

    return SimulationResult(
        controller=controller.name,
        duration_s=duration_s,
        completed_steps=completed_steps,
        effective_goodput_pflops=effective_goodput_pflops,
        goodput_tflops_per_kw=goodput_tflops_per_kw,
        avg_rack_power_kw=avg_rack_power_kw,
        peak_rack_power_kw=peak_rack_power_w / 1000.0,
        peak_dp_dt_kw_per_ms=peak_dp_dt_kw_per_ms,
        prochot_events=prochot_events,
        prochot_gpu_seconds=prochot_gpu_seconds,
        max_junction_temp_c=max_junction_temp_c,
        step_peak_temp_p2p_c=step_peak_p2p,
        breaker_cap_violations=breaker_cap_violations,
        mean_step_time_ms=mean_st,
        p99_step_time_ms=p99_st,
        max_barrier_straggler_ratio=max_straggler_ratio,
        stagger_groups=stagger_groups,
        stagger_overhead_ms=stagger_overhead_ms,
    )
