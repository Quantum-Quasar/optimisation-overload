"""
Novel Method 2: Cross-Node Disaggregated PD Power-Budget Shifting (`Rack-PD-PowerShift`)
coupled with Model-Predictive Thermal Control (`MPC-Thermal-DVFS`).

Formulates and solves the rack-level power redistribution problem under a hard rack power cap
(10.0 kW/rack for 16x H100 SXM5 = 10P + 6D with 1.2 kW chassis/NVSwitch overhead -> 8.8 kW GPU cap,
and 16x B200 SXM = 8P + 8D under 10.0 kW GPU cap):
  - Memory-bound Decode GPUs operate at exact f_ridge(B), liberating ~40% zero-latency TDP headroom.
  - That dynamic power headroom is shifted in real time to compute-bound Prefill GPUs.
  - Coupled receding-horizon MPC-Thermal-DVFS prevents Prefill GPUs from hitting the
    T_max = 83 C hardware PROCHOT cliff under bursty arrivals, preserving TTFT & ITL SLOs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Tuple

import numpy as np

from .gpu_power_model import (
    B200_SXM,
    H100_SXM,
    LLAMA3_70B_FP8,
    GPUSpec,
    LLMModelSpec,
    evaluate_llm_step,
)
from .thermal_rc_model import (
    B200_THERMAL,
    H100_THERMAL,
    ThermalSpec,
    max_freq_under_thermal_power_cap,
    mpc_thermal_dvfs_frequency,
    step_thermal_rc_rk4,
    thermal_power_breakdown,
)


@dataclass(frozen=True)
class RackConfig:
    """Disaggregated Prefill/Decode rack hardware and workload configuration."""

    name: str
    gpu: GPUSpec
    thermal: ThermalSpec
    model: LLMModelSpec
    n_prefill_gpus: int
    n_decode_gpus: int
    rack_total_cap_w: float     # Total rack power cap (e.g., 10000 W)
    chassis_overhead_w: float   # Non-GPU host/NVSwitch/NIC/cooling overhead (W)
    duration_s: float = 60.0
    dt_s: float = 0.25
    t_init_c: float = 68.0
    prefill_slo_ttft_ms: float = 400.0
    decode_slo_itl_ms: float = 45.0
    seed: int = 42

    @property
    def gpu_rack_cap_w(self) -> float:
        return self.rack_total_cap_w - self.chassis_overhead_w


@dataclass(frozen=True)
class RackSimulationSummary:
    """End-to-end quantitative metrics for one rack power/thermal policy."""

    policy: str
    rack_name: str
    rack_total_cap_w: float
    gpu_rack_cap_w: float
    max_rack_gpu_power_w: float
    avg_rack_gpu_power_w: float
    avg_prefill_power_per_gpu_w: float
    avg_decode_power_per_gpu_w: float
    avg_shifted_power_w: float
    avg_prefill_freq_mhz: float
    avg_decode_freq_mhz: float
    prefill_tokens_processed: float
    decode_tokens_processed: float
    prefill_backlog_end_tokens: float
    p99_prefill_ttft_ms: float
    p99_decode_itl_ms: float
    prefill_slo_attainment_pct: float
    decode_slo_attainment_pct: float
    max_junction_temp_c: float
    prochot_cliff_events: int
    prochot_gpu_seconds: float
    total_energy_kj: float
    joules_per_output_token: float
    rack_cap_violations: int


def _generate_bursty_pd_trace(cfg: RackConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Generate deterministic bursty Prefill token arrivals and Decode batch sizes."""
    rng = np.random.default_rng(cfg.seed)
    n_steps = int(round(cfg.duration_s / cfg.dt_s))

    pre_ref = evaluate_llm_step(
        cfg.gpu, cfg.model, cfg.gpu.f_max_mhz, batch_size=1, tokens_per_seq=512, avg_kv_len=0, phase="prefill"
    )
    gpu_pre_tok_per_s = 512.0 / (pre_ref.t_step_ms * 1e-3)
    pool_pre_cap_per_step = cfg.n_prefill_gpus * gpu_pre_tok_per_s * cfg.dt_s

    prefill_arrivals = np.zeros(n_steps, dtype=np.float64)
    decode_batches = np.zeros(n_steps, dtype=np.int64)

    for t in range(n_steps):
        sec = t * cfg.dt_s
        wave_pos = sec % 20.0
        if wave_pos < 16.0:
            # Sustained high-intensity prefill burst (~88% of f_max pool capacity)
            load_frac = 0.88 + 0.05 * rng.uniform(-1.0, 1.0)
            b_dec = int(rng.integers(10, 20))
        else:
            # Brief valley allowing backlog drain
            load_frac = 0.45 + 0.06 * rng.uniform(-1.0, 1.0)
            b_dec = int(rng.integers(8, 16))
        prefill_arrivals[t] = max(0.0, load_frac * pool_pre_cap_per_step)
        decode_batches[t] = b_dec

    return prefill_arrivals, decode_batches


def simulate_disaggregated_rack(
    cfg: RackConfig,
    policy: Literal[
        "static_50_50_partition",
        "uniform_power_cap",
        "rack_pd_powershift",
        "rack_pd_powershift_mpc",
    ],
    mpc_horizon_s: float = 2.0,
    mpc_margin_c: float = 0.8,
) -> RackSimulationSummary:
    """
    Simulate a disaggregated Prefill/Decode rack under a hard rack power cap with
    coupled per-GPU thermal-RC dynamics, temperature-dependent leakage, and PROCHOT cliffs.
    """
    prefill_arrivals, decode_batches = _generate_bursty_pd_trace(cfg)
    n_steps = len(prefill_arrivals)
    n_p = cfg.n_prefill_gpus
    n_d = cfg.n_decode_gpus
    n_tot = n_p + n_d

    pre_ref = evaluate_llm_step(
        cfg.gpu, cfg.model, cfg.gpu.f_max_mhz, batch_size=1, tokens_per_seq=512, avg_kv_len=0, phase="prefill"
    )
    gpu_pre_tok_s_at_fmax = 512.0 / (pre_ref.t_step_ms * 1e-3)
    pre_u_sm = pre_ref.u_sm
    pre_u_mem = pre_ref.u_mem

    rng_init = np.random.default_rng(cfg.seed + 101)
    t_pre = np.full(n_p, cfg.t_init_c, dtype=np.float64) + rng_init.uniform(-2.0, 2.0, size=n_p)
    t_dec = np.full(n_d, cfg.t_init_c - 10.0, dtype=np.float64) + rng_init.uniform(-1.0, 1.0, size=n_d)
    prochot_pre = np.zeros(n_p, dtype=bool)
    prochot_dec = np.zeros(n_d, dtype=bool)

    backlog_pre_tokens = 0.0
    total_pre_processed = 0.0
    total_dec_processed = 0.0
    total_energy_j = 0.0
    max_rack_gpu_p = 0.0
    rack_gpu_p_sum = 0.0
    pre_p_sum = 0.0
    dec_p_sum = 0.0
    shifted_p_sum = 0.0
    pre_f_sum = 0.0
    dec_f_sum = 0.0
    max_temp_c = float(np.max(t_pre))
    prochot_events = 0
    prochot_gpu_steps = 0
    rack_cap_violations = 0

    ttft_samples_ms: List[float] = []
    itl_samples_ms: List[float] = []

    static_pre_pool_cap = 0.5 * cfg.gpu_rack_cap_w
    static_dec_pool_cap = 0.5 * cfg.gpu_rack_cap_w
    uniform_gpu_cap = cfg.gpu_rack_cap_w / n_tot

    for step in range(n_steps):
        backlog_pre_tokens += float(prefill_arrivals[step])
        b_dec = int(decode_batches[step])

        dec_max_m = evaluate_llm_step(
            cfg.gpu, cfg.model, cfg.gpu.f_max_mhz, batch_size=b_dec, avg_kv_len=1024, phase="decode"
        )
        f_ridge_dec = dec_max_m.ridge_freq_mhz
        dec_ridge_m = evaluate_llm_step(
            cfg.gpu, cfg.model, f_ridge_dec, batch_size=b_dec, avg_kv_len=1024, phase="decode"
        )

        # Step 1: Decode pool frequency & power
        f_dec_vec = np.zeros(n_d, dtype=np.float64)
        p_dec_vec = np.zeros(n_d, dtype=np.float64)
        dec_u_sm_vec = np.zeros(n_d, dtype=np.float64)
        dec_u_mem_vec = np.zeros(n_d, dtype=np.float64)

        if policy in ("static_50_50_partition", "uniform_power_cap"):
            dec_cap_each = (static_dec_pool_cap / n_d) if policy == "static_50_50_partition" else uniform_gpu_cap
            for j in range(n_d):
                f_req = max_freq_under_thermal_power_cap(
                    cfg.gpu, cfg.thermal, dec_cap_each, dec_max_m.u_sm, dec_max_m.u_mem, float(t_dec[j])
                )
                if prochot_dec[j] and t_dec[j] <= cfg.thermal.t_release_c:
                    prochot_dec[j] = False
                if t_dec[j] >= cfg.thermal.t_max_c:
                    if not prochot_dec[j]:
                        prochot_events += 1
                    prochot_dec[j] = True
                if prochot_dec[j]:
                    f_req = min(f_req, cfg.thermal.f_throttle_mhz)
                    prochot_gpu_steps += 1
                m_j = evaluate_llm_step(cfg.gpu, cfg.model, f_req, batch_size=b_dec, avg_kv_len=1024, phase="decode")
                p_j = thermal_power_breakdown(cfg.gpu, cfg.thermal, f_req, m_j.u_sm, m_j.u_mem, float(t_dec[j]))[0]
                f_dec_vec[j] = f_req
                p_dec_vec[j] = p_j
                dec_u_sm_vec[j] = m_j.u_sm
                dec_u_mem_vec[j] = m_j.u_mem
        else:
            for j in range(n_d):
                f_req = f_ridge_dec
                if policy == "rack_pd_powershift_mpc":
                    f_req, _ = mpc_thermal_dvfs_frequency(
                        cfg.gpu, cfg.thermal, float(t_dec[j]), f_req,
                        dec_ridge_m.u_sm, dec_ridge_m.u_mem,
                        horizon_s=mpc_horizon_s, temp_margin_c=mpc_margin_c,
                    )
                if prochot_dec[j] and t_dec[j] <= cfg.thermal.t_release_c:
                    prochot_dec[j] = False
                if t_dec[j] >= cfg.thermal.t_max_c:
                    if not prochot_dec[j]:
                        prochot_events += 1
                    prochot_dec[j] = True
                if prochot_dec[j]:
                    f_req = min(f_req, cfg.thermal.f_throttle_mhz)
                    prochot_gpu_steps += 1
                m_j = evaluate_llm_step(cfg.gpu, cfg.model, f_req, batch_size=b_dec, avg_kv_len=1024, phase="decode")
                p_j = thermal_power_breakdown(cfg.gpu, cfg.thermal, f_req, m_j.u_sm, m_j.u_mem, float(t_dec[j]))[0]
                f_dec_vec[j] = f_req
                p_dec_vec[j] = p_j
                dec_u_sm_vec[j] = m_j.u_sm
                dec_u_mem_vec[j] = m_j.u_mem

        total_dec_p = float(np.sum(p_dec_vec))

        # Step 1b: Prefill pool power budget
        if policy == "static_50_50_partition":
            pre_pool_budget = static_pre_pool_cap
            shifted_w = 0.0
        elif policy == "uniform_power_cap":
            pre_pool_budget = n_p * uniform_gpu_cap
            shifted_w = 0.0
        else:
            pre_pool_budget = max(0.0, cfg.gpu_rack_cap_w - total_dec_p)
            shifted_w = max(0.0, pre_pool_budget - static_pre_pool_cap)

        f_pre_vec = np.zeros(n_p, dtype=np.float64)

        if policy == "rack_pd_powershift_mpc":
            f_mpc_ceil = np.zeros(n_p, dtype=np.float64)
            p_mpc_ceil = np.zeros(n_p, dtype=np.float64)
            for i in range(n_p):
                f_i, _ = mpc_thermal_dvfs_frequency(
                    cfg.gpu, cfg.thermal, float(t_pre[i]), cfg.gpu.f_max_mhz,
                    pre_u_sm, pre_u_mem, horizon_s=mpc_horizon_s, temp_margin_c=mpc_margin_c,
                )
                p_i = thermal_power_breakdown(cfg.gpu, cfg.thermal, f_i, pre_u_sm, pre_u_mem, float(t_pre[i]))[0]
                f_mpc_ceil[i] = f_i
                p_mpc_ceil[i] = p_i

            if float(np.sum(p_mpc_ceil)) <= pre_pool_budget + 1e-6:
                f_pre_vec = f_mpc_ceil.copy()
            else:
                lo_c, hi_c = 0.0, float(np.max(p_mpc_ceil))
                for _ in range(30):
                    mid_c = 0.5 * (lo_c + hi_c)
                    if float(np.sum(np.minimum(p_mpc_ceil, mid_c))) <= pre_pool_budget:
                        lo_c = mid_c
                    else:
                        hi_c = mid_c
                p_alloc = np.minimum(p_mpc_ceil, lo_c)
                for i in range(n_p):
                    f_pre_vec[i] = min(
                        f_mpc_ceil[i],
                        max_freq_under_thermal_power_cap(
                            cfg.gpu, cfg.thermal, float(p_alloc[i]), pre_u_sm, pre_u_mem, float(t_pre[i])
                        ),
                    )
        else:
            per_pre_cap = pre_pool_budget / n_p
            for i in range(n_p):
                f_pre_vec[i] = max_freq_under_thermal_power_cap(
                    cfg.gpu, cfg.thermal, per_pre_cap, pre_u_sm, pre_u_mem, float(t_pre[i])
                )

        # Hardware PROCHOT cliff enforcement on Prefill GPUs
        for i in range(n_p):
            if prochot_pre[i] and t_pre[i] <= cfg.thermal.t_release_c:
                prochot_pre[i] = False
            if t_pre[i] >= cfg.thermal.t_max_c:
                if not prochot_pre[i]:
                    prochot_events += 1
                prochot_pre[i] = True
            if prochot_pre[i]:
                f_pre_vec[i] = min(f_pre_vec[i], cfg.thermal.f_throttle_mhz)
                prochot_gpu_steps += 1

        # Prefill throughput & TTFT queueing delay
        cap_tok_per_gpu = (f_pre_vec / cfg.gpu.f_max_mhz) * gpu_pre_tok_s_at_fmax * cfg.dt_s
        total_cap_tok = float(np.sum(cap_tok_per_gpu))
        processed_tok = min(backlog_pre_tokens, total_cap_tok)
        duty = min(1.0, processed_tok / max(1e-9, total_cap_tok))
        backlog_pre_tokens -= processed_tok
        total_pre_processed += processed_tok

        pool_rate_tok_s = max(1e-6, total_cap_tok / cfg.dt_s)
        ttft_ms = ((backlog_pre_tokens + 512.0) / pool_rate_tok_s) * 1e3
        ttft_samples_ms.append(ttft_ms)

        step_dec_itls = []
        for j in range(n_d):
            m_j = evaluate_llm_step(cfg.gpu, cfg.model, float(f_dec_vec[j]), batch_size=b_dec, avg_kv_len=1024, phase="decode")
            step_dec_itls.append(m_j.t_step_ms)
            total_dec_processed += (b_dec * cfg.dt_s) / (m_j.t_step_ms * 1e-3)
        itl_samples_ms.append(max(step_dec_itls))

        # Step 2: Integrate RK4 Thermal-RC ODE
        step_pre_p = 0.0
        for i in range(n_p):
            t_next, p_avg = step_thermal_rc_rk4(
                cfg.gpu, cfg.thermal, float(t_pre[i]), float(f_pre_vec[i]),
                duty * pre_u_sm, duty * pre_u_mem, cfg.dt_s, include_temp_leakage=True
            )
            t_pre[i] = t_next
            step_pre_p += p_avg
            max_temp_c = max(max_temp_c, t_next)

        step_dec_p = 0.0
        for j in range(n_d):
            t_next, p_avg = step_thermal_rc_rk4(
                cfg.gpu, cfg.thermal, float(t_dec[j]), float(f_dec_vec[j]),
                float(dec_u_sm_vec[j]), float(dec_u_mem_vec[j]), cfg.dt_s, include_temp_leakage=True
            )
            t_dec[j] = t_next
            step_dec_p += p_avg
            max_temp_c = max(max_temp_c, t_next)

        rack_gpu_p = step_pre_p + step_dec_p
        if rack_gpu_p > cfg.gpu_rack_cap_w + 15.0:
            rack_cap_violations += 1
        max_rack_gpu_p = max(max_rack_gpu_p, rack_gpu_p)
        rack_gpu_p_sum += rack_gpu_p
        pre_p_sum += step_pre_p / n_p
        dec_p_sum += step_dec_p / n_d
        shifted_p_sum += shifted_w
        pre_f_sum += float(np.mean(f_pre_vec))
        dec_f_sum += float(np.mean(f_dec_vec))
        total_energy_j += rack_gpu_p * cfg.dt_s

    ttft_arr = np.array(ttft_samples_ms, dtype=np.float64)
    itl_arr = np.array(itl_samples_ms, dtype=np.float64)

    return RackSimulationSummary(
        policy=policy,
        rack_name=cfg.name,
        rack_total_cap_w=cfg.rack_total_cap_w,
        gpu_rack_cap_w=cfg.gpu_rack_cap_w,
        max_rack_gpu_power_w=round(max_rack_gpu_p, 2),
        avg_rack_gpu_power_w=round(rack_gpu_p_sum / n_steps, 2),
        avg_prefill_power_per_gpu_w=round(pre_p_sum / n_steps, 2),
        avg_decode_power_per_gpu_w=round(dec_p_sum / n_steps, 2),
        avg_shifted_power_w=round(shifted_p_sum / n_steps, 2),
        avg_prefill_freq_mhz=round(pre_f_sum / n_steps, 1),
        avg_decode_freq_mhz=round(dec_f_sum / n_steps, 1),
        prefill_tokens_processed=round(total_pre_processed, 1),
        decode_tokens_processed=round(total_dec_processed, 1),
        prefill_backlog_end_tokens=round(backlog_pre_tokens, 1),
        p99_prefill_ttft_ms=round(float(np.percentile(ttft_arr, 99)), 2),
        p99_decode_itl_ms=round(float(np.percentile(itl_arr, 99)), 2),
        prefill_slo_attainment_pct=round(float(100.0 * np.mean(ttft_arr <= cfg.prefill_slo_ttft_ms)), 2),
        decode_slo_attainment_pct=round(float(100.0 * np.mean(itl_arr <= cfg.decode_slo_itl_ms)), 2),
        max_junction_temp_c=round(max_temp_c, 2),
        prochot_cliff_events=prochot_events,
        prochot_gpu_seconds=round(prochot_gpu_steps * cfg.dt_s, 2),
        total_energy_kj=round(total_energy_j / 1000.0, 2),
        joules_per_output_token=round(total_energy_j / max(1.0, total_dec_processed), 4),
        rack_cap_violations=rack_cap_violations,
    )


def default_h100_10kw_rack() -> RackConfig:
    """16x H100 SXM5 (10P + 6D) in a 10.0 kW rack (1.2 kW chassis/NVSwitch -> 8.8 kW GPU cap)."""
    return RackConfig(
        name="H100-16GPU-10kW-Rack",
        gpu=H100_SXM,
        thermal=H100_THERMAL,
        model=LLAMA3_70B_FP8,
        n_prefill_gpus=10,
        n_decode_gpus=6,
        rack_total_cap_w=10000.0,
        chassis_overhead_w=1200.0,
        duration_s=60.0,
        dt_s=0.25,
        t_init_c=68.0,
        prefill_slo_ttft_ms=400.0,
        decode_slo_itl_ms=45.0,
        seed=42,
    )


def default_b200_10kw_rack() -> RackConfig:
    """16x B200 SXM (8P + 8D) under a 10.0 kW GPU power budget (625 W/GPU avg vs 1000 W TDP)."""
    return RackConfig(
        name="B200-16GPU-10kW-GPU-Rack",
        gpu=B200_SXM,
        thermal=B200_THERMAL,
        model=LLAMA3_70B_FP8,
        n_prefill_gpus=8,
        n_decode_gpus=8,
        rack_total_cap_w=11200.0,
        chassis_overhead_w=1200.0,
        duration_s=60.0,
        dt_s=0.25,
        t_init_c=68.0,
        prefill_slo_ttft_ms=220.0,
        decode_slo_itl_ms=25.0,
        seed=42,
    )
