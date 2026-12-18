"""Multi-Datacenter Carbon-Intensity & Grid-Price Aware Elastic Fleet Schedulers.

Implements:
  1. Training Pod Physics, Embodied Carbon, and Checkpoint Migration Models:
     - Full 70B FP32 AdamW checkpoint (1,120 GB) over 10G WAN (Dead End #2)
     - Compressed Int8-Muon Delta checkpoint (140 GB) over 100G WAN (Promising)
  2. Training Workload Shifting Algorithms:
     - `StaticHome`: baseline pinned to a single region (e.g., us-east)
     - `MyopicGreedy`: un-gated follow-the-sun switching (Dead End #1: thrashing)
     - `IdleWaitEmbodiedBlind`: pauses GPUs during high-CI windows to wait for green
       windows while ignoring embodied carbon amortization (Dead End #4)
     - `CarbonShiftHystOpt`: Novel Method 1 — Hysteresis-gated online competitive
       migration scheduler with lookahead discounting, dwell-time guard, and
       Int8-Muon compressed delta checkpoints
     - `OracleDP`: Exact offline dynamic programming lower bound (for competitive ratio)
  3. Geo-Distributed Inference Carbon-SLO Load Balancers:
     - `NearestRegion`: baseline routing all traffic to local metro
     - `GlobalGreenestUnconstrained`: naive global lowest-CI routing (Dead End #3:
       breaks interactive TTFT SLO across oceans & saturates greenest region)
     - `GeoCarbonSLO`: Novel Method 2 — RTT-gated dual-class (Interactive + Batch)
       convex carbon-cost load balancer with strict utilization cap rho <= rho_max
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from grid_traces import REGION_INDEX, REGION_NAMES, GridTrace


@dataclass(frozen=True)
class TrainingClusterSpec:
    """128-GPU B200-class elastic training pod & checkpoint migration parameters."""

    n_gpus: int = 128
    active_power_kw_per_gpu: float = 1.0          # 128 kW active IT load
    idle_power_kw_per_gpu: float = 0.20           # 25.6 kW idle standby IT load
    tokens_per_gpu_sec: float = 2_400.0           # 70B training throughput/GPU
    # Embodied carbon: 4,500 kgCO2e per B200+server over 4-year (35,040 h) lifetime
    embodied_g_per_gpu_hour: float = 128.4246575  # 4500e3 / 35040
    capex_usd_per_gpu_hour: float = 1.80          # Amortized hardware depreciation
    # Checkpoint migration parameters
    checkpoint_gb: float = 140.0                  # Int8-Muon compressed delta (vs 1120 GB FP32 AdamW)
    wan_bw_gbps: float = 100.0                    # 100G inter-DC WAN (vs 10G WAN)
    wan_efficiency: float = 0.85
    cold_restart_sec: float = 22.0                # Warm elastic rebind (vs 120s cold NCCL)
    wan_energy_kwh_per_gb: float = 0.06           # Inter-DC optical/router energy
    wan_egress_usd_per_gb: float = 0.02           # Cross-region WAN egress fee
    # Scalarization weights: carbon shadow price ($/tCO2) -> converts kgCO2 to $ equivalent
    carbon_price_usd_per_ton: float = 150.0

    @property
    def active_it_kw(self) -> float:
        return self.n_gpus * self.active_power_kw_per_gpu

    @property
    def idle_it_kw(self) -> float:
        return self.n_gpus * self.idle_power_kw_per_gpu

    @property
    def embodied_kg_per_hour(self) -> float:
        return self.n_gpus * self.embodied_g_per_gpu_hour / 1000.0

    @property
    def capex_usd_per_hour(self) -> float:
        return self.n_gpus * self.capex_usd_per_gpu_hour

    @property
    def pod_tokens_per_hour(self) -> float:
        return self.n_gpus * self.tokens_per_gpu_sec * 3600.0

    @property
    def transfer_time_sec(self) -> float:
        eff_gb_per_sec = (self.wan_bw_gbps / 8.0) * self.wan_efficiency
        return self.checkpoint_gb / eff_gb_per_sec

    @property
    def migration_downtime_hours(self) -> float:
        return (self.transfer_time_sec + self.cold_restart_sec) / 3600.0

    def slot_operational_cost(
        self, trace: GridTrace, t: int, r: int
    ) -> Tuple[float, float, float]:
        """Return (op_carbon_kg, elec_opex_usd, embodied_carbon_kg) for one active slot."""
        kwh = self.active_it_kw * trace.pue[r] * trace.dt_hours
        op_carbon_kg = kwh * trace.ci_g_per_kwh[t, r] / 1000.0
        elec_usd = kwh * trace.price_usd_per_kwh[t, r]
        emb_kg = self.embodied_kg_per_hour * trace.dt_hours
        return op_carbon_kg, elec_usd, emb_kg

    def migration_cost(
        self, trace: GridTrace, t: int, src: int, dst: int
    ) -> Tuple[float, float, float]:
        """Return (mig_carbon_kg, mig_usd, downtime_hours) for migrating src -> dst at slot t."""
        if src == dst:
            return 0.0, 0.0, 0.0
        dt_down = self.migration_downtime_hours
        # WAN optical/router energy uses average CI of src & dst
        wan_kwh = self.checkpoint_gb * self.wan_energy_kwh_per_gb
        avg_ci = 0.5 * (trace.ci_g_per_kwh[t, src] + trace.ci_g_per_kwh[t, dst])
        avg_price = 0.5 * (trace.price_usd_per_kwh[t, src] + trace.price_usd_per_kwh[t, dst])
        wan_carbon_kg = wan_kwh * avg_ci / 1000.0
        wan_elec_usd = wan_kwh * avg_price

        # Idle standby energy + embodied carbon + CAPEX wasted during migration downtime
        stall_kwh = self.idle_it_kw * trace.pue[src] * dt_down
        stall_op_kg = stall_kwh * trace.ci_g_per_kwh[t, src] / 1000.0
        stall_emb_kg = self.embodied_kg_per_hour * dt_down
        stall_elec_usd = stall_kwh * trace.price_usd_per_kwh[t, src]
        stall_capex_usd = self.capex_usd_per_hour * dt_down

        egress_usd = self.checkpoint_gb * self.wan_egress_usd_per_gb

        total_mig_carbon_kg = wan_carbon_kg + stall_op_kg + stall_emb_kg
        total_mig_usd = wan_elec_usd + stall_elec_usd + stall_capex_usd + egress_usd
        return total_mig_carbon_kg, total_mig_usd, dt_down

    def scalar_objective(self, carbon_kg: float, usd: float) -> float:
        """Unified economic + carbon objective ($ equivalent)."""
        return usd + (carbon_kg / 1000.0) * self.carbon_price_usd_per_ton


# Presets for Dead End #2 comparison
INT8_MUON_100G_SPEC = TrainingClusterSpec(
    checkpoint_gb=140.0,
    wan_bw_gbps=100.0,
    cold_restart_sec=22.0,
)

FP32_ADAMW_10G_SPEC = TrainingClusterSpec(
    checkpoint_gb=1120.0,
    wan_bw_gbps=10.0,
    cold_restart_sec=120.0,
)


@dataclass
class TrainingRunResult:
    policy_name: str
    total_tokens_m: float
    op_carbon_kg: float
    embodied_carbon_kg: float
    migration_carbon_kg: float
    total_carbon_kg: float
    elec_opex_usd: float
    migration_usd: float
    capex_usd: float
    total_cost_usd: float
    usd_per_m_tokens: float
    elec_usd_per_m_tokens: float
    kg_co2_per_m_tokens: float
    scalar_obj: float
    num_migrations: int
    total_downtime_hours: float
    idle_wait_hours: float
    region_trace: List[int]


def _evaluate_training_schedule(
    policy_name: str,
    trace: GridTrace,
    spec: TrainingClusterSpec,
    schedule: List[int],
    active_mask: Optional[List[bool]] = None,
) -> TrainingRunResult:
    """Evaluate a region placement trajectory (with optional idle-wait mask)."""
    n_steps = len(schedule)
    if active_mask is None:
        active_mask = [True] * n_steps

    op_kg = 0.0
    emb_kg = 0.0
    mig_kg = 0.0
    elec_usd = 0.0
    mig_usd = 0.0
    capex_usd = 0.0
    downtime_h = 0.0
    idle_wait_h = 0.0
    num_migs = 0
    active_compute_h = 0.0

    for t in range(n_steps):
        r = schedule[t]
        if t > 0 and schedule[t] != schedule[t - 1]:
            mc, mu, dt_d = spec.migration_cost(trace, t, schedule[t - 1], r)
            mig_kg += mc
            mig_usd += mu
            downtime_h += dt_d
            num_migs += 1
        else:
            dt_d = 0.0

        if active_mask[t]:
            # Effective active time in this slot (reduced by migration stall if any)
            eff_dt = max(0.0, trace.dt_hours - dt_d)
            frac = eff_dt / trace.dt_hours
            oc, eu, ek = spec.slot_operational_cost(trace, t, r)
            op_kg += oc * frac
            elec_usd += eu * frac
            emb_kg += ek * frac
            capex_usd += spec.capex_usd_per_hour * eff_dt
            active_compute_h += eff_dt
        else:
            # Paused/idling waiting for green window: standby power + full embodied carbon + CAPEX!
            idle_kwh = spec.idle_it_kw * trace.pue[r] * trace.dt_hours
            op_kg += idle_kwh * trace.ci_g_per_kwh[t, r] / 1000.0
            elec_usd += idle_kwh * trace.price_usd_per_kwh[t, r]
            emb_kg += spec.embodied_kg_per_hour * trace.dt_hours
            capex_usd += spec.capex_usd_per_hour * trace.dt_hours
            idle_wait_h += trace.dt_hours

    total_tokens_m = (active_compute_h * spec.pod_tokens_per_hour) / 1e6
    total_carbon_kg = op_kg + emb_kg + mig_kg
    total_cost_usd = elec_usd + mig_usd + capex_usd
    # Normalize per M-tokens so schedules with downtime/idle-wait are compared fairly
    usd_per_m = total_cost_usd / max(total_tokens_m, 1e-9)
    elec_usd_per_m = (elec_usd + mig_usd) / max(total_tokens_m, 1e-9)
    kg_per_m = total_carbon_kg / max(total_tokens_m, 1e-9)
    scalar = spec.scalar_objective(total_carbon_kg, elec_usd + mig_usd)

    return TrainingRunResult(
        policy_name=policy_name,
        total_tokens_m=total_tokens_m,
        op_carbon_kg=op_kg,
        embodied_carbon_kg=emb_kg,
        migration_carbon_kg=mig_kg,
        total_carbon_kg=total_carbon_kg,
        elec_opex_usd=elec_usd,
        migration_usd=mig_usd,
        capex_usd=capex_usd,
        total_cost_usd=total_cost_usd,
        usd_per_m_tokens=usd_per_m,
        elec_usd_per_m_tokens=elec_usd_per_m,
        kg_co2_per_m_tokens=kg_per_m,
        scalar_obj=scalar,
        num_migrations=num_migs,
        total_downtime_hours=downtime_h,
        idle_wait_hours=idle_wait_h,
        region_trace=schedule,
    )


def run_static_home(
    trace: GridTrace,
    spec: TrainingClusterSpec,
    home_region: str = "us-east",
) -> TrainingRunResult:
    r = REGION_INDEX[home_region]
    schedule = [r] * trace.ci_g_per_kwh.shape[0]
    return _evaluate_training_schedule(f"StaticHome({home_region})", trace, spec, schedule)


def run_myopic_greedy(
    trace: GridTrace,
    spec: TrainingClusterSpec,
    allowed_regions: Optional[List[int]] = None,
    start_region: str = "us-east",
) -> TrainingRunResult:
    """Dead End #1: Myopic greedy follow-the-sun switching with zero hysteresis.

    Switches immediately at every 15-min slot to whichever region has the lowest
    instantaneous scalarized cost (ignoring switching cost & forecast noise).
    """
    n_steps, n_regions = trace.ci_g_per_kwh.shape
    allowed = allowed_regions if allowed_regions is not None else list(range(n_regions))
    schedule = [REGION_INDEX[start_region]] * n_steps

    for t in range(n_steps):
        best_r = allowed[0]
        best_val = float("inf")
        for r in allowed:
            oc, eu, _ = spec.slot_operational_cost(trace, t, r)
            val = spec.scalar_objective(oc, eu)
            if val < best_val:
                best_val = val
                best_r = r
        schedule[t] = best_r

    return _evaluate_training_schedule("MyopicGreedy(NoHyst)", trace, spec, schedule)


def run_oracle_dp(
    trace: GridTrace,
    spec: TrainingClusterSpec,
    allowed_regions: Optional[List[int]] = None,
    start_region: str = "us-east",
) -> TrainingRunResult:
    """Exact offline dynamic programming lower bound (perfect foresight)."""
    n_steps, n_regions = trace.ci_g_per_kwh.shape
    allowed = allowed_regions if allowed_regions is not None else list(range(n_regions))
    start_r = REGION_INDEX[start_region]
    k_reg = len(allowed)

    dp = np.full((n_steps, k_reg), np.inf, dtype=np.float64)
    parent = np.zeros((n_steps, k_reg), dtype=np.int32)

    # Precompute slot scalar costs
    slot_cost = np.zeros((n_steps, k_reg), dtype=np.float64)
    for t in range(n_steps):
        for i, r in enumerate(allowed):
            oc, eu, _ = spec.slot_operational_cost(trace, t, r)
            slot_cost[t, i] = spec.scalar_objective(oc, eu)

    for i, r in enumerate(allowed):
        mc, mu, _ = spec.migration_cost(trace, 0, start_r, r)
        dp[0, i] = slot_cost[0, i] + (spec.scalar_objective(mc, mu) if r != start_r else 0.0)

    for t in range(1, n_steps):
        for j, r_dst in enumerate(allowed):
            best_val = float("inf")
            best_i = 0
            for i, r_src in enumerate(allowed):
                if r_src == r_dst:
                    sw = 0.0
                else:
                    mc, mu, _ = spec.migration_cost(trace, t, r_src, r_dst)
                    sw = spec.scalar_objective(mc, mu)
                cand = dp[t - 1, i] + sw + slot_cost[t, j]
                if cand < best_val:
                    best_val = cand
                    best_i = i
            dp[t, j] = best_val
            parent[t, j] = best_i

    # Backtrack
    schedule = [0] * n_steps
    cur_idx = int(np.argmin(dp[n_steps - 1]))
    for t in range(n_steps - 1, -1, -1):
        schedule[t] = allowed[cur_idx]
        cur_idx = int(parent[t, cur_idx])

    return _evaluate_training_schedule("OracleDP", trace, spec, schedule)


def run_carbonshift_hystopt(
    trace: GridTrace,
    spec: TrainingClusterSpec,
    allowed_regions: Optional[List[int]] = None,
    start_region: str = "us-east",
    lookahead_slots: int = 16,     # 4-hour lookahead window
    hysteresis_eta: float = 1.6,   # Require >= 1.6x migration cost in discounted savings
    min_dwell_slots: int = 8,      # Minimum 2-hour dwell time anti-thrashing guard
    decay_gamma: float = 0.94,     # Forecast uncertainty discount per 15-min slot
    use_forecast: bool = True,
) -> TrainingRunResult:
    """Novel Algorithm 1: `CarbonShift-HystOpt`.

    Hysteresis-gated online competitive migration scheduler:
      - Evaluates discounted cumulative advantage Delta(u -> v) over lookahead window H
        using noisy forecasts (or realized values if use_forecast=False).
      - Switches u -> v* only when Delta(u -> v*) >= eta * M(u -> v*) AND dwell >= min_dwell
        (with emergency override at 3.0 * M for sudden scarcity spikes).
    """
    n_steps, n_regions = trace.ci_g_per_kwh.shape
    allowed = allowed_regions if allowed_regions is not None else list(range(n_regions))
    cur_r = REGION_INDEX[start_region]
    if cur_r not in allowed:
        cur_r = allowed[0]

    ci_src = trace.ci_forecast if use_forecast else trace.ci_g_per_kwh
    pr_src = trace.price_forecast if use_forecast else trace.price_usd_per_kwh

    # Precompute forecasted scalar slot costs
    fc_cost = np.zeros((n_steps, n_regions), dtype=np.float64)
    for t in range(n_steps):
        for r in allowed:
            kwh = spec.active_it_kw * trace.pue[r] * trace.dt_hours
            oc = kwh * ci_src[t, r] / 1000.0
            eu = kwh * pr_src[t, r]
            fc_cost[t, r] = spec.scalar_objective(oc, eu)

    weights = np.array([decay_gamma ** k for k in range(lookahead_slots)], dtype=np.float64)
    schedule = [cur_r] * n_steps
    dwell = min_dwell_slots

    for t in range(n_steps):
        h_end = min(n_steps, t + lookahead_slots)
        w = weights[: h_end - t]
        cur_window = float(np.dot(w, fc_cost[t:h_end, cur_r]))

        best_r = cur_r
        best_net_gain = 0.0
        for r in allowed:
            if r == cur_r:
                continue
            cand_window = float(np.dot(w, fc_cost[t:h_end, r]))
            delta = cur_window - cand_window
            mc, mu, _ = spec.migration_cost(trace, t, cur_r, r)
            mig_scalar = spec.scalar_objective(mc, mu)
            req_eta = hysteresis_eta if dwell >= min_dwell_slots else max(3.0, 2.0 * hysteresis_eta)
            if delta >= req_eta * mig_scalar:
                net_gain = delta - mig_scalar
                if net_gain > best_net_gain:
                    best_net_gain = net_gain
                    best_r = r

        if best_r != cur_r:
            cur_r = best_r
            dwell = 1
        else:
            dwell += 1
        schedule[t] = cur_r

    return _evaluate_training_schedule("CarbonShift-HystOpt", trace, spec, schedule)


def run_idle_wait_embodied_blind(
    trace: GridTrace,
    spec: TrainingClusterSpec,
    home_region: str = "us-west",
    ci_pause_threshold: float = 200.0,
) -> TrainingRunResult:
    """Dead End #4: Pause/idle GPUs locally when CI > threshold to wait for solar troughs,
    ignoring embodied carbon amortization (128.4 gCO2/GPU-h) and CAPEX depreciation.
    """
    n_steps = trace.ci_g_per_kwh.shape[0]
    r = REGION_INDEX[home_region]
    schedule = [r] * n_steps
    active_mask = [bool(trace.ci_g_per_kwh[t, r] <= ci_pause_threshold) for t in range(n_steps)]
    # Ensure at least 1 active slot
    if not any(active_mask):
        active_mask[int(np.argmin(trace.ci_g_per_kwh[:, r]))] = True
    return _evaluate_training_schedule(
        f"IdleWaitEmbodiedBlind({home_region})", trace, spec, schedule, active_mask=active_mask
    )


def embodied_wait_breakeven_hours(
    spec: TrainingClusterSpec,
    pue: float,
    ci_high_g_per_kwh: float,
    ci_low_g_per_kwh: float,
    ci_wait_g_per_kwh: float,
    job_hours: float,
) -> float:
    """Exact maximum wait time t_wait* (hours) before idling GPUs causes net lifecycle
    carbon increase (operational + embodied):
        job_hours * P_active * (CI_high - CI_low) = t_wait* * (C_emb + P_idle * CI_wait)
    """
    if ci_high_g_per_kwh <= ci_low_g_per_kwh:
        return 0.0
    op_savings_g = job_hours * (spec.active_it_kw * pue) * (ci_high_g_per_kwh - ci_low_g_per_kwh)
    wait_burn_g_per_h = (
        spec.n_gpus * spec.embodied_g_per_gpu_hour
        + (spec.idle_it_kw * pue) * ci_wait_g_per_kwh
    )
    return op_savings_g / wait_burn_g_per_h


# ---------------------------------------------------------------------------
# Geo-Distributed Inference Carbon-SLO Load Balancing (Novel Method 2 + Dead End #3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InferenceClusterSpec:
    """70B-FP8 disaggregated/continuous-batching inference parameters per region."""

    gpu_power_kw: float = 0.85              # Avg active power per serving GPU
    rps_per_gpu: float = 1.25               # Max sustainable requests/s per GPU (at rho=1.0)
    tokens_per_req: float = 650.0           # Avg input+output tokens per request
    base_prefill_ms: float = 42.0           # Local prefill compute time at low load
    queue_scale_ms: float = 16.0            # M/G/1 queueing scale c_q * rho / (1 - rho)
    base_tpot_ms: float = 14.0              # Base decode TPOT
    tpot_load_ms: float = 12.0              # Extra TPOT at high batch utilization
    ttft_slo_ms: float = 180.0              # Interactive p99 TTFT SLO target
    tpot_slo_ms: float = 35.0               # Interactive p99 TPOT SLO target
    rho_max: float = 0.82                   # Hard utilization cap for GeoCarbon-SLO
    carbon_price_usd_per_ton: float = 150.0

    def region_ttft_p99_ms(self, rtt_ms: float, rho: float) -> float:
        rho_eff = min(rho, 0.985)
        q_ms = self.queue_scale_ms * (rho_eff / (1.0 - rho_eff))
        # p99 tail factor ~1.65x mean queueing delay
        return rtt_ms + self.base_prefill_ms + 1.65 * q_ms

    def region_tpot_p99_ms(self, rho: float) -> float:
        rho_eff = min(rho, 0.985)
        return self.base_tpot_ms + self.tpot_load_ms * (rho_eff ** 2) + 4.0 * (rho_eff / (1.0 - rho_eff)) * 0.25


@dataclass
class InferenceSimResult:
    policy_name: str
    total_tokens_m: float
    total_carbon_kg: float
    total_elec_usd: float
    kg_co2_per_m_tokens: float
    elec_usd_per_m_tokens: float
    interactive_p99_ttft_ms: float
    interactive_p99_tpot_ms: float
    interactive_ttft_slo_pct: float
    interactive_tpot_slo_pct: float
    max_region_rho: float
    transoceanic_interactive_frac: float


def _simulate_inference_policy(
    policy_name: str,
    trace: GridTrace,
    spec: InferenceClusterSpec,
    mode: str,
) -> InferenceSimResult:
    """Run geo-distributed inference routing over all slots in `trace`.

    Modes:
      - "nearest": route all traffic to local metro origin
      - "global_greenest": Dead End #3 — route greedily to globally lowest-CI region
        ignoring RTT-SLO & soft-capping only at saturation (rho=0.98)
      - "geocarbon_slo": Novel Method 2 — RTT-gated Interactive routing with
        rho <= rho_max + globally-shiftable Batch routing using remaining green headroom
    """
    n_steps, n_regions = trace.ci_g_per_kwh.shape
    cap_rps = trace.capacity_gpus * spec.rps_per_gpu

    total_carbon_kg = 0.0
    total_elec_usd = 0.0
    total_reqs = 0.0

    inter_ttft_samples: List[Tuple[float, float]] = []  # (ttft_ms, weight)
    inter_tpot_samples: List[Tuple[float, float]] = []
    inter_ttft_pass = 0.0
    inter_tpot_pass = 0.0
    inter_total = 0.0
    transoceanic_inter = 0.0
    max_rho = 0.0

    # Precompute feasible interactive target regions per origin for GeoCarbon-SLO
    max_q_at_cap = 1.65 * spec.queue_scale_ms * (spec.rho_max / (1.0 - spec.rho_max))
    feasible_inter: List[List[int]] = []
    for o in range(n_regions):
        feas = [
            r
            for r in range(n_regions)
            if trace.rtt_ms[o, r] + spec.base_prefill_ms + max_q_at_cap <= spec.ttft_slo_ms
        ]
        if not feas:
            feas = [o]
        feasible_inter.append(feas)

    for t in range(n_steps):
        # Compute per-region scalar cost per request (normalized)
        region_scalar = np.zeros(n_regions, dtype=np.float64)
        for r in range(n_regions):
            # Energy per request (kWh) at nominal load
            kwh_per_req = (spec.gpu_power_kw * trace.pue[r]) / (spec.rps_per_gpu * 3600.0)
            co2_kg = kwh_per_req * trace.ci_g_per_kwh[t, r] / 1000.0
            usd = kwh_per_req * trace.price_usd_per_kwh[t, r]
            region_scalar[r] = usd + (co2_kg / 1000.0) * spec.carbon_price_usd_per_ton

        alloc_inter = np.zeros((n_regions, n_regions), dtype=np.float64)
        alloc_batch = np.zeros((n_regions, n_regions), dtype=np.float64)
        used_rps = np.zeros(n_regions, dtype=np.float64)

        if mode == "nearest":
            for o in range(n_regions):
                alloc_inter[o, o] = trace.interactive_rps[t, o]
                alloc_batch[o, o] = trace.batch_rps[t, o]
                used_rps[o] += trace.interactive_rps[t, o] + trace.batch_rps[t, o]

        elif mode == "global_greenest":
            # Dead End #3: route all traffic greedily by lowest carbon intensity
            order = np.argsort(trace.ci_g_per_kwh[t])
            cap_limit = cap_rps * 0.985
            for o in range(n_regions):
                rem_i = float(trace.interactive_rps[t, o])
                for r in order:
                    avail = max(0.0, cap_limit[r] - used_rps[r])
                    take = min(rem_i, avail)
                    if take > 0.0:
                        alloc_inter[o, r] += take
                        used_rps[r] += take
                        rem_i -= take
                    if rem_i <= 1e-9:
                        break
                if rem_i > 1e-9:
                    alloc_inter[o, o] += rem_i
                    used_rps[o] += rem_i

            for o in range(n_regions):
                rem_b = float(trace.batch_rps[t, o])
                for r in order:
                    avail = max(0.0, cap_limit[r] - used_rps[r])
                    take = min(rem_b, avail)
                    if take > 0.0:
                        alloc_batch[o, r] += take
                        used_rps[r] += take
                        rem_b -= take
                    if rem_b <= 1e-9:
                        break
                if rem_b > 1e-9:
                    alloc_batch[o, o] += rem_b
                    used_rps[o] += rem_b

        elif mode == "geocarbon_slo":
            # Novel Method 2: Stage 1 — Route Interactive strictly inside RTT-SLO feasible sets
            # with hard utilization cap rho <= rho_max
            cap_limit = cap_rps * spec.rho_max
            for o in range(n_regions):
                rem_i = float(trace.interactive_rps[t, o])
                cands = sorted(feasible_inter[o], key=lambda r: region_scalar[r])
                for r in cands:
                    avail = max(0.0, cap_limit[r] - used_rps[r])
                    take = min(rem_i, avail)
                    if take > 0.0:
                        alloc_inter[o, r] += take
                        used_rps[r] += take
                        rem_i -= take
                    if rem_i <= 1e-9:
                        break
                if rem_i > 1e-9:
                    # Fallback to local region if all feasible peers at cap
                    alloc_inter[o, o] += rem_i
                    used_rps[o] += rem_i

            # Stage 2 — Route Batch/Async globally to lowest scalarized cost regions
            # using remaining headroom up to rho_max (preserving interactive queueing headroom!)
            global_order = np.argsort(region_scalar)
            for o in range(n_regions):
                rem_b = float(trace.batch_rps[t, o])
                for r in global_order:
                    avail = max(0.0, cap_limit[r] - used_rps[r])
                    take = min(rem_b, avail)
                    if take > 0.0:
                        alloc_batch[o, r] += take
                        used_rps[r] += take
                        rem_b -= take
                    if rem_b <= 1e-9:
                        break
                if rem_b > 1e-9:
                    # Spill batch above rho_max only into greenest with spare < 0.92
                    for r in global_order:
                        avail = max(0.0, cap_rps[r] * 0.92 - used_rps[r])
                        take = min(rem_b, avail)
                        if take > 0.0:
                            alloc_batch[o, r] += take
                            used_rps[r] += take
                            rem_b -= take
                        if rem_b <= 1e-9:
                            break
        else:
            raise ValueError(f"Unknown inference routing mode: {mode}")

        # Evaluate realized load, energy, carbon, and SLOs
        rho = used_rps / cap_rps
        max_rho = max(max_rho, float(np.max(rho)))
        dt_sec = trace.dt_hours * 3600.0

        for r in range(n_regions):
            # Active + idle proportional power (idle GPU power = 20% of active)
            eff_gpu_util = min(1.0, rho[r])
            active_gpus = trace.capacity_gpus[r] * eff_gpu_util
            idle_gpus = trace.capacity_gpus[r] * (1.0 - eff_gpu_util)
            it_kw = active_gpus * spec.gpu_power_kw + idle_gpus * (0.20 * spec.gpu_power_kw)
            kwh = it_kw * trace.pue[r] * trace.dt_hours
            total_carbon_kg += kwh * trace.ci_g_per_kwh[t, r] / 1000.0
            total_elec_usd += kwh * trace.price_usd_per_kwh[t, r]
            total_reqs += used_rps[r] * dt_sec

        for o in range(n_regions):
            for r in range(n_regions):
                flow = alloc_inter[o, r]
                if flow <= 1e-9:
                    continue
                w = flow * dt_sec
                ttft = spec.region_ttft_p99_ms(float(trace.rtt_ms[o, r]), float(rho[r]))
                tpot = spec.region_tpot_p99_ms(float(rho[r]))
                inter_ttft_samples.append((ttft, w))
                inter_tpot_samples.append((tpot, w))
                inter_total += w
                if ttft <= spec.ttft_slo_ms:
                    inter_ttft_pass += w
                if tpot <= spec.tpot_slo_ms:
                    inter_tpot_pass += w
                if trace.rtt_ms[o, r] >= 80.0:
                    transoceanic_inter += w

    def weighted_quantile(samples: List[Tuple[float, float]], q: float) -> float:
        samples_sorted = sorted(samples, key=lambda x: x[0])
        tot_w = sum(w for _, w in samples_sorted)
        target = q * tot_w
        acc = 0.0
        for val, w in samples_sorted:
            acc += w
            if acc >= target:
                return val
        return samples_sorted[-1][0]

    total_tokens_m = (total_reqs * spec.tokens_per_req) / 1e6
    return InferenceSimResult(
        policy_name=policy_name,
        total_tokens_m=total_tokens_m,
        total_carbon_kg=total_carbon_kg,
        total_elec_usd=total_elec_usd,
        kg_co2_per_m_tokens=total_carbon_kg / max(total_tokens_m, 1e-9),
        elec_usd_per_m_tokens=total_elec_usd / max(total_tokens_m, 1e-9),
        interactive_p99_ttft_ms=weighted_quantile(inter_ttft_samples, 0.99),
        interactive_p99_tpot_ms=weighted_quantile(inter_tpot_samples, 0.99),
        interactive_ttft_slo_pct=100.0 * inter_ttft_pass / max(inter_total, 1e-9),
        interactive_tpot_slo_pct=100.0 * inter_tpot_pass / max(inter_total, 1e-9),
        max_region_rho=max_rho,
        transoceanic_interactive_frac=transoceanic_inter / max(inter_total, 1e-9),
    )


def run_inference_nearest(trace: GridTrace, spec: InferenceClusterSpec) -> InferenceSimResult:
    return _simulate_inference_policy("NearestRegion", trace, spec, "nearest")


def run_inference_global_greenest(trace: GridTrace, spec: InferenceClusterSpec) -> InferenceSimResult:
    return _simulate_inference_policy("GlobalGreenest(Unconstrained)", trace, spec, "global_greenest")


def run_inference_geocarbon_slo(trace: GridTrace, spec: InferenceClusterSpec) -> InferenceSimResult:
    return _simulate_inference_policy("GeoCarbon-SLO", trace, spec, "geocarbon_slo")
