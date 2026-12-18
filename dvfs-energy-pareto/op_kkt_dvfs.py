"""
Novel Method 1: Convex KKT / Water-Filling Per-Operator Frequency Scheduler (`Op-KKT-DVFS`).

Decomposes a Transformer layer into 4 distinct operator classes:
    1. QKV       (Q/K/V + Output linear projections)
    2. Attn      (FlashAttention / GQA attention)
    3. FFN       (SwiGLU Gate/Up/Down MLP)
    4. Norm/Comm (RMSNorm, RoPE, Residual Add, TP AllReduce / memory-bound epilogue)

Solves the exact convex KKT optimization minimizing total Joules/token subject to an
ITL/TTFT deadline T_budget and hardware PLL switching-latency penalty delta_t_switch:

    min_{f_1..f_M}  sum_{k=1}^M E_k(f_k) + E_switch(N_sw, delta_t_switch)
    s.t.            sum_{k=1}^M t_k(f_k) + N_sw * delta_t_switch <= T_budget
                    f_min <= f_k <= f_max
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from .gpu_power_model import H100_SXM, LLAMA3_70B_FP8, GPUSpec, LLMModelSpec
from .thermal_rc_model import H100_THERMAL, ThermalSpec, thermal_power_breakdown


@dataclass(frozen=True)
class OperatorWorkload:
    """Single Transformer operator class (per-layer FLOPs, HBM bytes, and overhead)."""

    name: str
    flops: float               # FLOPs for one layer of this operator
    hbm_bytes: float           # HBM traffic (bytes) for one layer
    comm_overhead_ms: float    # Fixed sync / kernel launch / TP comm overhead per layer (ms)
    u_sm_scale: float = 1.0    # Relative SM active switching factor when compute-bound

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / max(1.0, self.hbm_bytes)


@dataclass(frozen=True)
class OpKKTResult:
    """Solution returned by the exact KKT water-filling solver."""

    policy: str
    freqs_mhz: Dict[str, float]
    op_times_ms: Dict[str, float]
    op_energies_j: Dict[str, float]
    layer_compute_time_ms: float
    total_time_ms: float
    switch_overhead_ms: float
    total_energy_j: float
    joules_per_token: float
    dual_lambda_w: float
    max_kkt_residual_w: float
    n_switches: int
    feasible: bool
    fusion_blocks: Tuple[Tuple[str, ...], ...]


def build_transformer_layer_operators(
    model: LLMModelSpec,
    batch_size: int,
    tokens_per_seq: int = 1,
    avg_kv_len: int = 1024,
    phase: Literal["decode", "prefill"] = "decode",
    tp_degree: int = 1,
) -> List[OperatorWorkload]:
    """
    Exact per-layer operator decomposition of a Llama-style SwiGLU GQA Transformer layer.
    """
    n_tokens = max(1, batch_size * tokens_per_seq)
    params_per_layer = (model.params_b * 1e9) / model.n_layers

    qkv_o_params = model.d_model * (2.0 * model.d_model + 2.0 * model.n_kv_heads * model.d_head)
    qkv_frac = min(0.40, max(0.15, qkv_o_params / params_per_layer))
    ffn_frac = 1.0 - qkv_frac

    params_qkv = params_per_layer * qkv_frac
    params_ffn = params_per_layer * ffn_frac

    flops_qkv = 2.0 * params_qkv * n_tokens
    flops_ffn = 2.0 * params_ffn * n_tokens

    if phase == "prefill":
        eff_ctx = avg_kv_len + 0.5 * tokens_per_seq
        flops_attn = 4.0 * model.d_model * eff_ctx * n_tokens
        kv_bytes_layer = batch_size * (avg_kv_len + tokens_per_seq) * (model.kv_bytes_per_token / model.n_layers)
    else:
        flops_attn = 4.0 * model.d_model * avg_kv_len * n_tokens
        kv_bytes_layer = batch_size * avg_kv_len * (model.kv_bytes_per_token / model.n_layers)

    flops_norm = 12.0 * model.d_model * n_tokens

    act_elem_bytes = 2.0
    bytes_qkv = params_qkv * model.weight_bytes + 4.0 * model.d_model * act_elem_bytes * n_tokens
    bytes_attn = kv_bytes_layer + 4.0 * model.d_model * act_elem_bytes * n_tokens
    bytes_ffn = params_ffn * model.weight_bytes + 4.0 * model.d_model * act_elem_bytes * n_tokens
    bytes_norm = 8.0 * model.d_model * act_elem_bytes * n_tokens
    # Realistic NVLink TP AllReduce latency per layer (2x AllReduce per layer in TP>1)
    comm_ms = 0.004 + (0.045 * (1.0 - 1.0 / tp_degree) if tp_degree > 1 else 0.0)

    return [
        OperatorWorkload("QKV", flops=flops_qkv, hbm_bytes=bytes_qkv, comm_overhead_ms=0.002, u_sm_scale=1.0),
        OperatorWorkload("Attn", flops=flops_attn, hbm_bytes=bytes_attn, comm_overhead_ms=0.002, u_sm_scale=0.88),
        OperatorWorkload("FFN", flops=flops_ffn, hbm_bytes=bytes_ffn, comm_overhead_ms=0.002, u_sm_scale=1.0),
        OperatorWorkload("Norm/Comm", flops=flops_norm, hbm_bytes=bytes_norm, comm_overhead_ms=comm_ms, u_sm_scale=0.35),
    ]


def eval_operator_at_freq(
    gpu: GPUSpec,
    op: OperatorWorkload,
    f_mhz: float,
    dtype: Literal["fp8", "bf16"] = "fp8",
    temp_c: float = 65.0,
    thermal: ThermalSpec = H100_THERMAL,
) -> Tuple[float, float, float, float]:
    """Evaluate single-layer operator time (ms), energy (J), power (W), and ridge_freq (MHz)."""
    f = max(gpu.f_min_mhz, min(gpu.f_max_mhz, f_mhz))
    eff_tflops = gpu.eta_comp * gpu.peak_tflops(f, dtype=dtype)
    eff_bw_tb_s = gpu.eta_mem * gpu.hbm_bw_tb_s

    t_comp_ms = (op.flops / (eff_tflops * 1e12)) * 1e3
    t_mem_ms = (op.hbm_bytes / (eff_bw_tb_s * 1e12)) * 1e3
    t_exec_ms = max(t_comp_ms, t_mem_ms)
    t_tot_ms = t_exec_ms + op.comm_overhead_ms

    u_sm = min(1.0, (t_comp_ms / max(1e-12, t_tot_ms)) * op.u_sm_scale)
    u_mem = min(1.0, t_mem_ms / max(1e-12, t_tot_ms))

    p_tot, _, _, _, _ = thermal_power_breakdown(gpu, thermal, f, u_sm, u_mem, temp_c, include_temp_leakage=True)
    energy_j = p_tot * (t_tot_ms * 1e-3)
    f_ridge = gpu.ridge_frequency(op.arithmetic_intensity, dtype=dtype)
    return t_tot_ms, energy_j, p_tot, f_ridge


def _op_marginal_power_wrt_time(
    gpu: GPUSpec,
    op: OperatorWorkload,
    f_mhz: float,
    dtype: Literal["fp8", "bf16"],
    temp_c: float,
    thermal: ThermalSpec,
) -> float:
    """Compute exact -dE_k / d(tau_k) in Watts = (mJ/ms) along the compute-bound branch."""
    df = 1e-3 * f_mhz
    f_lo = max(gpu.f_min_mhz, f_mhz - df)
    f_hi = min(gpu.f_max_mhz, f_mhz + df)
    if f_hi <= f_lo + 1e-12:
        return 0.0

    eff_tflops_max = gpu.eta_comp * gpu.peak_tflops(gpu.f_max_mhz, dtype=dtype)
    w_k_mhz_ms = ((op.flops / (eff_tflops_max * 1e12)) * 1e3) * gpu.f_max_mhz
    eff_bw_tb_s = gpu.eta_mem * gpu.hbm_bw_tb_s
    t_mem_ms = (op.hbm_bytes / (eff_bw_tb_s * 1e12)) * 1e3

    def _compute_branch_e_and_t(freq: float) -> Tuple[float, float]:
        t_c = w_k_mhz_ms / freq
        t_tot = t_c + op.comm_overhead_ms
        u_sm = min(1.0, (t_c / max(1e-12, t_tot)) * op.u_sm_scale)
        u_mem = min(1.0, t_mem_ms / max(1e-12, t_tot))
        p_tot, _, _, _, _ = thermal_power_breakdown(gpu, thermal, freq, u_sm, u_mem, temp_c, include_temp_leakage=True)
        return p_tot * (t_tot * 1e-3), t_tot

    e_lo, t_lo = _compute_branch_e_and_t(f_lo)
    e_hi, t_hi = _compute_branch_e_and_t(f_hi)
    dt_s = (t_hi - t_lo) * 1e-3
    return -(e_hi - e_lo) / dt_s


def _solve_single_op_for_lambda(
    gpu: GPUSpec,
    op: OperatorWorkload,
    lam_w: float,
    dtype: Literal["fp8", "bf16"],
    temp_c: float,
    thermal: ThermalSpec,
) -> float:
    """Solve -dE_k / d(tau_k) = lam_w projected onto [f_min, f_ridge_k]."""
    f_ridge = gpu.ridge_frequency(op.arithmetic_intensity, dtype=dtype)
    if f_ridge <= gpu.f_min_mhz + 1e-9:
        return gpu.f_min_mhz

    m_lo = _op_marginal_power_wrt_time(gpu, op, gpu.f_min_mhz, dtype, temp_c, thermal)
    if lam_w <= m_lo:
        return gpu.f_min_mhz

    m_hi = _op_marginal_power_wrt_time(gpu, op, f_ridge, dtype, temp_c, thermal)
    if lam_w >= m_hi:
        return f_ridge

    lo, hi = gpu.f_min_mhz, f_ridge
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if _op_marginal_power_wrt_time(gpu, op, mid, dtype, temp_c, thermal) < lam_w:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_fused_block_for_lambda(
    gpu: GPUSpec,
    blk_ops: Sequence[OperatorWorkload],
    lam_w: float,
    dtype: Literal["fp8", "bf16"],
    temp_c: float,
    thermal: ThermalSpec,
) -> float:
    """
    Find optimal shared frequency f_b in [f_min, max_k f_ridge_k] minimizing
        sum_k E_k(f_b) + lam_w * sum_k t_k(f_b).
    """
    f_max_useful = max(gpu.ridge_frequency(op.arithmetic_intensity, dtype=dtype) for op in blk_ops)
    f_max_useful = max(gpu.f_min_mhz, min(gpu.f_max_mhz, f_max_useful))
    if f_max_useful <= gpu.f_min_mhz + 1e-9:
        return gpu.f_min_mhz

    def _lagrangian(freq: float) -> float:
        tot = 0.0
        for op in blk_ops:
            t_ms, e_j, _, _ = eval_operator_at_freq(gpu, op, freq, dtype, temp_c, thermal)
            tot += e_j + lam_w * (t_ms * 1e-3)
        return tot

    pts = sorted({gpu.f_min_mhz, f_max_useful} | {
        min(f_max_useful, max(gpu.f_min_mhz, gpu.ridge_frequency(op.arithmetic_intensity, dtype=dtype)))
        for op in blk_ops
    })
    best_f = pts[0]
    best_val = _lagrangian(best_f)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0

    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if b - a < 1e-4:
            v = _lagrangian(b)
            if v < best_val:
                best_val, best_f = v, b
            continue
        c = b - inv_phi * (b - a)
        d = a + inv_phi * (b - a)
        fc, fd = _lagrangian(c), _lagrangian(d)
        for _ in range(26):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - inv_phi * (b - a)
                fc = _lagrangian(c)
            else:
                a, c, fc = c, d, fd
                d = a + inv_phi * (b - a)
                fd = _lagrangian(d)
        f_mid = 0.5 * (a + b)
        for cand in (a, f_mid, b):
            v = _lagrangian(cand)
            if v < best_val:
                best_val, best_f = v, cand
    return best_f


def solve_op_kkt_dvfs(
    gpu: GPUSpec,
    ops: Sequence[OperatorWorkload],
    deadline_ms: float,
    n_layers: int = 80,
    n_tokens: int = 1,
    dtype: Literal["fp8", "bf16"] = "fp8",
    temp_c: float = 65.0,
    thermal: ThermalSpec = H100_THERMAL,
    switch_latency_us: float = 0.0,
    fusion_blocks: Optional[Tuple[Tuple[str, ...], ...]] = None,
    policy_name: str = "op_kkt_dvfs",
) -> OpKKTResult:
    """Exact Convex KKT / Water-Filling Per-Operator Frequency Scheduler (`Op-KKT-DVFS`)."""
    op_map = {op.name: op for op in ops}
    blocks: Tuple[Tuple[str, ...], ...] = (
        tuple((op.name,) for op in ops) if fusion_blocks is None else fusion_blocks
    )

    n_distinct_blocks = len(blocks)
    n_switches = 0 if n_distinct_blocks <= 1 else n_distinct_blocks * n_layers
    switch_overhead_ms = n_switches * (switch_latency_us * 1e-3)

    _, _, p_board, p_leak_idle, _ = thermal_power_breakdown(
        gpu, thermal, gpu.f_min_mhz, u_sm=0.0, u_mem=0.0, temp_c=temp_c, include_temp_leakage=True
    )
    p_switch_stall_w = p_board + p_leak_idle + gpu.p_hbm_idle_w
    e_switch_j = p_switch_stall_w * (switch_overhead_ms * 1e-3)

    rem_total_ms = deadline_ms - switch_overhead_ms
    layer_budget_ms = rem_total_ms / max(1, n_layers)

    def _eval_blocks_at_lambda(lam_w: float) -> Tuple[List[float], float]:
        b_freqs: List[float] = []
        layer_t = 0.0
        for blk in blocks:
            if len(blk) == 1:
                f_b = _solve_single_op_for_lambda(gpu, op_map[blk[0]], lam_w, dtype, temp_c, thermal)
            else:
                f_b = _solve_fused_block_for_lambda(gpu, [op_map[n] for n in blk], lam_w, dtype, temp_c, thermal)
            b_freqs.append(f_b)
            for name in blk:
                t_op, _, _, _ = eval_operator_at_freq(gpu, op_map[name], f_b, dtype, temp_c, thermal)
                layer_t += t_op
        return b_freqs, layer_t

    freqs_0, t_layer_0 = _eval_blocks_at_lambda(0.0)
    freqs_max, t_layer_min = _eval_blocks_at_lambda(1e9)

    feasible = (rem_total_ms > 0.0) and (t_layer_min <= layer_budget_ms + 1e-9)

    if not feasible:
        chosen_block_freqs = freqs_max
        lam_star = 1e9
    elif t_layer_0 <= layer_budget_ms + 1e-9:
        chosen_block_freqs = freqs_0
        lam_star = 0.0
    else:
        lo_lam, hi_lam = 0.0, 1.0
        while _eval_blocks_at_lambda(hi_lam)[1] > layer_budget_ms and hi_lam < 1e9:
            hi_lam *= 2.0
        for _ in range(44):
            mid_lam = 0.5 * (lo_lam + hi_lam)
            _, t_mid = _eval_blocks_at_lambda(mid_lam)
            if t_mid > layer_budget_ms:
                lo_lam = mid_lam
            else:
                hi_lam = mid_lam
        lam_star = hi_lam
        chosen_block_freqs, _ = _eval_blocks_at_lambda(lam_star)

    freqs_dict: Dict[str, float] = {}
    times_dict: Dict[str, float] = {}
    energies_dict: Dict[str, float] = {}
    layer_t_ms = 0.0
    layer_e_j = 0.0
    max_res_w = 0.0

    for blk, f_b in zip(blocks, chosen_block_freqs):
        for name in blk:
            op = op_map[name]
            t_op, e_op, _, f_ridge = eval_operator_at_freq(gpu, op, f_b, dtype, temp_c, thermal)
            freqs_dict[name] = f_b
            times_dict[name] = t_op * n_layers
            energies_dict[name] = e_op * n_layers
            layer_t_ms += t_op
            layer_e_j += e_op

            if len(blk) == 1 and feasible and (gpu.f_min_mhz + 0.5 < f_b < f_ridge - 0.5):
                marg = _op_marginal_power_wrt_time(gpu, op, f_b, dtype, temp_c, thermal)
                max_res_w = max(max_res_w, abs(marg - lam_star))

    total_time_ms = layer_t_ms * n_layers + switch_overhead_ms
    total_energy_j = layer_e_j * n_layers + e_switch_j

    return OpKKTResult(
        policy=policy_name,
        freqs_mhz=freqs_dict,
        op_times_ms=times_dict,
        op_energies_j=energies_dict,
        layer_compute_time_ms=layer_t_ms,
        total_time_ms=total_time_ms,
        switch_overhead_ms=switch_overhead_ms,
        total_energy_j=total_energy_j,
        joules_per_token=total_energy_j / max(1, n_tokens),
        dual_lambda_w=lam_star,
        max_kkt_residual_w=max_res_w,
        n_switches=n_switches,
        feasible=feasible,
        fusion_blocks=blocks,
    )


def solve_fused_block_op_kkt_dvfs(
    gpu: GPUSpec,
    ops: Sequence[OperatorWorkload],
    deadline_ms: float,
    n_layers: int = 80,
    n_tokens: int = 1,
    dtype: Literal["fp8", "bf16"] = "fp8",
    temp_c: float = 65.0,
    thermal: ThermalSpec = H100_THERMAL,
    switch_latency_us: float = 0.0,
) -> OpKKTResult:
    """
    Fused Block-Level `Op-KKT-DVFS`: co-optimizes over contiguous operator fusion partitions
    (G=4 per-op, G=2 compute-vs-memory, G=1 uniform step) including PLL switching latency.
    """
    candidates: List[Tuple[str, Tuple[Tuple[str, ...], ...]]] = [
        ("fused_G4_per_op", (("QKV",), ("Attn",), ("FFN",), ("Norm/Comm",))),
        ("fused_G2_compute_mem", (("QKV", "FFN"), ("Attn", "Norm/Comm"))),
        ("fused_G1_uniform_step", (("QKV", "Attn", "FFN", "Norm/Comm"),)),
    ]
    results = [
        solve_op_kkt_dvfs(
            gpu, ops, deadline_ms, n_layers=n_layers, n_tokens=n_tokens, dtype=dtype,
            temp_c=temp_c, thermal=thermal, switch_latency_us=switch_latency_us,
            fusion_blocks=blks, policy_name=name,
        )
        for name, blks in candidates
    ]
    feasible_res = [r for r in results if r.feasible]
    if feasible_res:
        return min(feasible_res, key=lambda r: r.total_energy_j)
    return min(results, key=lambda r: r.total_time_ms)


def sweep_switching_latency_crossover(
    gpu: GPUSpec = H100_SXM,
    model: LLMModelSpec = LLAMA3_70B_FP8,
    batch_size: int = 64,
    tokens_per_seq: int = 1,
    avg_kv_len: int = 2048,
    phase: Literal["decode", "prefill"] = "decode",
    tp_degree: int = 1,
    deadline_slack_factor: float = 1.08,
    switch_latencies_us: Sequence[float] = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 250.0),
) -> Dict[str, object]:
    """
    Sweep hardware PLL switching latency delta_t_switch and find the exact crossover
    where naive per-layer Op-KKT-DVFS loses to (or becomes infeasible vs.) Fused Block-Level
    and Uniform Step DVFS.
    """
    ops = build_transformer_layer_operators(
        model, batch_size, tokens_per_seq, avg_kv_len, phase=phase, tp_degree=tp_degree
    )
    n_tokens = batch_size * tokens_per_seq

    max_layer_t = 0.0
    max_layer_e = 0.0
    for op in ops:
        t_op, e_op, _, _ = eval_operator_at_freq(gpu, op, gpu.f_max_mhz, dtype=model.dtype)
        max_layer_t += t_op
        max_layer_e += e_op
    max_total_t_ms = max_layer_t * model.n_layers
    max_total_e_j = max_layer_e * model.n_layers
    deadline_ms = max_total_t_ms * deadline_slack_factor

    unif_res = solve_op_kkt_dvfs(
        gpu, ops, deadline_ms, n_layers=model.n_layers, n_tokens=n_tokens,
        dtype=model.dtype, switch_latency_us=0.0,
        fusion_blocks=(("QKV", "Attn", "FFN", "Norm/Comm"),),
        policy_name="uniform_step_dvfs",
    )

    rows: List[Dict[str, object]] = []
    for sw_us in switch_latencies_us:
        naive_res = solve_op_kkt_dvfs(
            gpu, ops, deadline_ms, n_layers=model.n_layers, n_tokens=n_tokens,
            dtype=model.dtype, switch_latency_us=sw_us,
            fusion_blocks=None, policy_name="naive_per_layer_op_kkt",
        )
        fused_res = solve_fused_block_op_kkt_dvfs(
            gpu, ops, deadline_ms, n_layers=model.n_layers, n_tokens=n_tokens,
            dtype=model.dtype, switch_latency_us=sw_us,
        )
        rows.append({
            "switch_latency_us": sw_us,
            "naive_feasible": naive_res.feasible,
            "naive_j_per_tok": round(naive_res.joules_per_token, 6),
            "naive_total_ms": round(naive_res.total_time_ms, 3),
            "naive_vs_uniform_pct": round(100.0 * (naive_res.joules_per_token / unif_res.joules_per_token - 1.0), 3),
            "fused_selected": fused_res.policy,
            "fused_feasible": fused_res.feasible,
            "fused_j_per_tok": round(fused_res.joules_per_token, 6),
            "fused_vs_max_savings_pct": round(100.0 * (1.0 - fused_res.joules_per_token / (max_total_e_j / n_tokens)), 3),
            "fused_vs_uniform_savings_pct": round(100.0 * (1.0 - fused_res.joules_per_token / unif_res.joules_per_token), 3),
        })

    # Exact bisection for crossover delta_t_switch* where naive_per_layer >= uniform_step (or infeasible)
    lo, hi = 0.0, 250.0
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        r = solve_op_kkt_dvfs(
            gpu, ops, deadline_ms, n_layers=model.n_layers, n_tokens=n_tokens,
            dtype=model.dtype, switch_latency_us=mid, fusion_blocks=None,
        )
        if r.feasible and r.total_energy_j < unif_res.total_energy_j:
            lo = mid
        else:
            hi = mid
    crossover_us = hi

    op_0 = solve_op_kkt_dvfs(
        gpu, ops, deadline_ms, n_layers=model.n_layers, n_tokens=n_tokens,
        dtype=model.dtype, switch_latency_us=0.0, fusion_blocks=None,
    )

    return {
        "phase": phase,
        "batch_size": batch_size,
        "tokens_per_seq": tokens_per_seq,
        "avg_kv_len": avg_kv_len,
        "tp_degree": tp_degree,
        "layer_time_max_clock_us": round(max_layer_t * 1000.0, 2),
        "deadline_ms": round(deadline_ms, 3),
        "max_clock_j_per_tok": round(max_total_e_j / n_tokens, 6),
        "uniform_dvfs_j_per_tok": round(unif_res.joules_per_token, 6),
        "uniform_dvfs_freq_mhz": round(unif_res.freqs_mhz["FFN"], 1),
        "op_kkt_zero_switch_j_per_tok": round(op_0.joules_per_token, 6),
        "op_kkt_zero_switch_freqs_mhz": {k: round(v, 1) for k, v in op_0.freqs_mhz.items()},
        "op_kkt_zero_switch_lambda_w": round(op_0.dual_lambda_w, 3),
        "op_kkt_zero_switch_max_residual_w": op_0.max_kkt_residual_w,
        "op_kkt_gain_over_uniform_pct": round(100.0 * (1.0 - op_0.joules_per_token / unif_res.joules_per_token), 3),
        "op_kkt_gain_over_max_clock_pct": round(100.0 * (1.0 - op_0.joules_per_token / (max_total_e_j / n_tokens)), 3),
        "crossover_switch_latency_us": round(crossover_us, 3),
        "sweep": rows,
    }
