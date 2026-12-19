"""End-to-end hardware-to-API $/1M-token roofline TCO model.

Couples MFU, KV-cache concurrency, quantization (BF16/FP8/FP4), power PUE, and 3-year CapEx
depreciation. Compares 2 novel algorithms (`Coupled-Roofline-TCO-Optimizer` and
`Disaggregated-PD-Quant-TCO-Planner`) against 3 falsified dead-end baselines
(`D1: PeakFLOPS-Naive-Pricing`, `D2: Unquantized-BF16-Colocated-FixedBatch`,
`D3: ZeroOpEx-CapExOnly-Model`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


HOURS_3_YEARS = 3 * 365 * 24  # 26,280 hours


@dataclass(frozen=True)
class HardwareNode:
    name: str
    num_gpus: int
    hbm_gb_per_gpu: float
    hbm_bw_tb_s_per_gpu: float
    bf16_tflops_per_gpu: float
    fp8_tflops_per_gpu: float
    fp4_tflops_per_gpu: float
    node_capex_usd: float
    node_power_kw: float
    pue: float
    electricity_usd_per_kwh: float = 0.10
    colo_usd_per_kw_hr: float = 0.045
    effective_util: float = 0.65


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    total_params_b: float
    active_params_b: float
    kv_kb_per_tok_bf16: float
    input_len: int
    output_len: int
    tpot_slo_ms: float
    supports_fp4: bool = True


@dataclass(frozen=True)
class TcoResult:
    policy: str
    workload: str
    blended_usd_per_1m: float
    input_usd_per_1m: float
    output_usd_per_1m: float
    hourly_node_usd: float
    capex_hr_usd: float
    power_hr_usd: float
    colo_hr_usd: float
    decode_tps: float
    prefill_tps: float
    batch_concurrency: int
    quant_cfg: str
    prefill_node_share: float


def compute_hourly_node_tco(hw: HardwareNode, include_opex: bool = True) -> Tuple[float, float, float, float]:
    """Exact 3-year depreciation + PUE-amplified power + colocation OpEx per billable hour."""
    capex_hr = hw.node_capex_usd / (HOURS_3_YEARS * hw.effective_util)
    if not include_opex:
        return capex_hr, capex_hr, 0.0, 0.0
    power_hr = (hw.node_power_kw * hw.pue * hw.electricity_usd_per_kwh) / hw.effective_util
    colo_hr = (hw.node_power_kw * hw.colo_usd_per_kw_hr) / hw.effective_util
    return capex_hr + power_hr + colo_hr, capex_hr, power_hr, colo_hr


def _quant_bytes_and_tflops(hw: HardwareNode, w_fmt: str) -> Tuple[float, float]:
    if w_fmt == "BF16":
        return 2.0, hw.bf16_tflops_per_gpu
    if w_fmt == "FP8":
        return 1.0, hw.fp8_tflops_per_gpu
    if w_fmt == "FP4":
        return 0.5, hw.fp4_tflops_per_gpu
    raise ValueError(f"Unknown weight format: {w_fmt}")


def _kv_bytes_factor(kv_fmt: str) -> float:
    return 1.0 if kv_fmt == "BF16" else 0.5


def _eval_config(
    hw: HardwareNode,
    wl: WorkloadSpec,
    w_fmt: str,
    kv_fmt: str,
    disaggregated: bool,
    fixed_batch: int | None = None,
) -> TcoResult | None:
    total_hr, capex_hr, power_hr, colo_hr = compute_hourly_node_tco(hw, include_opex=True)
    w_bytes, tflops_per_gpu = _quant_bytes_and_tflops(hw, w_fmt)
    kv_scale = _kv_bytes_factor(kv_fmt)

    total_hbm_gb = hw.num_gpus * hw.hbm_gb_per_gpu
    weight_gb = wl.total_params_b * w_bytes
    usable_hbm_gb = total_hbm_gb * 0.88 - weight_gb
    if usable_hbm_gb <= 4.0:
        return None

    ctx_len = wl.input_len + wl.output_len
    kv_gb_per_req = (wl.kv_kb_per_tok_bf16 * kv_scale * ctx_len) / (1024.0 * 1024.0)
    b_max = max(1, int(usable_hbm_gb // kv_gb_per_req))

    # Effective MFU & HBM BW efficiency (disaggregated avoids prefill-decode interference)
    prefill_mfu = 0.56 if disaggregated else 0.42
    decode_mfu = 0.44 if disaggregated else 0.34
    hbm_eff = 0.78 if disaggregated else 0.66
    comm_overhead_ms = 0.9 if disaggregated else 2.2

    node_tflops_prefill = hw.num_gpus * tflops_per_gpu * prefill_mfu
    node_tflops_decode = hw.num_gpus * tflops_per_gpu * decode_mfu
    node_bw_gb_s = hw.num_gpus * hw.hbm_bw_tb_s_per_gpu * 1000.0 * hbm_eff

    # Prefill throughput (tok/s): 2 * active_params FLOPs per token
    prefill_tps = (node_tflops_prefill * 1e12) / (2.0 * wl.active_params_b * 1e9)

    # Decode roofline step time at concurrency B
    active_w_gb = wl.active_params_b * w_bytes
    avg_kv_len = wl.input_len + 0.5 * wl.output_len
    kv_read_gb_per_req = (wl.kv_kb_per_tok_bf16 * kv_scale * avg_kv_len) / (1024.0 * 1024.0)

    def step_time_ms(b: int) -> float:
        t_comp_ms = (2.0 * wl.active_params_b * 1e9 * b) / (node_tflops_decode * 1e12) * 1000.0
        t_bw_ms = (active_w_gb + b * kv_read_gb_per_req) / node_bw_gb_s * 1000.0
        return max(t_comp_ms, t_bw_ms) + comm_overhead_ms

    if fixed_batch is not None:
        best_b = min(b_max, fixed_batch)
    else:
        # Find highest concurrency B <= b_max satisfying TPOT SLO
        best_b = 1
        for b in range(1, min(b_max, 1024) + 1):
            if step_time_ms(b) <= wl.tpot_slo_ms:
                best_b = b
            else:
                break

    t_step = step_time_ms(best_b)
    decode_tps = best_b / (t_step / 1000.0)

    # Node time split / disaggregated pool ratio to match input:output token ratio
    sec_per_req_p = wl.input_len / prefill_tps
    sec_per_req_d = wl.output_len / decode_tps
    p_share = sec_per_req_p / (sec_per_req_p + sec_per_req_d)

    # $/1M tokens: exact cost conservation over 1M input + output tokens
    usd_per_sec = total_hr / 3600.0
    in_usd_1m = (usd_per_sec / prefill_tps) * 1e6
    out_usd_1m = (usd_per_sec / decode_tps) * 1e6
    in_frac = wl.input_len / (wl.input_len + wl.output_len)
    out_frac = wl.output_len / (wl.input_len + wl.output_len)
    blended_usd_1m = in_frac * in_usd_1m + out_frac * out_usd_1m

    return TcoResult(
        policy="",
        workload=wl.name,
        blended_usd_per_1m=blended_usd_1m,
        input_usd_per_1m=in_usd_1m,
        output_usd_per_1m=out_usd_1m,
        hourly_node_usd=total_hr,
        capex_hr_usd=capex_hr,
        power_hr_usd=power_hr,
        colo_hr_usd=colo_hr,
        decode_tps=decode_tps,
        prefill_tps=prefill_tps,
        batch_concurrency=best_b,
        quant_cfg=f"{w_fmt}-W/{kv_fmt}-KV",
        prefill_node_share=p_share,
    )


def run_coupled_roofline_tco_opt(hw: HardwareNode, wl: WorkloadSpec) -> TcoResult:
    """Novel Algorithm 1: joint quantization + KV concurrency roofline TCO optimizer (colocated)."""
    w_opts = ["BF16", "FP8", "FP4"] if wl.supports_fp4 else ["BF16", "FP8"]
    kv_opts = ["BF16", "FP8"]
    best: TcoResult | None = None
    for wf in w_opts:
        for kvf in kv_opts:
            cand = _eval_config(hw, wl, wf, kvf, disaggregated=False)
            if cand is not None and (best is None or cand.blended_usd_per_1m < best.blended_usd_per_1m):
                best = cand
    assert best is not None
    return TcoResult(**{**best.__dict__, "policy": "Coupled-Roofline-TCO-Optimizer"})


def run_disaggregated_pd_tco_planner(hw: HardwareNode, wl: WorkloadSpec) -> TcoResult:
    """Novel Algorithm 2: disaggregated Prefill:Decode pool + quantization TCO planner."""
    w_opts = ["BF16", "FP8", "FP4"] if wl.supports_fp4 else ["BF16", "FP8"]
    kv_opts = ["BF16", "FP8"]
    best: TcoResult | None = None
    for wf in w_opts:
        for kvf in kv_opts:
            cand = _eval_config(hw, wl, wf, kvf, disaggregated=True)
            if cand is not None and (best is None or cand.blended_usd_per_1m < best.blended_usd_per_1m):
                best = cand
    assert best is not None
    return TcoResult(**{**best.__dict__, "policy": "Disaggregated-PD-Quant-TCO-Planner"})


def run_d1_peak_flops_naive(hw: HardwareNode, wl: WorkloadSpec) -> TcoResult:
    """Dead End D1: naive 100% MFU peak-FLOPS pricing ignoring HBM BW, KV capacity, and PUE."""
    capex_hr, _, _, _ = compute_hourly_node_tco(hw, include_opex=False)
    peak_tflops = hw.num_gpus * (hw.fp4_tflops_per_gpu if wl.supports_fp4 else hw.fp8_tflops_per_gpu)
    # Assumes 100% MFU for both prefill and decode (completely ignores decode HBM BW wall)
    naive_tps = (peak_tflops * 1e12) / (2.0 * wl.active_params_b * 1e9)
    usd_per_sec = capex_hr / 3600.0
    naive_usd_1m = (usd_per_sec / naive_tps) * 1e6
    return TcoResult(
        policy="D1: PeakFLOPS-Naive-Pricing",
        workload=wl.name,
        blended_usd_per_1m=naive_usd_1m,
        input_usd_per_1m=naive_usd_1m,
        output_usd_per_1m=naive_usd_1m,
        hourly_node_usd=capex_hr,
        capex_hr_usd=capex_hr,
        power_hr_usd=0.0,
        colo_hr_usd=0.0,
        decode_tps=naive_tps,
        prefill_tps=naive_tps,
        batch_concurrency=1024,
        quant_cfg="Peak-100%-MFU",
        prefill_node_share=0.5,
    )


def run_d2_bf16_colocated_fixed_batch(hw: HardwareNode, wl: WorkloadSpec) -> TcoResult:
    """Dead End D2: unquantized BF16 colocated serving at low fixed batch B=16."""
    res = _eval_config(hw, wl, "BF16", "BF16", disaggregated=False, fixed_batch=16)
    assert res is not None
    return TcoResult(**{**res.__dict__, "policy": "D2: Unquantized-BF16-Colocated-FixedBatch"})


def run_d3_capex_only_zero_opex(hw: HardwareNode, wl: WorkloadSpec) -> TcoResult:
    """Dead End D3: omits power*PUE and colocation OpEx from hourly TCO."""
    full = run_coupled_roofline_tco_opt(hw, wl)
    capex_hr, _, _, _ = compute_hourly_node_tco(hw, include_opex=False)
    scale = capex_hr / full.hourly_node_usd
    return TcoResult(
        policy="D3: ZeroOpEx-CapExOnly-Model",
        workload=wl.name,
        blended_usd_per_1m=full.blended_usd_per_1m * scale,
        input_usd_per_1m=full.input_usd_per_1m * scale,
        output_usd_per_1m=full.output_usd_per_1m * scale,
        hourly_node_usd=capex_hr,
        capex_hr_usd=capex_hr,
        power_hr_usd=0.0,
        colo_hr_usd=0.0,
        decode_tps=full.decode_tps,
        prefill_tps=full.prefill_tps,
        batch_concurrency=full.batch_concurrency,
        quant_cfg=full.quant_cfg,
        prefill_node_share=full.prefill_node_share,
    )


def get_default_hardware() -> HardwareNode:
    return HardwareNode(
        name="B200-HGX-8x-DLC",
        num_gpus=8,
        hbm_gb_per_gpu=192.0,
        hbm_bw_tb_s_per_gpu=8.0,
        bf16_tflops_per_gpu=2250.0,
        fp8_tflops_per_gpu=4500.0,
        fp4_tflops_per_gpu=9000.0,
        node_capex_usd=460_000.0,
        node_power_kw=14.3,
        pue=1.10,
        electricity_usd_per_kwh=0.14,
        colo_usd_per_kw_hr=0.08,
        effective_util=0.65,
    )


def get_workloads() -> List[WorkloadSpec]:
    return [
        WorkloadSpec("Llama-70B-Dense-8K-Chat", 70.0, 70.0, 320.0, 4096, 1024, 35.0, True),
        WorkloadSpec("Frontier-405B-Dense-16K-Code", 405.0, 405.0, 512.0, 8192, 2048, 45.0, True),
        WorkloadSpec("DeepSeek-671B-MoE-32K-Reason", 671.0, 37.0, 70.0, 8192, 4096, 30.0, True),
    ]


def verify_tco_accounting_identities() -> Dict[str, float]:
    hw = get_default_hardware()
    max_hr_err = 0.0
    max_blend_err = 0.0
    for wl in get_workloads():
        for res in (run_coupled_roofline_tco_opt(hw, wl), run_disaggregated_pd_tco_planner(hw, wl)):
            hr_err = abs(res.hourly_node_usd - (res.capex_hr_usd + res.power_hr_usd + res.colo_hr_usd))
            in_f = wl.input_len / (wl.input_len + wl.output_len)
            out_f = wl.output_len / (wl.input_len + wl.output_len)
            blend_err = abs(res.blended_usd_per_1m - (in_f * res.input_usd_per_1m + out_f * res.output_usd_per_1m))
            max_hr_err = max(max_hr_err, hr_err)
            max_blend_err = max(max_blend_err, blend_err)
    return {"max_hr_err": max_hr_err, "max_blend_err": max_blend_err}


def run_all_benchmarks() -> List[Dict[str, TcoResult]]:
    hw = get_default_hardware()
    rows = []
    for wl in get_workloads():
        rows.append(
            {
                "workload": wl.name,
                "alg1": run_coupled_roofline_tco_opt(hw, wl),
                "alg2": run_disaggregated_pd_tco_planner(hw, wl),
                "d1": run_d1_peak_flops_naive(hw, wl),
                "d2": run_d2_bf16_colocated_fixed_batch(hw, wl),
                "d3": run_d3_capex_only_zero_opex(hw, wl),
            }
        )
    return rows
