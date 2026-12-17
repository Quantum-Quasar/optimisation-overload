"""Exact Analytical KV-Transfer Break-Even & PD Disaggregation Model.

Derives closed-form conditions for:
1. Blocking vs. Layer-Wise Pipelined KV Transfer TTFT (exact two-stage flow-shop identity).
2. Critical Interconnect Bandwidth B_crit(L_in) for complete layer-wise overlap.
3. Colocated Chunked-Prefill Tensor-Core starvation threshold (C <= B_ridge) vs.
   TPOT SLO upper bound C_max(tau_TPOT, B_d).
4. PD Disaggregation vs. Colocated Chunked Prefill goodput & SLO break-even.
5. Optimal P:D pool ratio r*(L_in, L_out) and exact Static-Split Stranding Penalty
   under workload regime shifts.
6. Mooncake Transfer-vs-Recompute Inversion threshold for remote KVCache pools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from hardware_models import (
    GPUS,
    INTERCONNECTS,
    MODELS,
    GPUSpec,
    InterconnectSpec,
    ModelSpec,
    iteration_time_s,
    prefill_flops,
    prefill_time_s,
)


@dataclass(frozen=True)
class KVTransferAnalysis:
    model_key: str
    gpu_key: str
    tp: int
    interconnect_key: str
    prompt_len: int
    kv_size_gb: float
    t_prefill_s: float
    t_xfer_s: float
    t_ttft_blocking_s: float
    t_ttft_pipelined_s: float
    pipelined_overhead_pct: float
    blocking_overhead_pct: float
    b_crit_gbps: float           # Exact effective BW (GB/s) needed to hide transfer
    is_transfer_hidden_pipelined: bool
    transfer_vs_recompute_wins: bool  # True if remote KV fetch < local prefill recompute


def kv_transfer_time_s(model: ModelSpec, interconnect: InterconnectSpec, num_tokens: int) -> float:
    """Pure wire transfer time (seconds) excluding handshake setup."""
    total_bytes = num_tokens * model.kv_bytes_per_token
    return total_bytes / (interconnect.effective_gbps * 1e9)


def ttft_blocking_s(
    gpu: GPUSpec,
    model: ModelSpec,
    tp: int,
    interconnect: InterconnectSpec,
    prompt_len: int,
    prefix_cached: int = 0,
) -> float:
    """Blocking PD TTFT: full prefill completes before KV transfer begins."""
    t_p = prefill_time_s(gpu, model, tp, prompt_len, prefix_cached=prefix_cached)
    t_x = kv_transfer_time_s(model, interconnect, prompt_len)
    return t_p + t_x + interconnect.setup_latency_ms * 1e-3


def ttft_pipelined_s(
    gpu: GPUSpec,
    model: ModelSpec,
    tp: int,
    interconnect: InterconnectSpec,
    prompt_len: int,
    prefix_cached: int = 0,
) -> float:
    """Exact two-stage flow-shop TTFT for layer-wise pipelined KV transfer.

    With N_L identical layers, layer l transfers asynchronously while layer l+1
    runs prefill. Exact makespan across N_L layers is:
        T_pipe = max(T_prefill, T_xfer) + min(T_prefill, T_xfer) / N_L + t_setup
    """
    t_p = prefill_time_s(gpu, model, tp, prompt_len, prefix_cached=prefix_cached)
    t_x = kv_transfer_time_s(model, interconnect, prompt_len)
    n_l = model.num_layers
    return max(t_p, t_x) + (min(t_p, t_x) / n_l) + interconnect.setup_latency_ms * 1e-3


def critical_overlap_bandwidth_gbps(
    gpu: GPUSpec,
    model: ModelSpec,
    tp: int,
    prompt_len: int,
) -> float:
    """Exact effective interconnect bandwidth B_crit (GB/s) above which layer-wise
    pipelined KV transfer is completely hidden behind prefill compute (T_xfer <= T_prefill).

        B_crit(L_in) = (L_in * b_KV) / T_prefill(L_in)
    """
    t_p = prefill_time_s(gpu, model, tp, prompt_len)
    kv_bytes = prompt_len * model.kv_bytes_per_token
    return (kv_bytes / t_p) / 1e9


def analyze_kv_transfer(
    gpu_key: str,
    model_key: str,
    tp: int,
    interconnect_key: str,
    prompt_len: int,
) -> KVTransferAnalysis:
    gpu = GPUS[gpu_key]
    model = MODELS[model_key]
    ic = INTERCONNECTS[interconnect_key]

    kv_gb = (prompt_len * model.kv_bytes_per_token) / 1e9
    t_p = prefill_time_s(gpu, model, tp, prompt_len)
    t_x = kv_transfer_time_s(model, ic, prompt_len)
    t_blk = ttft_blocking_s(gpu, model, tp, ic, prompt_len)
    t_pip = ttft_pipelined_s(gpu, model, tp, ic, prompt_len)
    b_crit = critical_overlap_bandwidth_gbps(gpu, model, tp, prompt_len)

    return KVTransferAnalysis(
        model_key=model_key,
        gpu_key=gpu_key,
        tp=tp,
        interconnect_key=interconnect_key,
        prompt_len=prompt_len,
        kv_size_gb=kv_gb,
        t_prefill_s=t_p,
        t_xfer_s=t_x,
        t_ttft_blocking_s=t_blk,
        t_ttft_pipelined_s=t_pip,
        pipelined_overhead_pct=100.0 * (t_pip - t_p) / t_p,
        blocking_overhead_pct=100.0 * (t_blk - t_p) / t_p,
        b_crit_gbps=b_crit,
        is_transfer_hidden_pipelined=(ic.effective_gbps >= b_crit),
        transfer_vs_recompute_wins=(t_x + ic.setup_latency_ms * 1e-3 < t_p),
    )


def chunked_prefill_max_chunk_for_tpot(
    gpu: GPUSpec,
    model: ModelSpec,
    tp: int,
    tpot_slo_ms: float,
    decode_batch_size: int,
    avg_ctx_len: int,
) -> int:
    """Maximum chunk size C (tokens) that keeps colocated iteration latency <= tpot_slo_ms.
    Returns 0 if decode alone already violates tpot_slo_ms.
    """
    slo_s = tpot_slo_ms * 1e-3
    decode_kv_sum = decode_batch_size * avg_ctx_len
    if iteration_time_s(gpu, model, tp, decode_kv_sum, decode_batch_size, 0, 0) > slo_s:
        return 0
    lo, hi = 0, 16384
    while lo < hi:
        mid = (lo + hi + 1) // 2
        t = iteration_time_s(
            gpu, model, tp,
            decode_kv_tokens_sum=decode_kv_sum,
            decode_batch_size=decode_batch_size,
            prefill_chunk_tokens=mid,
            prefill_ctx_tokens_sum=mid * avg_ctx_len,
        )
        if t <= slo_s:
            lo = mid
        else:
            hi = mid - 1
    return lo


def optimal_pd_ratio(
    gpu: GPUSpec,
    model: ModelSpec,
    tp: int,
    l_in: int,
    l_out: int,
    target_decode_batch: int = 32,
) -> Tuple[float, float, float]:
    """Analytical optimal prefill replica fraction r* = N_P* / (N_P* + N_D*).

    Returns (r_star, prefill_rps_per_replica, decode_rps_per_replica).
    """
    t_p = prefill_time_s(gpu, model, tp, l_in)
    p_rps = 1.0 / t_p

    avg_ctx = l_in + 0.5 * l_out
    t_dec_step = iteration_time_s(
        gpu, model, tp,
        decode_kv_tokens_sum=target_decode_batch * int(avg_ctx),
        decode_batch_size=target_decode_batch,
        prefill_chunk_tokens=0,
        prefill_ctx_tokens_sum=0,
    )
    # One decode replica produces target_decode_batch tokens per t_dec_step seconds
    d_tok_per_s = target_decode_batch / t_dec_step
    d_rps = d_tok_per_s / l_out

    # Balance: N_P * p_rps = N_D * d_rps  =>  r* = d_rps / (p_rps + d_rps)
    r_star = d_rps / (p_rps + d_rps)
    return r_star, p_rps, d_rps


def static_split_efficiency(fixed_r: float, true_r_star: float) -> float:
    """Exact cluster utilization efficiency of a static prefill fraction `fixed_r`
    when the active workload requires `true_r_star`.

    Derived from:
        Throughput(r) = N * min(r * p_rps, (1 - r) * d_rps)
        Throughput(r*) = N * r* * p_rps = N * (1 - r*) * d_rps
        Efficiency = min(r / r*, (1 - r) / (1 - r*))
    Stranding loss = 1 - Efficiency.
    """
    if true_r_star <= 0.0 or true_r_star >= 1.0:
        return 0.0
    return min(fixed_r / true_r_star, (1.0 - fixed_r) / (1.0 - true_r_star))


def pd_vs_chunked_prefill_breakeven(
    gpu_key: str,
    model_key: str,
    tp: int,
    interconnect_key: str,
    l_in: int,
    l_out: int,
    ttft_slo_s: float,
    tpot_slo_ms: float,
    pipelined: bool = True,
    decode_batch: int = 32,
) -> Dict[str, float | bool]:
    """Closed-form comparison of PD Disaggregation vs. Colocated Chunked Prefill
    at a single operating point (L_in, L_out, SLOs).

    PD beats Chunked Prefill on steady-state SLO-compliant throughput per replica when:
      1. PD meets TTFT SLO: T_TTFT_PD(L_in, B_net) <= ttft_slo_s
      2. PD meets TPOT SLO: T_dec(B_d) <= tpot_slo_ms
      3. PD cluster RPS/replica (at matched r*) exceeds Chunked-Prefill RPS/replica
         subject to C <= C_max(tpot_slo_ms, B_d).
    """
    gpu = GPUS[gpu_key]
    model = MODELS[model_key]
    ic = INTERCONNECTS[interconnect_key]

    t_ttft_pd = (
        ttft_pipelined_s(gpu, model, tp, ic, l_in)
        if pipelined
        else ttft_blocking_s(gpu, model, tp, ic, l_in)
    )
    avg_ctx = int(l_in + 0.5 * l_out)
    t_dec_pd_ms = iteration_time_s(
        gpu, model, tp,
        decode_kv_tokens_sum=decode_batch * avg_ctx,
        decode_batch_size=decode_batch,
        prefill_chunk_tokens=0,
    ) * 1e3

    r_star, p_rps, d_rps = optimal_pd_ratio(gpu, model, tp, l_in, l_out, target_decode_batch=decode_batch)
    pd_rps_per_replica = r_star * p_rps  # == (1 - r_star) * d_rps
    pd_meets_slo = (t_ttft_pd <= ttft_slo_s) and (t_dec_pd_ms <= tpot_slo_ms)

    # Colocated chunked prefill max chunk that still satisfies TPOT SLO
    c_max = chunked_prefill_max_chunk_for_tpot(gpu, model, tp, tpot_slo_ms, decode_batch, avg_ctx)
    if c_max == 0:
        cp_rps_per_replica = 0.0
        cp_ttft_s = float("inf")
        cp_meets_slo = False
    else:
        t_iter_cp = iteration_time_s(
            gpu, model, tp,
            decode_kv_tokens_sum=decode_batch * avg_ctx,
            decode_batch_size=decode_batch,
            prefill_chunk_tokens=c_max,
            prefill_ctx_tokens_sum=c_max * avg_ctx,
        )
        # In each iteration of length t_iter_cp, replica processes c_max prefill tokens
        # and decode_batch decode tokens.
        cp_p_rps = (c_max / t_iter_cp) / l_in
        cp_d_rps = (decode_batch / t_iter_cp) / l_out
        cp_rps_per_replica = min(cp_p_rps, cp_d_rps)
        # Single-request TTFT under chunked prefill: ceil(L_in / c_max) iterations
        n_chunks = (l_in + c_max - 1) // c_max
        cp_ttft_s = n_chunks * t_iter_cp
        cp_meets_slo = (cp_ttft_s <= ttft_slo_s)

    pd_effective_rps = pd_rps_per_replica if pd_meets_slo else 0.0
    cp_effective_rps = cp_rps_per_replica if cp_meets_slo else 0.0

    return {
        "l_in": l_in,
        "l_out": l_out,
        "r_star": round(r_star, 4),
        "pd_ttft_s": round(t_ttft_pd, 4),
        "pd_tpot_ms": round(t_dec_pd_ms, 2),
        "pd_meets_slo": pd_meets_slo,
        "pd_rps_per_replica": round(pd_rps_per_replica, 4),
        "cp_c_max": c_max,
        "cp_ttft_s": round(cp_ttft_s, 4) if cp_ttft_s < 1e9 else float("inf"),
        "cp_meets_slo": cp_meets_slo,
        "cp_rps_per_replica": round(cp_rps_per_replica, 4),
        "pd_beats_cp": pd_effective_rps > cp_effective_rps,
        "pd_speedup_vs_cp": (
            round(pd_effective_rps / cp_effective_rps, 3)
            if cp_effective_rps > 0
            else (float("inf") if pd_effective_rps > 0 else 0.0)
        ),
    }


def print_summary_tables() -> None:
    print("=== 1. KV-Transfer Break-Even: GQA vs. MLA across Interconnects (H100 TP=2) ===")
    header = (
        f"{'Model':<22} {'Link':<12} {'L_in':>6} {'KV(GB)':>7} "
        f"{'T_p(s)':>7} {'T_x(s)':>7} {'Blk(s)':>7} {'Pipe(s)':>7} "
        f"{'B_crit':>8} {'Hidden?':>7}"
    )
    print(header)
    print("-" * len(header))
    for m_key in ["llama3_70b_gqa_bf16", "llama3_70b_gqa_fp8", "deepseek_v3_mla_fp8"]:
        for ic_key in ["eth_100g", "ib_400g", "nvlink_900g"]:
            for l_in in [1024, 8192, 32768, 65536]:
                res = analyze_kv_transfer("H100", m_key, tp=2, interconnect_key=ic_key, prompt_len=l_in)
                print(
                    f"{m_key:<22} {ic_key:<12} {l_in:>6} {res.kv_size_gb:>7.2f} "
                    f"{res.t_prefill_s:>7.3f} {res.t_xfer_s:>7.3f} "
                    f"{res.t_ttft_blocking_s:>7.3f} {res.t_ttft_pipelined_s:>7.3f} "
                    f"{res.b_crit_gbps:>7.1f}G {str(res.is_transfer_hidden_pipelined):>7}"
                )

    print("\n=== 2. Optimal P:D Ratio r* & Static-Split Stranding Penalty (Llama-3.1-70B FP8, H100 TP=2) ===")
    regimes = [
        ("Chat (512 -> 256)", 512, 256),
        ("Long-Ctx RAG (16K -> 128)", 16384, 128),
        ("Long-Ctx RAG (32K -> 128)", 32768, 128),
        ("Reasoning/Code (1K -> 2048)", 1024, 2048),
    ]
    r_stars: Dict[str, float] = {}
    for name, lin, lout in regimes:
        r_star, p_rps, d_rps = optimal_pd_ratio(GPUS["H100"], MODELS["llama3_70b_gqa_fp8"], tp=2, l_in=lin, l_out=lout)
        r_stars[name] = r_star
        eff_50_50 = static_split_efficiency(0.50, r_star)
        print(
            f"{name:<28} | r* = {r_star:.3f} (P_rps={p_rps:.2f}, D_rps={d_rps:.2f}) | "
            f"Static 4:4 eff = {eff_50_50*100:5.1f}% (stranding {(1-eff_50_50)*100:4.1f}%)"
        )

    print("\n=== 3. Tensor-Core Ridge Point B_ridge (Chunk Starvation Threshold) ===")
    for g_key, g in GPUS.items():
        for dt, bw in [("bf16", 2.0), ("fp8", 1.0)]:
            print(f"{g.name:<16} {dt.upper():<4}: B_ridge = {g.ridge_tokens(dt, bw):.1f} tokens")


if __name__ == "__main__":
    print_summary_tables()
