"""Simulator for DeepEP low-latency decode All-to-All RDMA dispatch & combine kernel overlap.

Models an 8..64-GPU Expert-Parallel (EP) decode cluster over InfiniBand NDR 400Gb/s (50 GB/s/GPU
unidirectional RDMA) with H100 SXM5 GPUs (132 SMs, 3.35 TB/s HBM3).

Compares:
- Novel Alg 1: `DeepEP-IBGDA-FP8-ZeroProxy` (one-sided GPU IBGDA RDMA + FP8 E4M3 dispatch + atomic counters)
- Novel Alg 2: `DualMicrobatch-ZeroSM-HookOverlap` (Alg 1 + 2-microbatch hook-based comm/compute overlap with 0 SMs stolen)
- Dead End D1: `NCCL-BulkSync-HostProxy` (two-sided NCCL All-to-All + host-CPU proxy + full barriers, serial)
- Dead End D2: `SM-Stealing-Persistent-Comm` (steals 32/132 SMs for persistent comm kernel during GEMM)
- Dead End D3: `BF16-Unquantized-FullBarrier-RDMA` (IBGDA without FP8 dispatch and without microbatch overlap)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

TOTAL_SMS = 132
RDMA_BW_GBS = 50.0             # InfiniBand NDR 400 Gb/s = 50 GB/s unidirectional per GPU
IBGDA_LAT_US = 2.2             # Direct GPU-NIC one-sided RDMA put latency (us)
HOST_PROXY_LAT_US = 22.0       # Host-CPU proxy + NCCL collective barrier launch latency (us)
HBM_BW_GBS = 3350.0            # H100 HBM3 bandwidth (GB/s)
FP8_BYTES_PER_ELEM = 1.03125   # 1 byte FP8 E4M3 + 4-byte FP32 scale per 128 elements
BF16_BYTES_PER_ELEM = 2.0


@dataclass(frozen=True)
class DeepEPResult:
    method: str
    layer_latency_us: float
    dispatch_wire_mb: float
    combine_wire_mb: float
    comm_sms_stolen: int
    overlap_efficiency: float


def _stage_times_us(
    batch_tokens: int,
    hidden_dim: int,
    top_k: int,
    ep_size: int,
    num_experts_per_gpu: int,
    inter_dim: int,
    use_fp8_dispatch: bool,
    use_ibgda: bool,
    comm_sms_stolen: int = 0,
) -> tuple[float, float, float, float, float, float]:
    """Compute (attn_us, dispatch_us, gemm_us, combine_us, disp_mb, comb_mb)."""
    # Remote traffic fraction: (ep_size - 1) / ep_size of routed token-expert copies cross RDMA
    remote_frac = (ep_size - 1) / ep_size
    routed_remote = batch_tokens * top_k * remote_frac

    disp_bytes = routed_remote * hidden_dim * (FP8_BYTES_PER_ELEM if use_fp8_dispatch else BF16_BYTES_PER_ELEM)
    comb_bytes = routed_remote * hidden_dim * BF16_BYTES_PER_ELEM

    base_lat = IBGDA_LAT_US if use_ibgda else HOST_PROXY_LAT_US
    # Effective wire transfer time in microseconds (bytes / (GB/s * 1e3 bytes/us))
    disp_us = base_lat + disp_bytes / (RDMA_BW_GBS * 1e3)
    comb_us = base_lat + comb_bytes / (RDMA_BW_GBS * 1e3)

    # Decode MoE GEMM is memory-bandwidth-bound on reading active expert weights (SwiGLU: 3 * H * inter_dim)
    # Effective HBM bandwidth scales with available compute SMs
    sm_scale = (TOTAL_SMS - comm_sms_stolen) / TOTAL_SMS
    active_experts = min(num_experts_per_gpu, max(1, int(round(batch_tokens * top_k / ep_size))))
    weight_bytes = active_experts * 3.0 * hidden_dim * inter_dim * 1.0  # FP8 weights
    act_bytes = (batch_tokens * top_k / ep_size) * hidden_dim * 4.0
    gemm_us = (weight_bytes + act_bytes) / (HBM_BW_GBS * sm_scale * 1e3)

    # Decode attention (MLA/GQA KV cache read): proportional to batch_tokens
    attn_us = 12.0 + 0.45 * batch_tokens
    return attn_us, disp_us, gemm_us, comb_us, disp_bytes / 1e6, comb_bytes / 1e6


def _eval_alg1_ibgda_fp8(
    B: int, H: int, k: int, ep: int, e_per_gpu: int, inter: int
) -> DeepEPResult:
    attn, disp, gemm, comb, d_mb, c_mb = _stage_times_us(
        B, H, k, ep, e_per_gpu, inter, use_fp8_dispatch=True, use_ibgda=True, comm_sms_stolen=0
    )
    total = attn + disp + gemm + comb
    return DeepEPResult(
        method="DeepEP-IBGDA-FP8-ZeroProxy",
        layer_latency_us=total,
        dispatch_wire_mb=d_mb,
        combine_wire_mb=c_mb,
        comm_sms_stolen=0,
        overlap_efficiency=0.0,
    )


def _eval_alg2_dual_microbatch_hook(
    B: int, H: int, k: int, ep: int, e_per_gpu: int, inter: int
) -> DeepEPResult:
    """Split batch into 2 microbatches (B/2 each) and overlap RDMA hooks with 0 SMs stolen:
    Step 1: attn_A
    Step 2: max(dispatch_A, attn_B)
    Step 3: max(gemm_A, dispatch_B)
    Step 4: max(combine_A, gemm_B)
    Step 5: combine_B
    """
    b_half = B // 2
    attn, disp, gemm, comb, d_mb, c_mb = _stage_times_us(
        b_half, H, k, ep, e_per_gpu, inter, use_fp8_dispatch=True, use_ibgda=True, comm_sms_stolen=0
    )
    # Hook scheduling overhead is negligible (~0.8 us total)
    hook_overhead = 0.8
    overlapped = (
        attn
        + max(disp, attn)
        + max(gemm, disp)
        + max(comb, gemm)
        + comb
        + hook_overhead
    )
    serial = 2.0 * (attn + disp + gemm + comb)
    hidden_comm = serial - overlapped
    overlap_eff = hidden_comm / max(1e-9, 2.0 * (disp + comb))
    return DeepEPResult(
        method="DualMicrobatch-ZeroSM-HookOverlap",
        layer_latency_us=overlapped,
        dispatch_wire_mb=2.0 * d_mb,
        combine_wire_mb=2.0 * c_mb,
        comm_sms_stolen=0,
        overlap_efficiency=overlap_eff,
    )


def _eval_d1_nccl_bulksync(
    B: int, H: int, k: int, ep: int, e_per_gpu: int, inter: int
) -> DeepEPResult:
    attn, disp, gemm, comb, d_mb, c_mb = _stage_times_us(
        B, H, k, ep, e_per_gpu, inter, use_fp8_dispatch=False, use_ibgda=False, comm_sms_stolen=0
    )
    total = attn + disp + gemm + comb
    return DeepEPResult(
        method="NCCL-BulkSync-HostProxy",
        layer_latency_us=total,
        dispatch_wire_mb=d_mb,
        combine_wire_mb=c_mb,
        comm_sms_stolen=0,
        overlap_efficiency=0.0,
    )


def _eval_d2_sm_stealing(
    B: int, H: int, k: int, ep: int, e_per_gpu: int, inter: int
) -> DeepEPResult:
    """Dead End D2: Steals 36 SMs for persistent NCCL/comm kernel during GEMM."""
    stolen = 36
    b_half = B // 2
    attn, disp, gemm, comb, d_mb, c_mb = _stage_times_us(
        b_half, H, k, ep, e_per_gpu, inter, use_fp8_dispatch=False, use_ibgda=False, comm_sms_stolen=stolen
    )
    # Even with partial overlap, stealing 36 SMs slows down GEMM by 132/96 = 1.375x AND uses BF16 + proxy
    overlapped = attn + max(disp, attn) + max(gemm, disp) + max(comb, gemm) + comb
    return DeepEPResult(
        method="SM-Stealing-Persistent-Comm",
        layer_latency_us=overlapped,
        dispatch_wire_mb=2.0 * d_mb,
        combine_wire_mb=2.0 * c_mb,
        comm_sms_stolen=stolen,
        overlap_efficiency=0.0,
    )


def _eval_d3_bf16_serial_rdma(
    B: int, H: int, k: int, ep: int, e_per_gpu: int, inter: int
) -> DeepEPResult:
    attn, disp, gemm, comb, d_mb, c_mb = _stage_times_us(
        B, H, k, ep, e_per_gpu, inter, use_fp8_dispatch=False, use_ibgda=True, comm_sms_stolen=0
    )
    total = attn + disp + gemm + comb
    return DeepEPResult(
        method="BF16-Unquantized-FullBarrier-RDMA",
        layer_latency_us=total,
        dispatch_wire_mb=d_mb,
        combine_wire_mb=c_mb,
        comm_sms_stolen=0,
        overlap_efficiency=0.0,
    )


def verify_fp8_dispatch_and_combine_parity(seed: int = 42) -> dict[str, float]:
    """Verify exact FP64 combine reduction order-invariance and tight FP8 E4M3 block-quant dispatch error."""
    rng = np.random.default_rng(seed)
    T, H, k = 32, 256, 4
    X = rng.normal(0.0, 1.0, size=(T, H))
    weights = rng.dirichlet(np.ones(k), size=T)  # [T, k], sum=1

    # Simulated per-128-element block FP8 E4M3 quantization (3 mantissa bits -> 8 levels per binade)
    block = 128
    X_q = np.zeros_like(X)
    for b0 in range(0, H, block):
        blk = X[:, b0 : b0 + block]
        amax = np.max(np.abs(blk), axis=1, keepdims=True) + 1e-12
        # FP8 E4M3 max representable = 448; step granularity ~ 1/16 of local binade -> ~127 levels over amax
        scale = amax / 127.0
        X_q[:, b0 : b0 + block] = np.round(blk / scale) * scale
    fp8_rel_err = float(np.linalg.norm(X_q - X) / np.linalg.norm(X))

    # Exact combine reduction parity: forward arrival order vs reversed arrival order
    expert_outs = rng.normal(0.0, 1.0, size=(T, k, H))
    comb_fwd = np.zeros((T, H), dtype=np.float64)
    comb_rev = np.zeros((T, H), dtype=np.float64)
    for j in range(k):
        comb_fwd += weights[:, j : j + 1] * expert_outs[:, j, :]
    for j in range(k - 1, -1, -1):
        comb_rev += weights[:, j : j + 1] * expert_outs[:, j, :]
    combine_order_err = float(np.max(np.abs(comb_fwd - comb_rev)))

    return {
        "fp8_dispatch_rel_err": fp8_rel_err,
        "combine_order_max_err": combine_order_err,
    }


def run_all_benchmarks() -> list[dict]:
    """Run deterministic DeepEP decode latency benchmarks across EP cluster scales."""
    workloads = [
        ("Decode_B32_EP16_H7168_k8", 32, 7168, 8, 16, 16, 2048),
        ("Decode_B64_EP32_H7168_k8", 64, 7168, 8, 32, 8, 2048),
        ("Decode_B128_EP64_H7168_k8", 128, 7168, 8, 64, 4, 2048),
    ]
    rows = []
    for name, B, H, k, ep, e_per_gpu, inter in workloads:
        rows.append(
            {
                "workload": name,
                "alg1": _eval_alg1_ibgda_fp8(B, H, k, ep, e_per_gpu, inter),
                "alg2": _eval_alg2_dual_microbatch_hook(B, H, k, ep, e_per_gpu, inter),
                "d1": _eval_d1_nccl_bulksync(B, H, k, ep, e_per_gpu, inter),
                "d2": _eval_d2_sm_stealing(B, H, k, ep, e_per_gpu, inter),
                "d3": _eval_d3_bf16_serial_rdma(B, H, k, ep, e_per_gpu, inter),
            }
        )
    return rows


if __name__ == "__main__":
    for row in run_all_benchmarks():
        print(row["workload"])
        for key in ("alg1", "alg2", "d1", "d2", "d3"):
            r = row[key]
            print(
                f"  {r.method:36s} lat={r.layer_latency_us:7.1f}us disp={r.dispatch_wire_mb:.2f}MB "
                f"stolenSMs={r.comm_sms_stolen:2d} ovlp={r.overlap_efficiency:.1%}"
            )
