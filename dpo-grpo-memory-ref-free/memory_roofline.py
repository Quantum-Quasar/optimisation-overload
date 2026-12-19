"""70B LLM Post-Training (DPO / GRPO) HBM Memory & PCIe5 Roofline Model.

Models exact per-GPU HBM3 footprint, maximum feasible micro-batch size, and
step-time roofline latency on 16x H100-80GB SXM5 (FSDP/ZeRO-3) across:
  1. Full BF16 Reference Model in HBM (140 GB ref weights)
  2. Reference-Free Alignment (SimPO / ORPO: 0 GB ref weights)
  3. Un-pipelined CPU-Offloaded BF16 Reference (PCIe Gen5 x16 transfer stall)
  4. Novel `INT4Ref-LogProbCache`:
       - Static DPO: Offline FP16 log-prob cache (~0.5 MB/batch, 0 online ref FLOPs)
       - Dynamic GRPO: On-device W4A16 (INT4 g=128 + FP16 scale = 4.125 b/param = 36.09 GB)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModelHardwareConfig:
    """70B LLM (Llama-3-70B class) on 16x H100-80GB SXM5 with FSDP/ZeRO-3."""

    n_params_b: float = 70.0          # 70 billion parameters
    n_layers: int = 80
    n_gpus: int = 16
    hbm_per_gpu_gb: float = 80.0
    hbm_bw_gb_s: float = 3350.0       # H100 SXM5 HBM3 bandwidth
    peak_bf16_tflops: float = 989.0   # H100 SXM5 dense BF16 peak
    mfu: float = 0.42                 # realistic FSDP training MFU
    pcie5_eff_bw_gb_s: float = 50.0   # effective PCIe Gen5 x16 H2D bandwidth per GPU
    act_gb_per_sample: float = 1.50   # checkpointed activation + KV footprint per micro-batch sample (L=2048)
    group_size_w4: int = 128          # W4A16 group size (INT4 + FP16 scale = 4.125 bits/param)


def ref_weight_gb_total(method: str, cfg: ModelHardwareConfig) -> float:
    """Total cluster reference-model weight HBM in GB (base-10^9 bytes = GB)."""
    if method == "bf16_ref":
        return cfg.n_params_b * 2.0  # 140.0 GB
    if method in ("ref_free_simpo", "dpo_logprob_cache"):
        return 0.0
    if method == "cpu_offload_bf16":
        # Staging buffer for 1 transformer layer (140 GB / 80 layers = 1.75 GB total across cluster)
        return (cfg.n_params_b * 2.0) / cfg.n_layers
    if method == "grpo_w4a16_ref":
        # 4 bits/param + 16-bit FP16 scale per group_size_w4 = 4.125 bits/param = 0.515625 B/param
        bytes_per_param = (4.0 + 16.0 / cfg.group_size_w4) / 8.0
        return cfg.n_params_b * bytes_per_param  # 36.09375 GB
    raise ValueError(f"Unknown method: {method}")


def compute_memory_breakdown(method: str, cfg: ModelHardwareConfig) -> Dict[str, float]:
    """Compute exact per-GPU HBM breakdown (GB) and maximum feasible micro-batch size."""
    policy_w_gb = (cfg.n_params_b * 2.0) / cfg.n_gpus      # 8.75 GB/GPU
    policy_g_gb = (cfg.n_params_b * 2.0) / cfg.n_gpus      # 8.75 GB/GPU
    opt_state_gb = (cfg.n_params_b * 12.0) / cfg.n_gpus    # 52.50 GB/GPU (FP32 master + m + v)
    policy_total_gb = policy_w_gb + policy_g_gb + opt_state_gb  # 70.00 GB/GPU

    ref_total_gb = ref_weight_gb_total(method, cfg)
    ref_per_gpu_gb = ref_total_gb / cfg.n_gpus

    static_per_gpu_gb = policy_total_gb + ref_per_gpu_gb
    headroom_gb = max(cfg.hbm_per_gpu_gb - static_per_gpu_gb, 0.0)
    max_micro_batch = int(headroom_gb // cfg.act_gb_per_sample)

    return {
        "method": method,
        "policy_total_gb_per_gpu": policy_total_gb,
        "ref_total_gb_cluster": ref_total_gb,
        "ref_gb_per_gpu": ref_per_gpu_gb,
        "static_gb_per_gpu": static_per_gpu_gb,
        "act_headroom_gb_per_gpu": headroom_gb,
        "max_micro_batch": float(max_micro_batch),
        "ref_hbm_savings_x": (140.0 / ref_total_gb) if ref_total_gb > 0 else float("inf"),
    }


def compute_step_time_ms(
    method: str,
    cfg: ModelHardwareConfig,
    tokens_per_gpu: int = 4096,
    pcie5_bw_gb_s: float | None = None,
) -> Dict[str, float]:
    """Roofline step latency (ms) for 70B alignment step on 16x H100-80GB.

    - Policy fwd + bwd: 6 * N_params * tokens_per_gpu / (n_gpus * eff_tflops)
      (Note: in FSDP, each GPU processes `tokens_per_gpu` local tokens across all 70B params
       via weight AllGather, so FLOPs/GPU = 6 * 70e9 * tokens_per_gpu.)
    - Online ref fwd: 2 * N_params * tokens_per_gpu / eff_tflops (+ W4A16 dequant overhead ~5%)
    - Un-pipelined CPU offload: adds full 70B/n_gpus sharded H2D transfer (or unsharded layer stream)
      over PCIe Gen5 x16. In un-pipelined ZeRO-Offload of the ref model, each GPU streams its
      sharded 8.75 GB (or 140 GB / 8 = 17.5 GB on 8-GPU) per step; worse, with layer-by-layer
      un-pipelined host-to-device streaming across shared PCIe5 switches (effective ~25-50 GB/s),
      transfer dominates compute!
    """
    eff_flops_per_s = cfg.peak_bf16_tflops * 1e12 * cfg.mfu
    # Policy forward (2N) + backward (4N) = 6N FLOPs per token per GPU
    policy_flops = 6.0 * (cfg.n_params_b * 1e9) * tokens_per_gpu
    policy_ms = (policy_flops / eff_flops_per_s) * 1e3

    # Reference forward compute (2N FLOPs per token per GPU)
    ref_fwd_flops = 2.0 * (cfg.n_params_b * 1e9) * tokens_per_gpu
    ref_compute_ms = (ref_fwd_flops / eff_flops_per_s) * 1e3

    bw_pcie = cfg.pcie5_eff_bw_gb_s if pcie5_bw_gb_s is None else pcie5_bw_gb_s

    if method == "bf16_ref":
        ref_ms = ref_compute_ms
        pcie_stall_ms = 0.0
    elif method in ("ref_free_simpo", "dpo_logprob_cache"):
        ref_ms = 0.0
        pcie_stall_ms = 0.0
    elif method == "grpo_w4a16_ref":
        # W4A16 saves 3.88x weight HBM read time; ~5% kernel dequant overhead on compute-bound fwd
        ref_ms = ref_compute_ms * 1.05
        pcie_stall_ms = 0.0
    elif method == "cpu_offload_bf16":
        # Un-pipelined CPU offload: must stream 140 GB BF16 ref weights from host RAM to GPUs
        # across PCIe Gen5 (on a dual-socket 8-GPU/node host, 2x PCIe5 root complexes serve 8 GPUs
        # => per-node aggregate H2D ~ 100 GB/s => 140 GB / 100 GB/s = 1400 ms, or per-GPU unsharded
        # 140 GB / bw_pcie when each node streams all 80 layers). Using per-node 2*bw_pcie aggregate:
        node_h2d_bw = 2.0 * bw_pcie  # e.g., 100 GB/s aggregate per 8-GPU node
        pcie_stall_ms = (140.0 / node_h2d_bw) * 1e3
        ref_ms = ref_compute_ms + pcie_stall_ms
    else:
        raise ValueError(f"Unknown method: {method}")

    total_ms = policy_ms + ref_ms
    gpu_util = (policy_ms + (ref_compute_ms if method != "ref_free_simpo" and method != "dpo_logprob_cache" else 0.0)) / total_ms
    return {
        "method": method,
        "policy_ms": policy_ms,
        "ref_ms": ref_ms,
        "pcie_stall_ms": pcie_stall_ms,
        "total_ms": total_ms,
        "gpu_compute_util": gpu_util,
    }


def sweep_pcie5_cpu_offload_stall(
    tokens_list: List[int] | None = None,
    cfg: ModelHardwareConfig | None = None,
) -> List[Dict[str, float]]:
    """Graveyard 2: Sweep tokens_per_gpu to pinpoint exact PCIe5 stall vs W4A16 & BF16 ref."""
    if cfg is None:
        cfg = ModelHardwareConfig()
    if tokens_list is None:
        tokens_list = [512, 1024, 2048, 4096, 8192]

    rows: List[Dict[str, float]] = []
    for toks in tokens_list:
        bf16 = compute_step_time_ms("bf16_ref", cfg, tokens_per_gpu=toks)
        w4 = compute_step_time_ms("grpo_w4a16_ref", cfg, tokens_per_gpu=toks)
        cache = compute_step_time_ms("dpo_logprob_cache", cfg, tokens_per_gpu=toks)
        cpu = compute_step_time_ms("cpu_offload_bf16", cfg, tokens_per_gpu=toks)
        rows.append(
            {
                "tokens_per_gpu": float(toks),
                "bf16_ms": bf16["total_ms"],
                "w4a16_ms": w4["total_ms"],
                "cache_ms": cache["total_ms"],
                "cpu_offload_ms": cpu["total_ms"],
                "cpu_slowdown_vs_w4": cpu["total_ms"] / w4["total_ms"],
                "cpu_gpu_util": cpu["gpu_compute_util"],
                "cache_speedup_vs_bf16": bf16["total_ms"] / cache["total_ms"],
            }
        )
    return rows
