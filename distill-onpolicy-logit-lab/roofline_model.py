"""Systems Storage, Bandwidth & FLOPs Roofline Model for LLM Distillation.

Models the exact algorithmic-systems trade-offs between:
  1. Online Teacher Forward Pass (recomputing teacher logits every epoch)
  2. Offline Full-Vocab Logit Caching (V=128K FP16 -> 256 PB for 1T tokens)
  3. Offline Top-K Sparse Logit Caching (K in {8, 32, 64, 128} + tail-mass bucket)
  4. On-Policy Distillation GKD (live student autoregressive rollout + live teacher scoring;
     cannot be statically pre-cached offline)

Evaluates across:
  - Epochs E in {1, 2, 4, 8} (or effective reuse E_eff = E * num_student_runs)
  - Teacher -> Student ratios: 70B -> 8B (8.75x) and 405B -> 8B (50.625x)
  - Cluster scale: 1024x H100-SXM5 (BF16 989 TFLOP/s peak, 50% MFU training, 55% MFU teacher prefill)
  - NVMe / PFS read bandwidth roofline & exact dollar/GPU-hour break-even epoch E*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class HardwareSpec:
    name: str = "H100-SXM5-BF16"
    peak_tflops_bf16: float = 989.0
    student_train_mfu: float = 0.50
    teacher_prefill_mfu: float = 0.55
    # On-policy GKD student rollout decode throughput (tokens/s/GPU at large batch=256)
    # 8B BF16 weights = 16 GB, H100 HBM3 = 3.35 TB/s -> ~209 steps/s roof, ~70% eff -> ~145 steps/s
    # At batch 256 -> ~37,120 tok/s/GPU, but KV-cache bandwidth at L=2048 cuts this to ~8,500 tok/s/GPU
    student_decode_tok_per_s_gpu: float = 8500.0
    gpu_hourly_usd: float = 2.50
    # Hot NVMe / Parallel File System (PFS) storage cost per TB-month (e.g., Lustre/Weka/Cloud NVMe)
    storage_usd_per_tb_month: float = 40.0
    # Per-GPU sustained PFS read bandwidth budget (e.g., 200 GB/s cluster PFS / 1024 GPUs ~ 0.195 GB/s/GPU;
    # high-end 1 TB/s PFS / 1024 GPUs ~ 0.977 GB/s/GPU; local NVMe raid ~ 1.5 GB/s/GPU)
    pfs_bw_gb_s_per_gpu: float = 0.50  # 512 GB/s aggregate for 1024-GPU cluster
    cluster_gpus: int = 1024


@dataclass
class DistillationSystemsRow:
    pair: str
    teacher_b: float
    student_b: float
    epochs: int
    tokens_trillion: float
    mode: str  # online_offpolicy | offline_full_v128k | offline_topk_{K} | onpolicy_gkd
    k_logits: int
    storage_tb: float
    storage_pb: float
    required_bw_gb_s_per_gpu: float
    required_cluster_bw_tb_s: float
    is_io_bound: bool
    io_slowdown_factor: float
    teacher_gpu_hours: float
    student_gpu_hours: float
    rollout_gpu_hours: float
    total_gpu_hours: float
    compute_cost_usd: float
    storage_cost_usd: float
    total_cost_usd: float
    cost_savings_vs_online_pct: float
    gpu_hour_savings_vs_online_pct: float


def compute_storage_bytes_per_token(vocab_size: int, k_logits: int) -> int:
    """Exact bytes/token for full FP16 logits vs. sparse top-K + tail-mass bucket.

    - Full vocab (k_logits == vocab_size): V * 2 bytes (FP16).
      For V = 128,000: 256,000 B/tok -> 256 PB for 1T tokens (decimal PB = 10^15 B).
    - Sparse top-K: K * (4B uint32 token_id + 2B fp16 logit) + 2B fp16 tail-mass scalar = 6K + 2 B/tok.
    """
    if k_logits >= vocab_size:
        return vocab_size * 2
    return k_logits * 6 + 2


def compute_breakeven_epochs(
    teacher_b: float,
    student_b: float,
    k_logits: int,
    tokens_trillion: float = 1.0,
    vocab_size: int = 128_000,
    storage_months: float = 1.0,
    hw: HardwareSpec = HardwareSpec(),
) -> Dict[str, float]:
    """Exact closed-form break-even epochs E* where Offline Caching beats Online Teacher.

    Online cost(E)  = E * (T_S + T_T) * c_GPU
    Offline cost(E) = (T_T + E * max(T_S, T_IO)) * c_GPU + C_storage

    If not I/O bound (T_IO <= T_S):
        Savings(E) = (E - 1) * T_T * c_GPU - C_storage > 0
        => E* = 1 + C_storage / (T_T * c_GPU)

    If I/O bound (T_IO > T_S):
        Offline incurs extra (T_IO - T_S) per epoch.
        If (T_IO - T_S) >= T_T, offline NEVER breaks even (E* = inf)!
        Otherwise:
            E* = (T_T * c_GPU + C_storage) / ((T_T - (T_IO - T_S)) * c_GPU)
    """
    n_tok = tokens_trillion * 1e12
    # Standard Transformer FLOPs: 2*N per forward token, 6*N per train token
    t_teacher_gpu_h = (2.0 * teacher_b * 1e9 * n_tok) / (
        hw.peak_tflops_bf16 * 1e12 * hw.teacher_prefill_mfu * 3600.0
    )
    t_student_gpu_h = (6.0 * student_b * 1e9 * n_tok) / (
        hw.peak_tflops_bf16 * 1e12 * hw.student_train_mfu * 3600.0
    )

    bytes_per_tok = compute_storage_bytes_per_token(vocab_size, k_logits)
    storage_bytes = bytes_per_tok * n_tok
    storage_tb = storage_bytes / 1e12  # decimal TB
    storage_cost_usd = storage_tb * hw.storage_usd_per_tb_month * storage_months

    # Student compute-bound throughput (tok/s/GPU)
    student_tok_s = (hw.peak_tflops_bf16 * 1e12 * hw.student_train_mfu) / (6.0 * student_b * 1e9)
    req_bw_gb_s = (student_tok_s * bytes_per_tok) / 1e9
    io_time_gpu_h = (storage_bytes / (hw.pfs_bw_gb_s_per_gpu * 1e9)) / 3600.0

    io_stall_per_epoch_h = max(0.0, io_time_gpu_h - t_student_gpu_h)
    teacher_cost_per_epoch = t_teacher_gpu_h * hw.gpu_hourly_usd

    if io_stall_per_epoch_h >= t_teacher_gpu_h:
        e_star = float("inf")
    else:
        net_saving_per_epoch = (t_teacher_gpu_h - io_stall_per_epoch_h) * hw.gpu_hourly_usd
        # At E=1, online = T_S + T_T; offline = T_T + max(T_S, T_IO) + C_storage/c_GPU
        # Offline - Online = E * io_stall - (E - 1) * T_T + C_storage/c_GPU = 0
        # => E * (T_T - io_stall) = T_T + C_storage/c_GPU
        e_star = (teacher_cost_per_epoch + storage_cost_usd) / net_saving_per_epoch

    return {
        "teacher_b": teacher_b,
        "student_b": student_b,
        "k_logits": k_logits,
        "bytes_per_tok": bytes_per_tok,
        "storage_tb": storage_tb,
        "storage_pb": storage_tb / 1000.0,
        "req_bw_gb_s_per_gpu": req_bw_gb_s,
        "teacher_gpu_h_per_epoch": t_teacher_gpu_h,
        "student_gpu_h_per_epoch": t_student_gpu_h,
        "io_time_gpu_h_per_epoch": io_time_gpu_h,
        "io_stall_gpu_h_per_epoch": io_stall_per_epoch_h,
        "storage_cost_usd": storage_cost_usd,
        "breakeven_epochs_E_star": e_star,
        "teacher_flops_share_online_pct": 100.0
        * t_teacher_gpu_h
        / (t_teacher_gpu_h + t_student_gpu_h),
    }


def run_systems_roofline_sweep(
    tokens_trillion: float = 1.0,
    vocab_size: int = 128_000,
    epochs_list: tuple[int, ...] = (1, 2, 4, 8),
    k_list: tuple[int, ...] = (8, 32, 64, 128),
    storage_months: float = 1.0,
    hw: HardwareSpec = HardwareSpec(),
) -> List[DistillationSystemsRow]:
    """Run the full storage, bandwidth, GPU-hours, and dollar cost roofline sweep."""
    pairs = [
        ("70B->8B", 70.0, 8.0),
        ("405B->8B", 405.0, 8.0),
    ]
    n_tok = tokens_trillion * 1e12
    rows: List[DistillationSystemsRow] = []

    for pair_name, t_b, s_b in pairs:
        t_teacher_1ep = (2.0 * t_b * 1e9 * n_tok) / (
            hw.peak_tflops_bf16 * 1e12 * hw.teacher_prefill_mfu * 3600.0
        )
        t_student_1ep = (6.0 * s_b * 1e9 * n_tok) / (
            hw.peak_tflops_bf16 * 1e12 * hw.student_train_mfu * 3600.0
        )
        # On-policy GKD: student generates rollouts (decode) + teacher scores (prefill) + student trains
        # Assume 50% on-policy fraction (lambda=0.5) as strong GKD operating point
        t_rollout_1ep_l05 = 0.5 * (n_tok / hw.student_decode_tok_per_s_gpu) / 3600.0
        student_tok_s = (hw.peak_tflops_bf16 * 1e12 * hw.student_train_mfu) / (6.0 * s_b * 1e9)

        for epochs in epochs_list:
            # 1. Baseline: Online Off-Policy Teacher
            online_gpu_h = epochs * (t_teacher_1ep + t_student_1ep)
            online_cost = online_gpu_h * hw.gpu_hourly_usd
            rows.append(
                DistillationSystemsRow(
                    pair=pair_name,
                    teacher_b=t_b,
                    student_b=s_b,
                    epochs=epochs,
                    tokens_trillion=tokens_trillion,
                    mode="online_offpolicy",
                    k_logits=vocab_size,
                    storage_tb=0.0,
                    storage_pb=0.0,
                    required_bw_gb_s_per_gpu=0.0,
                    required_cluster_bw_tb_s=0.0,
                    is_io_bound=False,
                    io_slowdown_factor=1.0,
                    teacher_gpu_hours=epochs * t_teacher_1ep,
                    student_gpu_hours=epochs * t_student_1ep,
                    rollout_gpu_hours=0.0,
                    total_gpu_hours=online_gpu_h,
                    compute_cost_usd=online_cost,
                    storage_cost_usd=0.0,
                    total_cost_usd=online_cost,
                    cost_savings_vs_online_pct=0.0,
                    gpu_hour_savings_vs_online_pct=0.0,
                )
            )

            # 2. On-Policy GKD (lambda=0.5): must score live on-policy tokens every epoch
            gkd_rollout_h = epochs * t_rollout_1ep_l05
            gkd_total_h = online_gpu_h + gkd_rollout_h
            gkd_cost = gkd_total_h * hw.gpu_hourly_usd
            rows.append(
                DistillationSystemsRow(
                    pair=pair_name,
                    teacher_b=t_b,
                    student_b=s_b,
                    epochs=epochs,
                    tokens_trillion=tokens_trillion,
                    mode="onpolicy_gkd_l05",
                    k_logits=vocab_size,
                    storage_tb=0.0,
                    storage_pb=0.0,
                    required_bw_gb_s_per_gpu=0.0,
                    required_cluster_bw_tb_s=0.0,
                    is_io_bound=False,
                    io_slowdown_factor=1.0,
                    teacher_gpu_hours=epochs * t_teacher_1ep,
                    student_gpu_hours=epochs * t_student_1ep,
                    rollout_gpu_hours=gkd_rollout_h,
                    total_gpu_hours=gkd_total_h,
                    compute_cost_usd=gkd_cost,
                    storage_cost_usd=0.0,
                    total_cost_usd=gkd_cost,
                    cost_savings_vs_online_pct=100.0 * (online_cost - gkd_cost) / online_cost,
                    gpu_hour_savings_vs_online_pct=100.0
                    * (online_gpu_h - gkd_total_h)
                    / online_gpu_h,
                )
            )

            # 3. Offline Full-V=128K FP16 & Offline Top-K Sparse Caching
            for k in list(k_list) + [vocab_size]:
                mode_name = "offline_full_v128k" if k >= vocab_size else f"offline_topk_{k}"
                bpt = compute_storage_bytes_per_token(vocab_size, k)
                storage_bytes = bpt * n_tok
                storage_tb = storage_bytes / 1e12
                storage_pb = storage_tb / 1000.0
                req_bw_gpu = (student_tok_s * bpt) / 1e9
                req_bw_cluster_tb_s = (req_bw_gpu * hw.cluster_gpus) / 1000.0
                io_time_1ep = (storage_bytes / (hw.pfs_bw_gb_s_per_gpu * 1e9)) / 3600.0
                eff_student_1ep = max(t_student_1ep, io_time_1ep)
                is_io_bound = io_time_1ep > t_student_1ep
                io_slowdown = eff_student_1ep / t_student_1ep

                # One-time teacher pass + E epochs of student training
                total_h = t_teacher_1ep + epochs * eff_student_1ep
                compute_usd = total_h * hw.gpu_hourly_usd
                storage_usd = storage_tb * hw.storage_usd_per_tb_month * storage_months
                total_usd = compute_usd + storage_usd

                rows.append(
                    DistillationSystemsRow(
                        pair=pair_name,
                        teacher_b=t_b,
                        student_b=s_b,
                        epochs=epochs,
                        tokens_trillion=tokens_trillion,
                        mode=mode_name,
                        k_logits=k,
                        storage_tb=storage_tb,
                        storage_pb=storage_pb,
                        required_bw_gb_s_per_gpu=req_bw_gpu,
                        required_cluster_bw_tb_s=req_bw_cluster_tb_s,
                        is_io_bound=is_io_bound,
                        io_slowdown_factor=io_slowdown,
                        teacher_gpu_hours=t_teacher_1ep,
                        student_gpu_hours=epochs * eff_student_1ep,
                        rollout_gpu_hours=0.0,
                        total_gpu_hours=total_h,
                        compute_cost_usd=compute_usd,
                        storage_cost_usd=storage_usd,
                        total_cost_usd=total_usd,
                        cost_savings_vs_online_pct=100.0 * (online_cost - total_usd) / online_cost,
                        gpu_hour_savings_vs_online_pct=100.0
                        * (online_gpu_h - total_h)
                        / online_gpu_h,
                    )
                )

    return rows
