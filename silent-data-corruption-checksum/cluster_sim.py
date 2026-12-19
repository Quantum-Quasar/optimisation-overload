"""Deterministic SDC benchmark suite and 10K-100K GPU cluster goodput simulator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from guards import (
    gemm_abft_flop_overhead,
    guard_dmr,
    guard_naive_unweighted_abft,
    guard_randweight_abft,
    guard_static_tight_threshold_abft,
    guard_unprotected,
    verify_exact_fp64_abft_identity,
)
from precision_ops import attention_forward_with_sdc, gemm_quantized, inject_sdc


@dataclass(frozen=True)
class DetectionMetrics:
    guard_name: str
    precision: str
    fault_type: str
    num_trials: int
    detection_rate: float
    false_positive_rate: float
    flop_overhead_4096_pct: float


@dataclass(frozen=True)
class ClusterGoodputResult:
    guard_name: str
    num_gpus: int
    run_days: float
    expected_sdcs: float
    undetected_sdcs: float
    flop_overhead_pct: float
    wasted_gpu_days: float
    effective_goodput_pct: float


def evaluate_gemm_sdc(
    precision: str = "fp8_e4m3",
    M: int = 128,
    N: int = 128,
    K: int = 128,
    clean_trials: int = 80,
    fault_trials: int = 100,
    seed: int = 42,
) -> dict[str, dict[str, DetectionMetrics]]:
    """Evaluate all guards on clean GEMMs (FPR) and 4 SDC fault modes (TPR)."""
    rng = np.random.default_rng(seed)
    overhead_4096 = {
        "unprotected": 0.0,
        "dmr": 100.0,
        "naive_unweighted": gemm_abft_flop_overhead(4096, 4096, 4096, num_vectors=1) * 100.0,
        "static_tight_abft": gemm_abft_flop_overhead(4096, 4096, 4096, num_vectors=3) * 100.0,
        "randweight_abft": gemm_abft_flop_overhead(4096, 4096, 4096, num_vectors=3) * 100.0,
    }

    fp_counts = {k: 0 for k in overhead_4096}
    for _ in range(clean_trials):
        A = rng.standard_normal((M, K), dtype=np.float32) * 0.5
        B = rng.standard_normal((K, N), dtype=np.float32) * 0.5
        Aq, Bq, C = gemm_quantized(A, B, precision)

        if guard_unprotected(M, N, K).detected:
            fp_counts["unprotected"] += 1
        if guard_dmr(Aq, Bq, C, precision).detected:
            fp_counts["dmr"] += 1
        if guard_naive_unweighted_abft(Aq, Bq, C, precision).detected:
            fp_counts["naive_unweighted"] += 1
        if guard_static_tight_threshold_abft(Aq, Bq, C, rng, tau_static=1e-2, num_vectors=3).detected:
            fp_counts["static_tight_abft"] += 1
        if guard_randweight_abft(Aq, Bq, C, precision, rng, num_vectors=3).detected:
            fp_counts["randweight_abft"] += 1

    fprs = {k: fp_counts[k] / clean_trials for k in overhead_4096}

    fault_modes = ("single_bitflip_exp", "paired_cancellation", "nan_inf_fault", "subtle_tile_burst")
    out: dict[str, dict[str, DetectionMetrics]] = {}
    for mode in fault_modes:
        tp_counts = {k: 0 for k in overhead_4096}
        for _ in range(fault_trials):
            A = rng.standard_normal((M, K), dtype=np.float32) * 0.5
            B = rng.standard_normal((K, N), dtype=np.float32) * 0.5
            Aq, Bq, C_clean = gemm_quantized(A, B, precision)
            C_bad = inject_sdc(C_clean, mode, rng)

            if guard_unprotected(M, N, K).detected:
                tp_counts["unprotected"] += 1
            if guard_dmr(Aq, Bq, C_bad, precision).detected:
                tp_counts["dmr"] += 1
            if guard_naive_unweighted_abft(Aq, Bq, C_bad, precision).detected:
                tp_counts["naive_unweighted"] += 1
            if guard_static_tight_threshold_abft(Aq, Bq, C_bad, rng, tau_static=1e-2, num_vectors=3).detected:
                tp_counts["static_tight_abft"] += 1
            if guard_randweight_abft(Aq, Bq, C_bad, precision, rng, num_vectors=3).detected:
                tp_counts["randweight_abft"] += 1

        out[mode] = {
            k: DetectionMetrics(
                guard_name=k,
                precision=precision,
                fault_type=mode,
                num_trials=fault_trials,
                detection_rate=tp_counts[k] / fault_trials,
                false_positive_rate=fprs[k],
                flop_overhead_4096_pct=overhead_4096[k],
            )
            for k in overhead_4096
        }
    return out


def evaluate_attention_sdc(
    precision: str = "bf16",
    seq_len: int = 128,
    d_head: int = 64,
    trials: int = 60,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate RandWeight-ABFT-Guard on quantized Scaled Dot-Product Attention (O = P V)."""
    rng = np.random.default_rng(seed)
    clean_fp = 0
    bitflip_tp = 0
    cancel_tp = 0
    naive_cancel_tp = 0

    for _ in range(trials):
        Q = rng.standard_normal((seq_len, d_head), dtype=np.float32) * 0.5
        K = rng.standard_normal((seq_len, d_head), dtype=np.float32) * 0.5
        V = rng.standard_normal((seq_len, d_head), dtype=np.float32) * 0.5

        Pq, Vq, O_clean, _, _ = attention_forward_with_sdc(Q, K, V, precision, "none", rng)
        if guard_randweight_abft(Pq, Vq, O_clean, precision, rng, num_vectors=3).detected:
            clean_fp += 1

        _, _, _, O_bf, _ = attention_forward_with_sdc(Q, K, V, precision, "single_bitflip_exp", rng)
        if guard_randweight_abft(Pq, Vq, O_bf, precision, rng, num_vectors=3).detected:
            bitflip_tp += 1

        _, _, _, O_can, _ = attention_forward_with_sdc(Q, K, V, precision, "paired_cancellation", rng)
        if guard_randweight_abft(Pq, Vq, O_can, precision, rng, num_vectors=3).detected:
            cancel_tp += 1
        if guard_naive_unweighted_abft(Pq, Vq, O_can, precision).detected:
            naive_cancel_tp += 1

    return {
        "clean_fpr": clean_fp / trials,
        "bitflip_tpr": bitflip_tp / trials,
        "cancellation_tpr": cancel_tp / trials,
        "naive_cancellation_tpr": naive_cancel_tp / trials,
    }


def simulate_cluster_goodput(
    num_gpus: int = 100_000,
    run_days: float = 30.0,
    sdc_rate_per_gpu_hour: float = 1.5e-5,
    rollback_hours_per_undetected_sdc: float = 4.0,
) -> dict[str, ClusterGoodputResult]:
    """Model 10K-100K GPU training goodput under realistic Tensor Core SDC rates."""
    total_gpu_hours = num_gpus * run_days * 24.0
    total_gpu_days = num_gpus * run_days
    expected_sdcs = total_gpu_hours * sdc_rate_per_gpu_hour

    abft_overhead_4096 = gemm_abft_flop_overhead(4096, 4096, 4096, num_vectors=3)  # ~0.220%

    configs = [
        ("unprotected", 0.0, 0.0),
        ("dmr", 1.0, 1.0),
        ("naive_unweighted", gemm_abft_flop_overhead(4096, 4096, 4096, 1), 0.75),
        ("randweight_abft", abft_overhead_4096, 0.9995),
    ]

    results: dict[str, ClusterGoodputResult] = {}
    for name, flop_ov, det_rate in configs:
        undetected = expected_sdcs * (1.0 - det_rate)
        rollback_gpu_days = min(total_gpu_days, undetected * (rollback_hours_per_undetected_sdc / 24.0) * num_gpus)
        compute_eff = 1.0 / (1.0 + flop_ov)
        recompute_gpu_days = (expected_sdcs * det_rate) * (2.0 / 86400.0) * num_gpus
        useful_raw_days = max(0.0, total_gpu_days - rollback_gpu_days - recompute_gpu_days)
        effective_gpu_days = useful_raw_days * compute_eff
        wasted = total_gpu_days - effective_gpu_days
        results[name] = ClusterGoodputResult(
            guard_name=name,
            num_gpus=num_gpus,
            run_days=run_days,
            expected_sdcs=expected_sdcs,
            undetected_sdcs=undetected,
            flop_overhead_pct=flop_ov * 100.0,
            wasted_gpu_days=wasted,
            effective_goodput_pct=(effective_gpu_days / total_gpu_days) * 100.0,
        )
    return results


def run_benchmark_suite(seed: int = 42) -> dict[str, object]:
    """Run the complete deterministic benchmark suite."""
    return {
        "fp64_exact_abft_err": verify_exact_fp64_abft_identity(64, 64, 64, seed=seed),
        "fp8_gemm": evaluate_gemm_sdc(precision="fp8_e4m3", M=128, N=128, K=128, clean_trials=80, fault_trials=100, seed=seed),
        "bf16_gemm": evaluate_gemm_sdc(precision="bf16", M=128, N=128, K=128, clean_trials=80, fault_trials=100, seed=seed),
        "bf16_attention": evaluate_attention_sdc(precision="bf16", seq_len=128, d_head=64, trials=60, seed=seed),
        "cluster_10k": simulate_cluster_goodput(num_gpus=10_000, run_days=30.0),
        "cluster_100k": simulate_cluster_goodput(num_gpus=100_000, run_days=30.0),
    }
