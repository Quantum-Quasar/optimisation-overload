"""Run all four distillation experiments and print crisp summary tables."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from autoregressive_gkd import run_autoregressive_distillation_benchmark
from divergences import run_multimodal_capacity_benchmark
from roofline_model import compute_breakeven_epochs, run_systems_roofline_sweep
from sparse_logits import run_sparse_logit_benchmark, run_topk_training_bias_experiment


def main() -> None:
    t0 = time.perf_counter()

    # 1. Multi-modal capacity-constrained divergence benchmark
    mm_res = run_multimodal_capacity_benchmark()
    print("=== 1. Multi-Modal Capacity-Constrained Divergence Benchmark (V=64, M=4 modes) ===")
    print(
        f"{'Method':<20} {'FKL':>7} {'RKL':>7} {'JSD':>7} "
        f"{'Bridge%':>8} {'Prec%':>7} {'Rec%':>7} {'H_rat':>7}"
    )
    for r in mm_res.values():
        print(
            f"{r.method:<20} {r.forward_kl:7.3f} {r.reverse_kl:7.3f} {r.jsd_05:7.3f} "
            f"{100*r.bridge_hallucination_mass:7.2f}% {100*r.mode_precision:6.2f}% "
            f"{100*r.mode_recall:6.1f}% {r.entropy_ratio:7.3f}"
        )

    # 2. Autoregressive sequence distillation & exposure-bias benchmark
    ar_res = run_autoregressive_distillation_benchmark()
    print("\n=== 2. Autoregressive Sequence Distillation & Exposure-Bias Drift (T=8, V=36) ===")
    print(
        f"{'Method':<26} {'RollRKL':>8} {'RollJSD':>8} {'Step1':>7} {'StepT':>7} "
        f"{'Drift':>7} {'Bridge%':>8} {'ValidSeq%':>9} {'Recov%':>7} {'Rec%':>6} {'H':>6}"
    )
    for r in ar_res.values():
        print(
            f"{r.method:<26} {r.rollout_rkl_mean:8.3f} {r.rollout_jsd_mean:8.3f} "
            f"{r.step1_rkl:7.3f} {r.stepT_rkl:7.3f} {r.exposure_bias_drift:+7.3f} "
            f"{100*r.off_manifold_token_rate:7.2f}% {100*r.valid_seq_rate:8.2f}% "
            f"{100*r.recovery_accuracy:6.1f}% {100*r.mode_recall:5.1f}% {r.student_entropy:6.3f}"
        )

    # 3. Large-vocab V=128,256 Top-K sparse logit gradient bias
    sp_rows = run_sparse_logit_benchmark()
    print("\n=== 3. Large-Vocab (V=128,256) Top-K Sparse Logit Gradient Bias ===")
    print(
        f"{'Regime':<15} {'K':>4} {'Mass%':>7} {'NaiveMax':>10} {'BktMax':>10} "
        f"{'NaiveL2':>9} {'BktL2':>9} {'L2Red':>7} {'CompX':>7}"
    )
    for row in sp_rows:
        print(
            f"{row.regime:<15} {row.k:4d} {100*row.topk_mass:6.2f}% "
            f"{row.naive_topk_grad_max_err:10.3e} {row.bucket_topk_grad_max_err:10.3e} "
            f"{row.naive_full_grad_l2_err:9.3e} {row.bucket_full_grad_l2_err:9.3e} "
            f"{row.l2_error_reduction_factor:6.2f}x {row.compression_vs_full_fp16:6.1f}x"
        )

    tb_res = run_topk_training_bias_experiment()
    print("\n=== 3b. Top-K Training Calibration Bias (V=2048, K=32) ===")
    for name, d in tb_res.items():
        print(
            f"{name:<22} FKL={d['true_forward_kl']:.4f} RKL={d['true_reverse_kl']:.4f} "
            f"StuTail={d['student_tail_mass']:.4f} TeaTail={d['teacher_tail_mass']:.4f} "
            f"H={d['student_entropy']:.3f}/{d['teacher_entropy']:.3f}"
        )

    # 4. Systems Storage, Bandwidth & FLOPs Roofline
    sys_rows = run_systems_roofline_sweep()
    print("\n=== 4. Systems Storage, Bandwidth & FLOPs Roofline (1T tokens, H100-SXM5 BF16) ===")
    print(
        f"{'Pair':<9} {'E':>2} {'Mode':<20} {'StorTB':>9} {'BW/GPU':>8} "
        f"{'IObnd':>6} {'GPU-h':>10} {'Total$M':>9} {'Save$%':>8}"
    )
    for row in sys_rows:
        if row.mode in ("online_offpolicy", "onpolicy_gkd_l05", "offline_topk_64", "offline_full_v128k"):
            print(
                f"{row.pair:<9} {row.epochs:2d} {row.mode:<20} {row.storage_tb:9.1f} "
                f"{row.required_bw_gb_s_per_gpu:7.3f}G {str(row.is_io_bound):>6} "
                f"{row.total_gpu_hours:10.0f} {row.total_cost_usd/1e6:9.3f} "
                f"{row.cost_savings_vs_online_pct:+7.1f}%"
            )

    print("\n=== 4b. Exact Break-Even Epochs E* (1T tokens, 1-month hot NVMe/PFS) ===")
    be_table = {}
    for pair_name, t_b, s_b in [("70B->8B", 70.0, 8.0), ("405B->8B", 405.0, 8.0)]:
        be_table[pair_name] = {}
        for k in (8, 32, 64, 128, 128_000):
            be = compute_breakeven_epochs(t_b, s_b, k)
            be_table[pair_name][str(k)] = be
            label = "full_128K" if k == 128_000 else f"topK_{k}"
            print(
                f"{pair_name:<9} {label:<10} Stor={be['storage_tb']:9.1f}TB "
                f"BW={be['req_bw_gb_s_per_gpu']:6.3f}GB/s/GPU "
                f"E*={be['breakeven_epochs_E_star']:8.3f}"
            )

    out_path = Path(__file__).parent / "results.json"
    payload = {
        "multimodal_capacity": {k: asdict(v) for k, v in mm_res.items()},
        "autoregressive_gkd": {k: asdict(v) for k, v in ar_res.items()},
        "sparse_logits_v128k": [asdict(r) for r in sp_rows],
        "topk_training_bias": tb_res,
        "systems_roofline": [asdict(r) for r in sys_rows],
        "breakeven_epochs": be_table,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nCompleted all benchmarks in {time.perf_counter() - t0:.2f}s -> {out_path.name}")


if __name__ == "__main__":
    main()
