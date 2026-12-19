"""Deterministic benchmark & falsification suite for soap-t24-scale-invariance."""

from __future__ import annotations

from .optimizers import (
    IllConditionedMatrixProblem,
    RunResult,
    diagnose_unregularized_kronecker_singularity,
    run_adamw_fwd24_srste,
    run_dense_adafreq_soap,
    run_dense_adamw,
    run_naive_soap_t24,
    run_supportlock_soap_t24,
)
from .scaling_model import (
    B200_SXM,
    H100_SXM5,
    LLAMA3_405B,
    LLAMA3_70B,
    kronecker_eigh_flops,
    kronecker_state_bytes,
    memory_per_gpu_gib,
    step_wallclock_and_speedup,
)


def run_kappa_sweep(
    kappas: tuple[float, ...] = (1e2, 1e3, 1e4, 1e5),
    steps: int = 320,
    seed: int = 42,
) -> dict[float, dict[str, RunResult]]:
    """Compare all optimizers across ill-conditioned landscapes kappa in [1e2, 1e5]."""
    out: dict[float, dict[str, RunResult]] = {}
    for kappa in kappas:
        prob = IllConditionedMatrixProblem(
            m=32, n=32, kappa=kappa, shift_step=150, shift_angle=1.10, seed=seed
        )
        out[kappa] = {
            "dense_adamw": run_dense_adamw(prob, steps=steps, lr=0.06),
            "dense_adafreq_soap": run_dense_adafreq_soap(prob, steps=steps, lr=0.06, block_size=16),
            "adamw_fwd24": run_adamw_fwd24_srste(prob, steps=steps, lr=0.06),
            "naive_soap_t24": run_naive_soap_t24(
                prob, steps=steps, lr=0.06, block_size=16, fixed_refresh_period=5
            ),
            "supportlock_soap_t24_pure": run_supportlock_soap_t24(
                prob,
                steps=steps,
                lr=0.06,
                block_size=16,
                dense_warmup_frac=0.0,
                hysteresis_tau=0.08,
                sync_cooldown=6,
                lock_frac=0.35,
            ),
            "supportlock_soap_t24_dd": run_supportlock_soap_t24(
                prob,
                steps=steps,
                lr=0.06,
                block_size=16,
                dense_warmup_frac=0.25,
                hysteresis_tau=0.08,
                sync_cooldown=6,
                lock_frac=0.35,
            ),
        }
    return out


def run_flip_frequency_stress(
    kappa: float = 1e4,
    steps: int = 320,
    noise_levels: tuple[float, ...] = (0.0, 0.05, 0.15, 0.35, 0.70),
    seed: int = 42,
) -> list[dict[str, float]]:
    """Adversarial sweep: measure SOAP+T24 loss degradation vs per-step mask flip rate."""
    prob = IllConditionedMatrixProblem(
        m=32, n=32, kappa=kappa, shift_step=150, shift_angle=1.10, seed=seed
    )
    rows: list[dict[str, float]] = []
    for nl in noise_levels:
        res = run_naive_soap_t24(
            prob,
            steps=steps,
            lr=0.06,
            block_size=16,
            fixed_refresh_period=5,
            extra_flip_noise=nl,
            seed=seed + 7,
        )
        rows.append(
            {
                "noise_std": nl,
                "mean_flip_rate_pct": 100.0 * res.mean_flip_rate,
                "late_flip_rate_pct": 100.0 * res.late_flip_rate,
                "final_loss": res.final_loss,
                "refresh_count": float(res.refresh_count),
            }
        )
    return rows


def run_70b_scaling_audit() -> dict[str, dict[str, float]]:
    """Audit 70B & 405B memory, eigh FLOPs, and joint wall-clock speedup on H100 & B200."""
    gib = 1024.0 ** 3
    m70_unblk = kronecker_state_bytes(LLAMA3_70B, block_size=None) / gib
    m70_blk1024 = kronecker_state_bytes(LLAMA3_70B, block_size=1024) / gib
    f70_unblk = kronecker_eigh_flops(LLAMA3_70B, block_size=None)
    f70_blk1024 = kronecker_eigh_flops(LLAMA3_70B, block_size=1024)

    m405_unblk = kronecker_state_bytes(LLAMA3_405B, block_size=None) / gib
    m405_blk1024 = kronecker_state_bytes(LLAMA3_405B, block_size=1024) / gib

    # Per-GPU memory under 32-GPU FSDP (4x8 H100) and 64-GPU FSDP for 70B
    mem_70b_unblk_32 = memory_per_gpu_gib(LLAMA3_70B, dp_sharding=32, block_size=None)
    mem_70b_blk_32 = memory_per_gpu_gib(LLAMA3_70B, dp_sharding=32, block_size=1024)
    mem_70b_unblk_8 = memory_per_gpu_gib(LLAMA3_70B, dp_sharding=8, block_size=None)
    mem_70b_blk_64 = memory_per_gpu_gib(LLAMA3_70B, dp_sharding=64, block_size=1024)

    wc_70b_h100_dd = step_wallclock_and_speedup(
        LLAMA3_70B, H100_SXM5, num_gpus=64, global_batch_tokens=4_194_304,
        t_eff_refresh=40.0, block_size=1024, sparse_mode="dd_t24",
        dense_warmup_frac=0.25, soap_conv_speedup=1.65,
    )
    wc_70b_h100_t24 = step_wallclock_and_speedup(
        LLAMA3_70B, H100_SXM5, num_gpus=64, global_batch_tokens=4_194_304,
        t_eff_refresh=40.0, block_size=1024, sparse_mode="exact_t24",
        soap_conv_speedup=1.65,
    )
    wc_70b_b200_dd = step_wallclock_and_speedup(
        LLAMA3_70B, B200_SXM, num_gpus=64, global_batch_tokens=4_194_304,
        t_eff_refresh=40.0, block_size=1024, sparse_mode="dd_t24",
        dense_warmup_frac=0.25, soap_conv_speedup=1.65,
    )
    wc_70b_h100_fwd24 = step_wallclock_and_speedup(
        LLAMA3_70B, H100_SXM5, num_gpus=64, global_batch_tokens=4_194_304,
        t_eff_refresh=40.0, block_size=1024, sparse_mode="fwd_only_24",
        soap_conv_speedup=1.0,
    )
    wc_405b_b200_dd = step_wallclock_and_speedup(
        LLAMA3_405B, B200_SXM, num_gpus=512, global_batch_tokens=16_777_216,
        t_eff_refresh=40.0, block_size=1024, sparse_mode="dd_t24",
        dense_warmup_frac=0.25, soap_conv_speedup=1.65,
    )

    return {
        "memory_summary": {
            "llama3_70b_unblocked_kron_gib": m70_unblk,
            "llama3_70b_block1024_kron_gib": m70_blk1024,
            "llama3_70b_mem_reduction_x": m70_unblk / m70_blk1024,
            "llama3_70b_eigh_flop_reduction_x": f70_unblk / f70_blk1024,
            "llama3_70b_unblocked_per_gpu_32dp_gib": mem_70b_unblk_32["total_per_gpu_gib"],
            "llama3_70b_block1024_per_gpu_32dp_gib": mem_70b_blk_32["total_per_gpu_gib"],
            "llama3_70b_block1024_per_gpu_64dp_gib": mem_70b_blk_64["total_per_gpu_gib"],
            "llama3_70b_unblocked_per_gpu_8dp_gib": mem_70b_unblk_8["total_per_gpu_gib"],
            "llama3_405b_unblocked_kron_gib": m405_unblk,
            "llama3_405b_block1024_kron_gib": m405_blk1024,
            "llama3_405b_mem_reduction_x": m405_unblk / m405_blk1024,
        },
        "h100_70b_dd_t24": wc_70b_h100_dd,
        "h100_70b_exact_t24": wc_70b_h100_t24,
        "b200_70b_dd_t24": wc_70b_b200_dd,
        "h100_70b_fwd24_adamw": wc_70b_h100_fwd24,
        "b200_405b_dd_t24": wc_405b_b200_dd,
    }


def run_all_benchmarks() -> dict[str, object]:
    return {
        "kappa_sweep": run_kappa_sweep(),
        "singularity_diag": diagnose_unregularized_kronecker_singularity(),
        "flip_stress": run_flip_frequency_stress(),
        "scaling_70b": run_70b_scaling_audit(),
    }


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    res = run_all_benchmarks()
    elapsed = time.perf_counter() - t0
    print(f"Benchmark completed in {elapsed:.2f}s")
    for k, runs in res["kappa_sweep"].items():
        print(f"\n=== kappa = {k:.0e} ===")
        for key, r in runs.items():
            print(
                f"  {r.name:30s} | loss={r.final_loss:.4e} | flip={100*r.mean_flip_rate:5.2f}% "
                f"(late {100*r.late_flip_rate:5.2f}%) | refreshes={r.refresh_count:3d} | T24={r.valid_t24_pct:5.1f}%"
            )
    print("\n=== Singularity Diagnostic ===")
    for k, v in res["singularity_diag"].items():
        print(f"  {k:10s}: lam_min={v['lam_min']:.3e}, cond={v['cond']:.3e}, finite={v['inv_sqrt_finite']}")
    print("\n=== Flip Frequency Stress (kappa=1e4) ===")
    for row in res["flip_stress"]:
        print(
            f"  noise={row['noise_std']:.2f} | flip={row['mean_flip_rate_pct']:5.2f}% "
            f"| loss={row['final_loss']:.4e} | refreshes={int(row['refresh_count'])}"
        )
    print("\n=== 70B/405B Scaling Audit ===")
    for section, data in res["scaling_70b"].items():
        print(f"  [{section}]")
        for k, v in data.items():
            print(f"    {k}: {v:.4f}")
