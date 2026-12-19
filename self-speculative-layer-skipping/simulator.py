"""Deterministic batch-size sweep and graveyard breaks_at threshold sweeps
for `self-speculative-layer-skipping`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from model_roofline import Llama70BHWConfig
from skip_policies import (
    LayerSkipLogitModel,
    SkipEvalResult,
    _eval_self_spec_latency,
    evaluate_autoregressive,
    evaluate_eagle3_external,
    evaluate_naive_uniform_skip,
    evaluate_sens_skip_kvsync,
    evaluate_static_sens_skip,
    make_boundary_skip_mask,
    make_sensitivity_skip_mask,
)

BATCH_SIZES: Tuple[int, ...] = (1, 4, 8, 16, 32, 64, 96, 128, 256)


@dataclass
class GraveyardSummary:
    """Exact empirical `breaks_at` thresholds for the 3 core graveyard failure modes."""

    # G1: Skipping critical first/last 4 boundary layers & naive uniform skipping
    boundary_1each_alpha: float
    boundary_4each_alpha: float
    boundary_4each_b1_speedup: float
    naive_uniform_b1_alpha: float
    naive_uniform_b1_speedup: float
    naive_uniform_b128_speedup: float

    # G2: Dropping KV backfill for skipped layers (silent long-context target drift)
    no_backfill_breaks_at_step: int
    no_backfill_tvd_at_break: float
    no_backfill_tvd_32steps: float
    fused_backfill_tvd_32steps: float

    # G3: High-batch speedup inversion (B >= B*) for static speculation
    static_sens_b_star: int
    static_sens_speedup_at_b_star: float
    static_sens_speedup_at_b128: float
    static_sens_speedup_at_b256: float
    sens_kvsync_speedup_at_b128: float
    sens_kvsync_speedup_at_b256: float


def run_batch_sweep(
    batch_sizes: Tuple[int, ...] = BATCH_SIZES,
    seed: int = 42,
) -> Dict[int, Dict[str, SkipEvalResult]]:
    """Run all 5 policies across batch sizes B=1..256 deterministically."""
    hw = Llama70BHWConfig()
    lm = LayerSkipLogitModel(num_layers=hw.num_layers, seed=seed)
    results: Dict[int, Dict[str, SkipEvalResult]] = {}

    for b in batch_sizes:
        results[b] = {
            "ar": evaluate_autoregressive(hw, b),
            "naive_uniform": evaluate_naive_uniform_skip(hw, lm, b),
            "eagle3": evaluate_eagle3_external(hw, lm, b),
            "static_sens": evaluate_static_sens_skip(hw, lm, b, gamma=5, skip_fraction=0.55),
            "sens_kvsync": evaluate_sens_skip_kvsync(hw, lm, b),
        }
    return results


def run_graveyard_sweeps(seed: int = 42) -> GraveyardSummary:
    """Measure exact `breaks_at` thresholds for all 3 graveyard failure modes."""
    hw = Llama70BHWConfig()
    lm = LayerSkipLogitModel(num_layers=hw.num_layers, seed=seed)

    # --- G1: Skipping first/last 4 boundary layers & naive uniform skipping ---
    m_b1 = make_boundary_skip_mask(hw.num_layers, 1)
    b1_alpha, _ = lm.evaluate_skip_mask(m_b1)
    m_b4 = make_boundary_skip_mask(hw.num_layers, 4)
    b4_alpha, _ = lm.evaluate_skip_mask(m_b4)
    _, _, _, _, _, _, b4_spd = _eval_self_spec_latency(
        hw, batch_size=1, gamma=5, skip_fraction=8.0 / 80.0, alpha=b4_alpha, fused_backfill=True
    )
    naive_b1 = evaluate_naive_uniform_skip(hw, lm, batch_size=1)
    naive_b128 = evaluate_naive_uniform_skip(hw, lm, batch_size=128)

    # --- G2: Dropping KV backfill for skipped layers (silent target drift) ---
    mask_50 = make_sensitivity_skip_mask(lm.sensitivity, 0.50, protect_boundary=4)
    breaks_step = 32
    tvd_at_break = 0.0
    for step in range(1, 33):
        tvd_s = lm.simulate_kv_backfill_drift(mask_50, steps=step, backfill_enabled=False)
        if tvd_s > 0.10:
            breaks_step = step
            tvd_at_break = tvd_s
            break
    tvd_32_no_bf = lm.simulate_kv_backfill_drift(mask_50, steps=32, backfill_enabled=False)
    tvd_32_fused = lm.simulate_kv_backfill_drift(mask_50, steps=32, backfill_enabled=True)

    # --- G3: High-batch speedup inversion (exact B*) ---
    static_b_star = 256
    static_spd_at_b_star = 1.0
    for b in range(1, 257):
        res_b = evaluate_static_sens_skip(hw, lm, b, gamma=5, skip_fraction=0.55)
        if res_b.speedup_vs_ar < 1.0:
            static_b_star = b
            static_spd_at_b_star = res_b.speedup_vs_ar
            break
    static_b128 = evaluate_static_sens_skip(hw, lm, 128, gamma=5, skip_fraction=0.55)
    static_b256 = evaluate_static_sens_skip(hw, lm, 256, gamma=5, skip_fraction=0.55)
    kvsync_b128 = evaluate_sens_skip_kvsync(hw, lm, 128)
    kvsync_b256 = evaluate_sens_skip_kvsync(hw, lm, 256)

    return GraveyardSummary(
        boundary_1each_alpha=b1_alpha,
        boundary_4each_alpha=b4_alpha,
        boundary_4each_b1_speedup=b4_spd,
        naive_uniform_b1_alpha=naive_b1.alpha,
        naive_uniform_b1_speedup=naive_b1.speedup_vs_ar,
        naive_uniform_b128_speedup=naive_b128.speedup_vs_ar,
        no_backfill_breaks_at_step=breaks_step,
        no_backfill_tvd_at_break=tvd_at_break,
        no_backfill_tvd_32steps=tvd_32_no_bf,
        fused_backfill_tvd_32steps=tvd_32_fused,
        static_sens_b_star=static_b_star,
        static_sens_speedup_at_b_star=static_spd_at_b_star,
        static_sens_speedup_at_b128=static_b128.speedup_vs_ar,
        static_sens_speedup_at_b256=static_b256.speedup_vs_ar,
        sens_kvsync_speedup_at_b128=kvsync_b128.speedup_vs_ar,
        sens_kvsync_speedup_at_b256=kvsync_b256.speedup_vs_ar,
    )


if __name__ == "__main__":
    sweep = run_batch_sweep()
    hw = Llama70BHWConfig()
    print(f"=== H100-80GB Max Batch (4K ctx): Self-Spec={hw.max_batch_size(0.0)} vs EAGLE-3={hw.max_batch_size(hw.eagle3_draft_weights_gb)} ===")
    for b, pols in sweep.items():
        print(f"\n--- Batch B={b} ---")
        for _, r in pols.items():
            print(
                f"  {r.policy_name:34s} | g={r.gamma} | s={r.skip_fraction:.2f} "
                f"| +W={r.extra_weights_gb:3.1f}GB | alpha={r.alpha:.3f} | E[t]={r.expected_tokens:.2f} "
                f"| t_step={r.t_step_ms:6.2f}ms | tok/s={r.sys_tok_per_s:7.1f} | spd={r.speedup_vs_ar:.2f}x "
                f"| rej_tvd={r.exact_rej_tvd:.1e}"
            )
    g = run_graveyard_sweeps()
    print("\n=== Graveyard Summary ===")
    print(g)
