"""Deterministic benchmark suite comparing SpecRank-KVComp against Full FP16, Uniform SVD,
KIVI INT2, Post-RoPE Naive SVD, No-Outlier-Pin ablation, and >8x over-compression cliffs.
"""

from __future__ import annotations

from niah_eval import (
    EvalSummary,
    evaluate_full_fp16,
    evaluate_kivi_int2,
    evaluate_post_rope_naive_svd,
    evaluate_specrank_kvcomp,
    evaluate_uniform_svd,
    generate_multilayer_niah_benchmark,
)


def run_benchmark_suite(seed: int = 42) -> list[EvalSummary]:
    """Run all 10 compression regimes deterministically on the 12-layer NIAH benchmark."""
    layers, cos_rope, sin_rope, profiles = generate_multilayer_niah_benchmark(
        num_layers=12, seq_len=1024, d_head=128, d_rope=8, n_trials=20, seed=seed
    )
    return [
        evaluate_full_fp16(layers, cos_rope, sin_rope),
        # Novel SpecRank-KVComp across 4x-6x target operating regime
        evaluate_specrank_kvcomp(layers, profiles, cos_rope, sin_rope, target_ratio=4.0, outlier_pin_k=4),
        evaluate_specrank_kvcomp(layers, profiles, cos_rope, sin_rope, target_ratio=5.0, outlier_pin_k=4),
        evaluate_specrank_kvcomp(layers, profiles, cos_rope, sin_rope, target_ratio=6.0, outlier_pin_k=4),
        # Baselines
        evaluate_uniform_svd(layers, cos_rope, sin_rope, target_ratio=4.0),
        evaluate_uniform_svd(layers, cos_rope, sin_rope, target_ratio=5.0),
        evaluate_kivi_int2(layers, cos_rope, sin_rope, group_size=32, residual_len=16),
        # Graveyard / Falsification stress tests
        evaluate_post_rope_naive_svd(layers, cos_rope, sin_rope, target_ratio=4.0),
        evaluate_specrank_kvcomp(
            layers, profiles, cos_rope, sin_rope, target_ratio=5.0, outlier_pin_k=0,
            method_label="specrank_no_outlier_pin_5.0x",
        ),
        evaluate_specrank_kvcomp(
            layers, profiles, cos_rope, sin_rope, target_ratio=8.5, outlier_pin_k=4,
            method_label="specrank_overcompress_8.5x",
        ),
        evaluate_specrank_kvcomp(
            layers, profiles, cos_rope, sin_rope, target_ratio=10.0, outlier_pin_k=4,
            method_label="specrank_overcompress_10.0x",
        ),
    ]


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    results = run_benchmark_suite(seed=42)
    elapsed = time.perf_counter() - t0
    print(f"Completed {len(results)} regimes in {elapsed:.2f}s\n")
    header = (
        f"{'Method':<30} {'Comp':>6} {'NIAH%':>7} {'AttnKL':>8} "
        f"{'ValCos':>7} {'KRelErr':>8} {'RetRk':>6} {'RedRk':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.method:<30} {r.compression_ratio:>5.2f}x {r.niah_recall_pct:>6.1f}% "
            f"{r.mean_attn_kl:>8.4f} {r.mean_value_cos:>7.4f} "
            f"{r.mean_k_rel_err:>8.4f} {r.retrieval_avg_rank_k:>6.1f} {r.redundant_avg_rank_k:>6.1f}"
        )
