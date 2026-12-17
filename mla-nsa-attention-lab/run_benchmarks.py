"""Run all MLA vs. NSA vs. GQA / SWA benchmarks and print deterministic tables."""

from __future__ import annotations

import json
import time
import numpy as np

from src.hybrid_mla_nsa import HybridMLANSAAttention, HybridMLANSAConfig
from src.mla import MLAAttention, MLAConfig, demonstrate_coupled_rope_absorption_failure
from src.niah_benchmark import (
    run_gqa_swa_nsa_niah,
    run_hybrid_mla_nsa_niah,
    run_multi_needle_subgroup_ablation,
)
from src.nsa import measure_ungrouped_hbm_penalty
from src.roofline import B200_SXM, H100_SXM5, ModelRooflineSpec, model_decode_roofline


def run_mla_parity_check() -> dict[str, float]:
    """Verify exact numerical parity of Absorbed MLA vs Naive Materialized MLA."""
    out = {}
    for label, dtype in (("fp64", np.float64), ("fp32", np.float32)):
        cfg = MLAConfig(d_model=256, n_heads=16, d_c=64, d_c_q=96, d_nope=16, d_rope=8, d_v=16)
        mla = MLAAttention(cfg, seed=42, dtype=dtype)
        rng = np.random.default_rng(123)
        L = 256
        h_seq = rng.standard_normal((L, cfg.d_model)).astype(dtype)
        h_q = rng.standard_normal((cfg.d_model,)).astype(dtype)
        pos = np.arange(L, dtype=np.int64)
        c_kv, k_r = mla.compress_kv(h_seq, pos)

        o_naive, l_naive, w_naive = mla.decode_naive_materialized(h_q, L, c_kv, k_r)
        o_abs, l_abs, w_abs = mla.decode_absorbed(h_q, L, c_kv, k_r, use_preabsorbed_vo=True)
        o_abs_fac, _, _ = mla.decode_absorbed(h_q, L, c_kv, k_r, use_preabsorbed_vo=False)

        out[f"{label}_logit_max_abs_err"] = float(np.max(np.abs(l_naive - l_abs)))
        out[f"{label}_weight_max_abs_err"] = float(np.max(np.abs(w_naive - w_abs)))
        out[f"{label}_output_max_abs_err"] = float(np.max(np.abs(o_naive - o_abs)))
        out[f"{label}_factored_vo_max_abs_err"] = float(np.max(np.abs(o_naive - o_abs_fac)))

    # Also verify Hybrid MLA+NSA exact reduction to Dense Absorbed MLA when top_n covers all blocks
    cfg = MLAConfig(d_model=128, n_heads=16, d_c=48, d_c_q=64, d_nope=16, d_rope=8, d_v=16)
    mla = MLAAttention(cfg, seed=7, dtype=np.float64)
    hyb_cfg = HybridMLANSAConfig(mla=cfg, l_cmp=32, stride_d=16, l_slc=64, top_n=8, window_w=64, n_sel_groups=1)
    hyb = HybridMLANSAAttention(hyb_cfg, mla_module=mla)
    rng = np.random.default_rng(99)
    L = 256  # 4 selection blocks, all covered by top_n=8
    h_seq = rng.standard_normal((L, cfg.d_model))
    h_q = rng.standard_normal((cfg.d_model,))
    c_kv, k_r = mla.compress_kv(h_seq, np.arange(L, dtype=np.int64))
    o_dense, _, _ = mla.decode_absorbed(h_q, L, c_kv, k_r)
    res_hyb = hyb.decode_step(h_q, L, c_kv, k_r, gates=(0.0, 1.0, 0.0))
    out["hybrid_full_coverage_max_abs_err"] = float(np.max(np.abs(o_dense - res_hyb["output"])))
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 88)
    print("1. EXACT MLA MATRIX ABSORPTION PARITY (Absorbed vs. Naive Materialized)")
    print("=" * 88)
    parity = run_mla_parity_check()
    for k, v in parity.items():
        print(f"  {k:<36s}: {v:.3e}")

    print("\n" + "=" * 88)
    print("2. DEAD END: COUPLED (UN-DECOUPLED) ROPE BREAKS MLA ABSORPTION")
    print("=" * 88)
    coupled = demonstrate_coupled_rope_absorption_failure()
    for k, v in coupled.items():
        print(f"  {k:<36s}: {v:.4f}")

    print("\n" + "=" * 88)
    print("3. DEAD END: PER-HEAD UNGROUPED NSA BLOCK SELECTION ON GQA-8")
    print("=" * 88)
    ungrouped = measure_ungrouped_hbm_penalty()
    print(f"  {'rho':>6s} | {'Mean Union Blocks (top_n=16)':>28s} | {'HBM Amplification':>18s}")
    for row in ungrouped:
        print(
            f"  {row['head_correlation_rho']:>6.2f} | "
            f"{row['mean_union_blocks']:>28.2f} | "
            f"{row['hbm_load_amplification']:>17.2f}x"
        )

    print("\n" + "=" * 88)
    print("4. H100 & B200 ROOFLINE: KV BYTES/TOK, ARITHMETIC INTENSITY & DECODE LATENCY")
    print("=" * 88)
    spec = ModelRooflineSpec()
    archs = (
        "MHA",
        "GQA-8",
        "SWA-4K",
        "MLA-Absorbed",
        "MLA-Naive-Materialized",
        "NSA-GQA8",
        "NSA-GQA8-Ungrouped",
        "Hybrid-MLA-NSA-1G",
        "Hybrid-MLA-NSA-4G",
    )

    for gpu in (H100_SXM5, B200_SXM):
        print(f"\n--- {gpu.name} (Peak={gpu.bf16_tflops:.0f} TFLOPS, BW={gpu.hbm_bw_tb_s:.2f} TB/s, Ridge={gpu.ridge_point:.1f} F/B) ---")
        for L in (4096, 32768, 131072, 524288):
            B = 8
            gqa_ref = model_decode_roofline("GQA-8", gpu, L, B, spec)
            print(f"\n  Context L={L//1024}K, Batch B={B}:")
            print(
                f"  {'Architecture':<24s} | {'KV B/tok':>8s} | {'64L KV GB':>9s} | {'Fits':>4s} | "
                f"{'Attn AI':>8s} | {'Attn us':>9s} | {'Spd/GQA':>7s} | {'Bound':<13s}"
            )
            for arch in archs:
                r = model_decode_roofline(arch, gpu, L, B, spec)
                spd = gqa_ref.attn_latency_us / r.attn_latency_us
                fits = "YES" if r.fits_gpu_hbm else "OOM"
                print(
                    f"  {arch:<24s} | {r.kv_bytes_per_tok_layer:>8.0f} | {r.total_kv_gb_all_layers:>9.2f} | "
                    f"{fits:>4s} | {r.attn_arithmetic_intensity:>8.1f} | {r.attn_latency_us:>9.1f} | "
                    f"{spd:>6.2f}x | {r.bottleneck:<13s}"
                )

    print("\n--- Batch Scaling at L=128K on H100-SXM5 (Attention + Linear Projections, us/layer) ---")
    print(f"  {'Architecture':<24s} | {'B=1 (us)':>10s} | {'B=8 (us)':>10s} | {'B=32 (us)':>10s} | {'B=128 (us)':>10s}")
    for arch in ("GQA-8", "MLA-Absorbed", "MLA-Naive-Materialized", "NSA-GQA8", "Hybrid-MLA-NSA-1G"):
        lats = [model_decode_roofline(arch, H100_SXM5, 131072, B, spec).total_layer_latency_us for B in (1, 8, 32, 128)]
        print(f"  {arch:<24s} | {lats[0]:>10.1f} | {lats[1]:>10.1f} | {lats[2]:>10.1f} | {lats[3]:>10.1f}")

    print("\n" + "=" * 88)
    print("5. LONG-CONTEXT NIAH & ATTENTION-MASS CAPTURE (L=4096, Out-of-Window Needles)")
    print("=" * 88)
    niah_gqa = run_gqa_swa_nsa_niah(seq_len=4096)
    niah_hyb = run_hybrid_mla_nsa_niah(seq_len=4096)
    print(f"  {'Method':<22s} | {'Recall':>7s} | {'Needle Mass':>11s} | {'Mass Cap':>9s} | {'Out Cos':>8s}")
    for res in (*niah_gqa.values(), *niah_hyb.values()):
        print(
            f"  {res.method:<22s} | {res.needle_recall:>7.2f} | {res.needle_attn_mass:>11.4f} | "
            f"{res.mass_capture_ratio:>8.2f}x | {res.output_cosine_vs_dense:>8.4f}"
        )

    print("\n--- Multi-Needle Subgroup Ablation (4 Needles, Tight top_n=3, 1 Sink Block) ---")
    multi = run_multi_needle_subgroup_ablation(seq_len=4096)
    for k, v in multi.items():
        print(f"  {k:<28s}: {v:.3f}")

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted full benchmark suite in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
