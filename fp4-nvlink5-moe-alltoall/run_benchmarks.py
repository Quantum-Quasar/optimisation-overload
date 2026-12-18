"""
run_benchmarks.py — Full empirical benchmark sweep for `fp4-nvlink5-moe-alltoall/`.
Runs deterministic benchmarks across:
  1. End-to-end & Combine-only MoE Dispatch + SwiGLU + Weighted Combine SNR (+/-12 sigma outliers)
  2. NVLink-5 Codec Crossover M*_NVL5 & tiny-packet decode sweep (B in {1, 2, 4, 16, 64, 256, 1024})
  3. EP scaling sweep across EP in {8, 32, 72, 144, 256} under Zipfian skew (s=1.2), top-8
  4. Sparse top-2 NVLS multicast waste & gating sweep (Dead End D4)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fabric_sim import (
    DEFAULT_FABRIC,
    generate_zipf_routing,
    simulate_method,
    theoretical_crossover_bytes,
)
from moe_numerical import (
    run_moe_numerical_suite,
    verify_rail_aligned_precombine_associativity,
)
from quantizers import BYTES_BF16, BYTES_NVFP4_BLK16


def main() -> None:
    spec = DEFAULT_FABRIC
    print("=" * 98)
    print("FP4/NVFP4 + NVLink-5 Multicast/SHARP MoE All-to-All Benchmark Suite")
    print("=" * 98)

    # 1. Exact Associativity & Numerical SNR Suite
    assoc_err = verify_rail_aligned_precombine_associativity()
    print(f"\n[1] Rail-Aligned Pre-Combine FP64 Associativity Max Abs Err: {assoc_err:.3e}")

    print("\n[2] End-to-End & Combine-Only MoE SNR (+/-12 sigma outliers, top-8 SwiGLU):")
    num_res = run_moe_numerical_suite()
    print(
        f"{'Scheme':<46} {'B/el':>6} {'Cut':>5} {'E2E-All':>8} {'E2E-Blk':>8} "
        f"{'Cmb-Blk':>8} {'RelL2':>7}"
    )
    for name, m in num_res.items():
        print(
            f"{name:<46} {m['bytes_per_elem_total']:>6.4f} {m['traffic_reduction_vs_bf16']:>4.2f}x "
            f"{m['overall_snr_db']:>7.2f}dB {m['bulk_snr_db']:>7.2f}dB "
            f"{m['combine_only_bulk_snr_db']:>7.2f}dB {m['rel_l2']:>7.4f}"
        )

    # 2. Crossover M*_NVL5 & Tiny-Packet Decode Sweep (EP=72 NVL72, top-8, Zipf s=1.2)
    m_sw_nvl = theoretical_crossover_bytes(
        spec.delta_codec_sw_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_nvl5_gbps
    )
    m_fused_nvl = theoretical_crossover_bytes(
        spec.delta_codec_fused_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_nvl5_gbps
    )
    m_fused_ib = theoretical_crossover_bytes(
        spec.delta_codec_fused_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_ib_gbps
    )
    print("\n[3] Closed-Form NVLink-5 / 800G IB Codec Crossover Thresholds M* (BF16-equiv bytes):")
    print(f"  M*_sw_NVL5    (11.5 us @ 792 GB/s eff): {m_sw_nvl / 1e6:7.3f} MB")
    print(f"  M*_fused_NVL5 ( 0.9 us @ 792 GB/s eff): {m_fused_nvl / 1e6:7.3f} MB")
    print(f"  M*_fused_IB   ( 0.9 us @  85 GB/s eff): {m_fused_ib / 1e3:7.2f} KB")

    print("\n[4] Intra-NVL72 (EP=72, top-8, Zipf s=1.2) Batch Decode vs Prefill Crossover Sweep:")
    print(
        f"{'B (tok/GPU)':>11} {'BF16 Msg':>10} {'Flat-BF16':>11} {'SW-Had-FP4':>11} "
        f"{'NVL72-Fused':>12} {'SW Speedup':>11} {'Fused Spd':>10} {'Gate':>6}"
    )
    for b in [1, 2, 4, 16, 64, 256, 1024]:
        wl = generate_zipf_routing(ep=72, batch_tokens_per_gpu=b, top_k=8, zipf_s=1.2)
        r_bf16 = simulate_method("Flat-BF16-A2A", wl, spec)
        r_sw = simulate_method("SW-Had-NVFP4-A2A", wl, spec)
        r_fused = simulate_method("NVL72-FusedHad-A2A", wl, spec)
        bf16_mb = (b * 8 * 7168 * 2.0) / 1e6
        print(
            f"{b:>11d} {bf16_mb:>8.3f}MB {r_bf16.total_us:>9.2f}us {r_sw.total_us:>9.2f}us "
            f"{r_fused.total_us:>10.2f}us {r_bf16.total_us / r_sw.total_us:>10.2f}x "
            f"{r_bf16.total_us / r_fused.total_us:>9.2f}x {'ON' if r_fused.codec_active else 'OFF':>6}"
        )

    # 3. EP Scaling Sweep across EP in {8, 32, 72, 144, 256} (B=256 tokens/GPU, top-8, Zipf s=1.2)
    print("\n[5] EP Scaling Sweep (B=256 tok/GPU, E=256, top-8, H=7168, Zipf s=1.2):")
    print(
        f"{'EP':>4} {'Racks':>5} {'GPU/Rack':>8} {'Dedup':>6} {'Flat-BF16':>11} "
        f"{'Flat-NVFP4':>11} {'NVL72-Fused':>12} {'RailAlign':>11} "
        f"{'vs BF16':>8} {'vs FlatFP4':>10} {'IB Cut':>7}"
    )
    for ep in [8, 32, 72, 144, 256]:
        wl = generate_zipf_routing(ep=ep, batch_tokens_per_gpu=256, top_k=8, zipf_s=1.2)
        r_bf16 = simulate_method("Flat-BF16-A2A", wl, spec)
        r_flat_fp4 = simulate_method("Flat-NVFP4-CrossRack", wl, spec)
        r_fused = simulate_method("NVL72-FusedHad-A2A", wl, spec)
        r_rail = simulate_method("RailAlign-NVL72-HierA2A", wl, spec)
        dedup = (
            wl.avg_remote_copies_flat / wl.avg_remote_racks_unique
            if wl.avg_remote_racks_unique > 0
            else 1.0
        )
        ib_cut = (
            r_flat_fp4.ib_bytes_per_gpu / r_rail.ib_bytes_per_gpu
            if r_rail.ib_bytes_per_gpu > 0
            else 1.0
        )
        print(
            f"{ep:>4d} {wl.num_racks:>5d} {wl.gpus_per_rack:>8d} {dedup:>5.2f}x "
            f"{r_bf16.total_us:>9.2f}us {r_flat_fp4.total_us:>9.2f}us "
            f"{r_fused.total_us:>10.2f}us {r_rail.total_us:>9.2f}us "
            f"{r_bf16.total_us / r_rail.total_us:>7.2f}x "
            f"{r_flat_fp4.total_us / r_rail.total_us:>9.2f}x {ib_cut:>6.2f}x"
        )

    # 4. Sparse Top-2 Un-Gated NVLS Multicast Waste (Dead End D4)
    print("\n[6] Sparse Top-2 Un-Gated NVLS Multicast vs Density-Gated NVL72-FusedHad-A2A (B=256, Zipf s=1.2):")
    print(
        f"{'EP':>4} {'Ungated-NVLS':>13} {'Gated-Fused':>12} {'Slowdown':>10} {'RX Waste':>9}"
    )
    for ep in [8, 32, 72]:
        wl2 = generate_zipf_routing(ep=ep, batch_tokens_per_gpu=256, top_k=2, zipf_s=1.2)
        r_ung = simulate_method("Ungated-NVLS-Top2", wl2, spec)
        r_gat = simulate_method("NVL72-FusedHad-A2A", wl2, spec)
        print(
            f"{ep:>4d} {r_ung.total_us:>11.2f}us {r_gat.total_us:>10.2f}us "
            f"{r_ung.total_us / r_gat.total_us:>9.2f}x {r_ung.multicast_waste_frac * 100:>8.1f}%"
        )


if __name__ == "__main__":
    main()
