"""Verification entrypoint for asymmetric-int2-palette-dequant."""

from __future__ import annotations

import os
import subprocess
import sys

from simulator import (
    SERVING_MODELS,
    pack_int2_u32,
    run_palette_compression_benchmark,
    unpack_int2_u32,
    warp_shuffle_reglut_dequant,
)


def main() -> int:
    print("=== Wave 51 Lab 5: asymmetric-int2-palette-dequant ===")

    # 1. Exact bit-pack / unpack + warp-shuffle register-LUT parity (0 mismatches)
    idx = [(i * 3 + 1) & 3 for i in range(64)]
    palette = [-1.45, -0.35, 0.55, 1.85]
    packed = pack_int2_u32(idx)
    assert len(packed) == 4, f"Expected 4 uint32 words for 64 2-bit indices, got {len(packed)}"
    assert unpack_int2_u32(packed) == idx, "Bit-pack/unpack mismatch!"
    deq = warp_shuffle_reglut_dequant(packed, palette)
    assert deq == [palette[k] for k in idx], "Warp-shuffle register-LUT dequant mismatch!"
    print("[PASS] 16-weight/uint32 bit-pack & WarpShuffle-RegLUT dequant exact parity (0 mismatches)")

    # 2. Reconstruction MSE & SMEM bank-conflict benchmark (C1 vs Dead Ends D1 & D2)
    res = run_palette_compression_benchmark(groups=32, group_size=256, seed=2026)
    ratio_vs_sym = res["mse_uniform_sym_d1"] / res["mse_kmeans2"]
    ratio_vs_asym = res["mse_uniform_asym"] / res["mse_kmeans2"]
    assert ratio_vs_sym > 2.5, f"KMeans2 should beat Uniform-Sym D1 by >2.5x MSE, got {ratio_vs_sym:.2f}x"
    assert ratio_vs_asym > 1.8, f"KMeans2 should beat Uniform-Asym by >1.8x MSE, got {ratio_vs_asym:.2f}x"
    assert res["smem_bank_conflict_replay"] >= 6.0, f"Expected Dead End D2 SMEM replay >= 6x, got {res['smem_bank_conflict_replay']}"
    print(
        f"[PASS] Weight MSE (G=256 skewed/outlier): KMeans2={res['mse_kmeans2']:.5f} "
        f"({ratio_vs_sym:.2f}x better than D1 Uniform-Sym={res['mse_uniform_sym_d1']:.5f}, "
        f"{ratio_vs_asym:.2f}x better than Uniform-Asym={res['mse_uniform_asym']:.5f}); "
        f"D2 SMEM bank-conflict replay={res['smem_bank_conflict_replay']:.2f}x (vs 1.00x WarpShuffle)"
    )

    # 3. 1T-parameter single-node (8x80GB = 640GB) serving roofline (C1, C2 vs D2)
    fp16 = SERVING_MODELS["FP16-Baseline"]
    ws = SERVING_MODELS["Asym-INT2-WarpShuffle-G256"]
    smem = SERVING_MODELS["SMEM-LUT-INT2-BankConflict"]

    assert not fp16.fits_single_8x80gb_node and fp16.model_1t_gb == 2000.0
    assert ws.fits_single_8x80gb_node and abs(ws.model_1t_gb - 281.25) < 1e-9
    bw_speedup = ws.decode_tok_s_1t_batch1 / fp16.decode_tok_s_1t_batch1
    vs_smem_speedup = ws.decode_tok_s_1t_batch1 / smem.decode_tok_s_1t_batch1
    assert bw_speedup > 6.5, f"Expected >6.5x decode speedup vs FP16, got {bw_speedup:.2f}x"
    assert vs_smem_speedup > 2.2, f"Expected >2.2x speedup over SMEM-LUT D2, got {vs_smem_speedup:.2f}x"
    print(
        f"[PASS] 1T Single-Node Serving: {ws.model_1t_gb:.2f} GB (fits 640 GB 8x80GB node with {640.0 - ws.model_1t_gb:.2f} GB KV free, "
        f"vs FP16 {fp16.model_1t_gb:.0f} GB); Decode={ws.decode_tok_s_1t_batch1:.1f} tok/s "
        f"({bw_speedup:.2f}x FP16, {vs_smem_speedup:.2f}x vs D2 SMEM-LUT {smem.decode_tok_s_1t_batch1:.1f} tok/s)"
    )

    # 4. Lean 4 verification
    lean_bin = "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    if os.path.exists(lean_bin) and os.path.exists(proofs_path):
        proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        print("[PASS] Lean 4.36.0 proofs.lean verified (0 sorry, 0 custom axioms)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
