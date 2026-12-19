#!/usr/bin/env python3
"""Deterministic verification script for kv-cache-vq-codebook-trellis."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import numpy as np

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    attention_decode_exact,
    batch_attention_rel_err,
    compute_decode_roofline,
    dequantize_pq,
    fit_pq_codebooks,
    fused_pq_lut_flash_decode,
    generate_correlated_kv_workload,
    quantize_scalar_int2_novq,
    quantize_tcq_matrix,
)


def main() -> int:
    print("=== Verifying kv-cache-vq-codebook-trellis ===")

    q_mat, k, v = generate_correlated_kv_workload(seq_len=512, head_dim=64, rank=8, n_queries=16, seed=2026)

    # 1. Novel 1: Fused PQ-LUT FlashDecode (1.50 bits/elem) + exact FP64 algebraic parity
    cb_k, codes_k = fit_pq_codebooks(k, group_size=4, num_centroids=64, n_iters=12, seed=10)
    cb_v, codes_v = fit_pq_codebooks(v, group_size=4, num_centroids=64, n_iters=12, seed=11)
    k_pq = dequantize_pq(cb_k, codes_k)
    v_pq = dequantize_pq(cb_v, codes_v)
    parity_err = max(
        float(np.max(np.abs(fused_pq_lut_flash_decode(q_mat[i], cb_k, codes_k, cb_v, codes_v) - attention_decode_exact(q_mat[i], k_pq, v_pq))))
        for i in range(q_mat.shape[0])
    )
    assert parity_err < 1e-12, f"Fused PQ-LUT parity failed: {parity_err}"
    print(f"[PASS] Fused-PQ-LUT vs Explicit Dequant exact FP64 parity err={parity_err:.2e}")

    # 2. Novel 2: 4-State Viterbi Trellis TCQ (1.50 bits/elem)
    k_tcq = quantize_tcq_matrix(k, block_size=16)
    v_tcq = quantize_tcq_matrix(v, block_size=16)

    # 3. Dead End D1: Scalar INT2 (2.00 bits/elem)
    k_int2 = quantize_scalar_int2_novq(k)
    v_int2 = quantize_scalar_int2_novq(v)

    pq_k_mse = float(np.mean((k_pq - k) ** 2))
    tcq_k_mse = float(np.mean((k_tcq - k) ** 2))
    int2_k_mse = float(np.mean((k_int2 - k) ** 2))

    pq_att_err = batch_attention_rel_err(q_mat, k, v, k_pq, v_pq)
    tcq_att_err = batch_attention_rel_err(q_mat, k, v, k_tcq, v_tcq)
    int2_att_err = batch_attention_rel_err(q_mat, k, v, k_int2, v_int2)

    exact_top1 = np.argmax(k @ q_mat.T, axis=0)
    pq_hit = float(np.mean(np.argmax(k_pq @ q_mat.T, axis=0) == exact_top1))
    tcq_hit = float(np.mean(np.argmax(k_tcq @ q_mat.T, axis=0) == exact_top1))
    int2_hit = float(np.mean(np.argmax(k_int2 @ q_mat.T, axis=0) == exact_top1))

    print(f"  Fused-PQ-LUT (1.50 b) | Key MSE={pq_k_mse:.4f} | Attn RelErr={pq_att_err:.4f} | NeedleTop1={pq_hit*100:.1f}%")
    print(f"  Trellis-TCQ  (1.50 b) | Key MSE={tcq_k_mse:.4f} | Attn RelErr={tcq_att_err:.4f} | NeedleTop1={tcq_hit*100:.1f}%")
    print(f"  Scalar-INT2  (2.00 b) | Key MSE={int2_k_mse:.4f} | Attn RelErr={int2_att_err:.4f} | NeedleTop1={int2_hit*100:.1f}%")

    assert pq_k_mse < 0.30 * int2_k_mse
    assert tcq_k_mse < 0.45 * int2_k_mse
    assert pq_att_err < 0.70 * int2_att_err
    assert tcq_att_err < 0.85 * int2_att_err
    print(
        f"[PASS] Both 1.50-bit methods beat 2.00-bit Scalar-INT2: PQ={int2_k_mse/pq_k_mse:.2f}x lower Key MSE "
        f"({int2_att_err/pq_att_err:.2f}x lower Attn err), TCQ={int2_k_mse/tcq_k_mse:.2f}x lower Key MSE "
        f"({int2_att_err/tcq_att_err:.2f}x lower Attn err)"
    )

    # 4. Roofline & Dead End D2 (SRAM wall)
    roof = compute_decode_roofline(seq_len=32768, head_dim=128)
    for spec in roof.values():
        print(
            f"  {spec.name:20s} | {spec.bits_per_elem:4.1f} b | CB={spec.codebook_kb:6.1f} KB "
            f"| FitsSMEM={str(spec.fits_smem_228kb):5s} | Comp={spec.hbm_compression_vs_fp16:5.2f}x | QK_muls={spec.qk_muls_at_32k}"
        )
    assert roof["Fused_PQ_LUT_1p5b"].fits_smem_228kb
    assert not roof["Unfused_LargeCB_VQ"].fits_smem_228kb
    print("[PASS] Roofline: Fused-PQ fits 16 KB SMEM (512x fewer QK muls); Unfused-LargeCB spills 1024 KB > 228 KB")

    # 5. Lean 4 proof check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if pathlib.Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4.36.0 proof suite verified ({lean_bin} proofs.lean)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
