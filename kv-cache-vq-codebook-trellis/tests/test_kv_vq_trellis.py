"""Unit and numerical-parity tests for kv-cache-vq-codebook-trellis."""

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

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


def test_fused_pq_lut_exact_fp64_parity():
    q_mat, k, v = generate_correlated_kv_workload(seq_len=256, head_dim=64, n_queries=4, seed=42)
    cb_k, codes_k = fit_pq_codebooks(k, group_size=4, num_centroids=64, n_iters=8, seed=1)
    cb_v, codes_v = fit_pq_codebooks(v, group_size=4, num_centroids=64, n_iters=8, seed=2)

    k_deq = dequantize_pq(cb_k, codes_k)
    v_deq = dequantize_pq(cb_v, codes_v)
    for i in range(q_mat.shape[0]):
        out_fused = fused_pq_lut_flash_decode(q_mat[i], cb_k, codes_k, cb_v, codes_v)
        out_deq = attention_decode_exact(q_mat[i], k_deq, v_deq)
        assert np.max(np.abs(out_fused - out_deq)) < 1e-12


def test_pq_1p5b_beats_scalar_int2_at_lower_bitwidth():
    q_mat, k, v = generate_correlated_kv_workload(seq_len=512, head_dim=64, n_queries=16, seed=2026)
    cb_k, codes_k = fit_pq_codebooks(k, group_size=4, num_centroids=64, n_iters=10, seed=10)
    cb_v, codes_v = fit_pq_codebooks(v, group_size=4, num_centroids=64, n_iters=10, seed=11)
    k_pq = dequantize_pq(cb_k, codes_k)
    v_pq = dequantize_pq(cb_v, codes_v)
    pq_k_mse = np.mean((k_pq - k) ** 2)
    pq_att_err = batch_attention_rel_err(q_mat, k, v, k_pq, v_pq)

    k_int2 = quantize_scalar_int2_novq(k)
    v_int2 = quantize_scalar_int2_novq(v)
    int2_k_mse = np.mean((k_int2 - k) ** 2)
    int2_att_err = batch_attention_rel_err(q_mat, k, v, k_int2, v_int2)

    assert pq_k_mse < 0.30 * int2_k_mse
    assert pq_att_err < 0.70 * int2_att_err


def test_tcq_1p5b_beats_scalar_int2_on_mse_and_attention():
    q_mat, k, v = generate_correlated_kv_workload(seq_len=256, head_dim=64, n_queries=16, seed=2026)
    k_tcq = quantize_tcq_matrix(k, block_size=16)
    v_tcq = quantize_tcq_matrix(v, block_size=16)
    tcq_mse = np.mean((k_tcq - k) ** 2)
    tcq_att_err = batch_attention_rel_err(q_mat, k, v, k_tcq, v_tcq)

    k_int2 = quantize_scalar_int2_novq(k)
    v_int2 = quantize_scalar_int2_novq(v)
    int2_mse = np.mean((k_int2 - k) ** 2)
    int2_att_err = batch_attention_rel_err(q_mat, k, v, k_int2, v_int2)

    assert tcq_mse < 0.50 * int2_mse
    assert tcq_att_err < 0.85 * int2_att_err


def test_decode_roofline_sram_wall():
    roof = compute_decode_roofline(seq_len=32768, head_dim=128)
    assert roof["Fused_PQ_LUT_1p5b"].fits_smem_228kb is True
    assert roof["Fused_PQ_LUT_1p5b"].codebook_kb == 16.0
    assert roof["Fused_PQ_LUT_1p5b"].hbm_compression_vs_fp16 > 10.6
    assert roof["FP16_FlashDecode"].qk_muls_at_32k // roof["Fused_PQ_LUT_1p5b"].qk_muls_at_32k == 512
    assert roof["Unfused_LargeCB_VQ"].fits_smem_228kb is False
    assert roof["Unfused_LargeCB_VQ"].codebook_kb == 1024.0


def test_needle_top1_recovery_beats_scalar_int2():
    q_mat, k, _ = generate_correlated_kv_workload(seq_len=512, head_dim=64, n_queries=16, seed=2026)
    cb_k, codes_k = fit_pq_codebooks(k, group_size=4, num_centroids=64, n_iters=10, seed=10)
    k_pq = dequantize_pq(cb_k, codes_k)
    k_tcq = quantize_tcq_matrix(k, block_size=16)
    k_int2 = quantize_scalar_int2_novq(k)

    exact_top1 = np.argmax(k @ q_mat.T, axis=0)
    pq_hit = float(np.mean(np.argmax(k_pq @ q_mat.T, axis=0) == exact_top1))
    tcq_hit = float(np.mean(np.argmax(k_tcq @ q_mat.T, axis=0) == exact_top1))
    int2_hit = float(np.mean(np.argmax(k_int2 @ q_mat.T, axis=0) == exact_top1))
    assert pq_hit > int2_hit
    assert tcq_hit > int2_hit
