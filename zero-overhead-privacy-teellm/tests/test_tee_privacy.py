"""Unit, numerical-parity, and cryptographic security tests for zero-overhead-privacy-teellm."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from tee_crypto_sim import (  # noqa: E402
    B200_TEEIO,
    DEEPSEEK_671B,
    H100_CC,
    LLAMA_70B,
    NIC_100G_SW_ENC,
    NIC_400G_HW_ENC,
    AuthenticationError,
    EncryptedKvPage,
    ReplayError,
    ReplayGuard,
    double_buffered_makespan_us,
    optimal_coalescing_slab_bytes,
    q_enckv_decrypt_and_unpack,
    q_enckv_pack_and_encrypt,
    run_all_benchmarks,
    run_qenckv_accuracy_and_security_suite,
    simulate_decode_step,
    simulate_disaggregated_pd_transfer,
    simulate_fhe_vs_tee_70b_decode,
    simulate_multitenant_lora_swap,
    simulate_training_step,
    transfer_time_us,
)


def test_coalescing_slab_bound_exact():
    for gpu in (H100_CC, B200_TEEIO):
        for eps in (0.02, 0.05, 0.10):
            b_star = optimal_coalescing_slab_bytes(gpu.pcie_tee_fix_us, gpu.pcie_tee_gbs, eps)
            assert b_star % 4096 == 0
            t_tot = transfer_time_us(b_star, b_star, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us)
            t_pay = b_star / (gpu.pcie_tee_gbs * 1000.0)
            assert (t_tot - t_pay) / t_pay <= eps + 1e-9


def test_double_buffered_makespan_monotonic_in_k():
    t_block = double_buffered_makespan_us(1200.0, 500.0, k_chunks=1)
    t_k2 = double_buffered_makespan_us(1200.0, 500.0, k_chunks=2)
    t_k8 = double_buffered_makespan_us(1200.0, 500.0, k_chunks=8)
    assert t_block == pytest.approx(1700.0)
    assert t_k2 == pytest.approx(1450.0)
    assert t_k8 == pytest.approx(1262.5)
    assert t_k8 < t_k2 < t_block


def test_b200_teeio_sub_3pct_serving_and_training():
    for model in (LLAMA_70B, DEEPSEEK_671B):
        plain_qkv = simulate_decode_step(B200_TEEIO, model, mode="plaintext_qkv")
        pipe_qenc = simulate_decode_step(B200_TEEIO, model, mode="coalesced_pipe_qenckv")
        ovh_pct = ((pipe_qenc["t_total_ms"] - plain_qkv["t_total_ms"]) / plain_qkv["t_total_ms"]) * 100.0
        assert 0.0 < ovh_pct < 3.0

        plain_tr = simulate_training_step(B200_TEEIO, model, mode="plaintext_baseline")
        pipe_tr = simulate_training_step(B200_TEEIO, model, mode="coalesced_pipe_tee")
        tr_ovh_pct = ((pipe_tr["t_total_ms"] - plain_tr["t_total_ms"]) / plain_tr["t_total_ms"]) * 100.0
        assert 0.0 < tr_ovh_pct < 3.0


def test_dead_end_1_4kb_uncoalesced_blowup():
    plain = simulate_decode_step(H100_CC, LLAMA_70B, mode="plaintext_bf16")
    naive = simulate_decode_step(H100_CC, LLAMA_70B, mode="naive_4kb_uncoalesced")
    assert naive["t_total_ms"] / plain["t_total_ms"] > 15.0


def test_dead_end_2_disaggregated_pd_100g_vs_compressed():
    bad = simulate_disaggregated_pd_transfer(
        H100_CC, LLAMA_70B, NIC_100G_SW_ENC, prompt_len=16384, use_qenckv=False, pipelined=False
    )
    mla = simulate_disaggregated_pd_transfer(
        H100_CC, DEEPSEEK_671B, NIC_100G_SW_ENC, prompt_len=16384, use_qenckv=True, pipelined=True
    )
    ib400 = simulate_disaggregated_pd_transfer(
        B200_TEEIO, LLAMA_70B, NIC_400G_HW_ENC, prompt_len=16384, use_qenckv=True, pipelined=True
    )
    assert bad["ttft_overhead_pct"] > 400.0
    assert mla["ttft_overhead_pct"] < 12.0
    assert ib400["ttft_overhead_pct"] < 7.0


def test_dead_end_3_fhe_70b_infeasibility():
    res = simulate_fhe_vs_tee_70b_decode(tee_step_ms=4.15)
    assert res["fhe_slowdown_x"] > 50000.0
    assert res["fhe_ms_per_tok"] > 200000.0


def test_dead_end_4_lora_attestation_amortization():
    for gpu in (H100_CC, B200_TEEIO):
        res = simulate_multitenant_lora_swap(gpu)
        assert res["naive_overhead_pct"] > 70.0
        assert res["opt_overhead_pct"] < 3.5
        assert res["speedup_x"] > 1.65


def test_qenckv_aead_tamper_splice_swap_and_replay_rejection():
    rng = np.random.default_rng(123)
    key = hashlib.sha256(b"unit-test-key").digest()
    kv = rng.standard_normal((32, 512)).astype(np.float32)

    enc = q_enckv_pack_and_encrypt(kv, key, tenant_id=1, seq_id=2, layer_id=3, page_idx=4, epoch=10)
    guard = ReplayGuard()
    rec = q_enckv_decrypt_and_unpack(enc, key, 1, 2, 3, 4, replay_guard=guard)
    assert rec.shape == kv.shape

    # Bit-flip rejection
    bad_ct = bytearray(enc.ciphertext)
    bad_ct[5] ^= 0x80
    with pytest.raises(AuthenticationError):
        q_enckv_decrypt_and_unpack(
            EncryptedKvPage(**{**enc.__dict__, "ciphertext": bytes(bad_ct)}), key, 1, 2, 3, 4
        )

    # Cross-tenant splice rejection
    with pytest.raises(AuthenticationError):
        q_enckv_decrypt_and_unpack(enc, key, 999, 2, 3, 4)

    # Page swap rejection
    with pytest.raises(AuthenticationError):
        q_enckv_decrypt_and_unpack(enc, key, 1, 2, 3, 5)

    # Epoch replay rejection
    with pytest.raises(ReplayError):
        q_enckv_decrypt_and_unpack(enc, key, 1, 2, 3, 4, replay_guard=guard)


def test_qenckv_outlier_fidelity_and_determinism():
    s1 = run_qenckv_accuracy_and_security_suite(seed=42)
    s2 = run_qenckv_accuracy_and_security_suite(seed=42)
    assert s1 == s2
    assert s1["compression_ratio"] > 3.4
    assert s1["rel_l2_outlier_protected"] < s1["rel_l2_outlier_naive"] * 0.45
    assert s1["attn_cos_outlier_protected"] > 0.99
    assert s1["attacks_rejected"] == 4


def test_full_benchmark_determinism():
    assert run_all_benchmarks() == run_all_benchmarks()
