"""Deterministic verification script for ssm-hybrid-state-routing.

Checks:
  1. Exact algebraic parity (< 1e-12) for:
     - Causal Softmax Attention (parallel vs. incremental KV-cache decode, full & SWA)
     - Mamba-2 SSD (recurrent vs. quadratic semiseparable dual vs. chunkwise dual)
     - Gated DeltaNet (step-by-step recurrence vs. chunkwise WY parallel form)
     - Gated DeltaNet exact rank-1 overwrite & orthogonal slot isolation (< 1e-12)
  2. All 5 stress-test benchmarks (MQAR + SIR law, Trained MQAR, Variable-Overwrite,
     Long-range NIAH + Hybrid Layer Placement, and H100 Roofline).
  3. Consistency against claim.json (if present).
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np

from models import (
    causal_softmax_attention_decode,
    causal_softmax_attention_parallel,
    gated_deltanet_chunkwise_wy,
    gated_deltanet_recurrent,
    mamba2_ssd_chunkwise,
    mamba2_ssd_quadratic,
    mamba2_ssd_recurrent,
)
from benchmarks import run_all_benchmarks
from roofline import memory_crossover_length, state_capacity_walls


def verify_exact_identities() -> dict[str, float]:
    rng = np.random.default_rng(20261218)
    L, d_k, d_v = 73, 16, 20
    Q = rng.standard_normal((L, d_k))
    K = rng.standard_normal((L, d_k))
    K = K / np.linalg.norm(K, axis=-1, keepdims=True)
    V = rng.standard_normal((L, d_v))
    alpha = rng.uniform(0.85, 0.999, size=L)
    beta = rng.uniform(0.1, 1.5, size=L)
    S0 = rng.standard_normal((d_v, d_k)) * 0.2

    # 1. Attention parallel vs. decode (global & SWA)
    y_att_p = causal_softmax_attention_parallel(Q, K, V)
    y_att_d = causal_softmax_attention_decode(Q, K, V)
    err_attn = float(np.max(np.abs(y_att_p - y_att_d)))
    assert err_attn < 1e-12, f"Attention parity failed: {err_attn}"

    y_swa_p = causal_softmax_attention_parallel(Q, K, V, window_size=13)
    y_swa_d = causal_softmax_attention_decode(Q, K, V, window_size=13)
    err_swa = float(np.max(np.abs(y_swa_p - y_swa_d)))
    assert err_swa < 1e-12, f"SWA parity failed: {err_swa}"

    # 2. Mamba-2 SSD recurrent vs. quadratic vs. chunkwise (with non-zero S0 and non-divisible L=73)
    y_ssd_r, s_ssd_r = mamba2_ssd_recurrent(Q, K, V, alpha, S0=S0)
    y_ssd_q = mamba2_ssd_quadratic(Q, K, V, alpha, S0=S0)
    y_ssd_c, s_ssd_c = mamba2_ssd_chunkwise(Q, K, V, alpha, chunk_size=16, S0=S0)
    err_ssd_q = float(np.max(np.abs(y_ssd_r - y_ssd_q)))
    err_ssd_c = float(np.max(np.abs(y_ssd_r - y_ssd_c)))
    err_ssd_s = float(np.max(np.abs(s_ssd_r - s_ssd_c)))
    assert err_ssd_q < 1e-12, f"SSD quadratic parity failed: {err_ssd_q}"
    assert err_ssd_c < 1e-12, f"SSD chunkwise Y parity failed: {err_ssd_c}"
    assert err_ssd_s < 1e-12, f"SSD chunkwise S parity failed: {err_ssd_s}"

    # 3. Gated DeltaNet recurrent vs. chunkwise WY parallel form (with S0, non-divisible L=73)
    y_dn_r, s_dn_r = gated_deltanet_recurrent(Q, K, V, alpha, beta, S0=S0, use_delta_overwrite=True)
    y_dn_w, s_dn_w = gated_deltanet_chunkwise_wy(Q, K, V, alpha, beta, chunk_size=16, S0=S0)
    err_dn_y = float(np.max(np.abs(y_dn_r - y_dn_w)))
    err_dn_s = float(np.max(np.abs(s_dn_r - s_dn_w)))
    assert err_dn_y < 1e-12, f"DeltaNet WY Y parity failed: {err_dn_y}"
    assert err_dn_s < 1e-12, f"DeltaNet WY S parity failed: {err_dn_s}"

    # 4. Exact rank-1 overwrite & orthogonal slot isolation
    G = rng.standard_normal((d_k, d_k))
    Q_orth, _ = np.linalg.qr(G)
    k0, k1 = Q_orth[0], Q_orth[1]
    v0_old = rng.standard_normal(d_v)
    v1_idle = rng.standard_normal(d_v)
    v0_new = rng.standard_normal(d_v)
    K_ow = np.vstack([k0, k1, k0])
    V_ow = np.vstack([v0_old, v1_idle, v0_new])
    Q_ow = np.vstack([k0, k1, k0])
    _, S_ow = gated_deltanet_recurrent(
        Q_ow, K_ow, V_ow, np.ones(3), np.ones(3), use_delta_overwrite=True
    )
    err_ow_hot = float(np.max(np.abs(S_ow @ k0 - v0_new)))
    err_ow_cold = float(np.max(np.abs(S_ow @ k1 - v1_idle)))
    assert err_ow_hot < 1e-12, f"DeltaNet exact overwrite failed: {err_ow_hot}"
    assert err_ow_cold < 1e-12, f"DeltaNet orthogonal isolation failed: {err_ow_cold}"

    return {
        "attn_parity_err": err_attn,
        "swa_parity_err": err_swa,
        "ssd_quad_err": err_ssd_q,
        "ssd_chunk_y_err": err_ssd_c,
        "ssd_chunk_s_err": err_ssd_s,
        "deltanet_wy_y_err": err_dn_y,
        "deltanet_wy_s_err": err_dn_s,
        "deltanet_exact_overwrite_err": err_ow_hot,
        "deltanet_ortho_isolation_err": err_ow_cold,
    }


def main() -> int:
    t0 = time.perf_counter()
    identities = verify_exact_identities()
    summary = run_all_benchmarks(verbose=False)

    # Assert key scientific claims
    mqar = summary["mqar_capacity"]
    assert mqar["by_M"][128]["exact_softmax_attn_acc"] == 1.0
    assert mqar["by_M"][128]["hybrid_25pct_attn_acc"] == 1.0
    assert mqar["by_M"][32]["gated_deltanet_ortho_acc"] == 1.0
    assert mqar["by_M"][128]["mamba2_ssd_a100_acc"] < 0.80
    assert mqar["by_M"][128]["mamba2_ssd_a098_acc"] < 0.55
    assert mqar["by_M"][128]["gated_deltanet_b100_acc"] < 0.40

    # SIR empirical match for M >= 16 within 5%
    for rec in mqar["sir_validation"]:
        if rec["M"] >= 16:
            assert rec["rel_err"] < 0.05, f"SIR mismatch at M={rec['M']}: {rec}"

    # Trained MQAR: over-capacity collapse for pure SSM/DeltaNet, solved by Attn & Hybrid
    tr = summary["trained_mqar"]["regimes"]
    assert tr[32]["exact_softmax_attn"]["val_acc"] >= 0.99
    assert tr[32]["hybrid_deltanet_attn"]["val_acc"] >= 0.95
    assert tr[32]["mamba2_ssd"]["val_acc"] < 0.85
    assert tr[32]["gated_deltanet"]["val_acc"] < 0.60

    # Variable-overwrite tracking (U=8)
    ow8 = summary["variable_overwrite"]["by_overwrites"][8]
    assert ow8["gated_deltanet_exact"]["overall"] == 1.0
    assert ow8["gated_deltanet_exact"]["hot"] == 1.0
    assert ow8["gated_deltanet_exact"]["cold"] == 1.0
    assert ow8["mamba2_ssd_a100"]["hot"] < 0.35
    assert ow8["mamba2_ssd_a090"]["cold"] == 0.0
    assert abs(ow8["mamba2_ssd_a098"]["overall"] - ow8["deltanet_no_overwrite_a098"]["overall"]) < 1e-12
    assert ow8["deltanet_no_overwrite_a098"]["hot"] < 0.85

    # Long-range NIAH
    niah16 = summary["long_range_niah"]["by_needle_len"][16]
    niah64 = summary["long_range_niah"]["by_needle_len"][64]
    assert niah16[8192]["gated_deltanet_selective"] == 1.0
    assert niah16[8192]["swa_256"] == 0.0
    assert niah16[8192]["mamba2_ssd_a0995"] < 0.10
    assert niah64[8192]["jamba_12_5pct_hybrid"] == 1.0
    assert niah64[8192]["zamba_shared_kv_hybrid"] == 1.0
    assert niah64[8192]["gated_deltanet_selective"] < 0.70
    assert niah64[8192]["samba_ssm_plus_swa256"] < 0.70

    # Hybrid placement (2-hop)
    plc = summary["hybrid_placement"]["placements"]
    assert plc["uniform"]["hop2_acc"] == 1.0
    assert plc["all"]["hop2_acc"] == 1.0
    assert plc["final"]["hop2_acc"] < 0.65
    assert plc["early"]["hop2_acc"] < 0.65
    assert plc["none"]["hop2_acc"] < 0.40

    # Roofline & crossover invariants
    assert summary["memory_crossover_L"] == 256.0
    r1m = {r["arch"]: r for r in summary["roofline"] if r["seq_len"] == 1048576}
    assert r1m["Full-Attention-100pct (GQA-8)"]["fits_h100_80gb"] is False
    assert r1m["Jamba-12.5pct (Uniform 1:7)"]["fits_h100_80gb"] is True
    assert r1m["Zamba-SharedKV (25% Attn, 1 Shared KV)"]["fits_h100_80gb"] is True
    assert r1m["Pure-SSM-0pct (Mamba-2 / DeltaNet)"]["mem_reduction_vs_full"] > 3900.0

    # Check claim.json if present
    claim_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "claim.json")
    if os.path.exists(claim_path):
        with open(claim_path, "r", encoding="utf-8") as f:
            claim = json.load(f)
        assert claim["lab"] == "ssm-hybrid-state-routing"
        assert claim["verified_claims"]["memory_crossover_L"] == 256.0

    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s")
    print(f"Max algebraic parity error: {max(identities.values()):.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
