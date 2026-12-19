"""Unit and numerical-parity tests for `fused-rope-qkv-rmsnorm-megakernel`."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    DecodeShape,
    model_hardware_metrics,
    persistent_qkv_rope_megakernel_fp64,
    reference_unfused_5stage_fp64,
    splitk_warpspec_qkv_megakernel_fp64,
    verify_numerical_parity,
)


def test_exact_fp64_parity_both_megakernels():
    p = verify_numerical_parity(seed=101)
    assert p["a1_max_err"] < 1e-13
    assert p["a2_max_err"] < 1e-13
    assert p["rope_norm_err"] < 1e-13


def test_single_token_decode_b1_exact():
    rng = np.random.default_rng(7)
    B, D, Hq, Hkv, dh = 1, 64, 4, 2, 16
    x = rng.standard_normal((B, D))
    gamma = rng.uniform(0.5, 2.0, size=D)
    W = rng.standard_normal(((Hq + 2 * Hkv) * dh, D)) * 0.1
    ang = rng.uniform(-math.pi, math.pi, size=(B, 1, dh // 2))
    slots = np.array([19])
    q_r, kc_r, vc_r = reference_unfused_5stage_fp64(x, gamma, W, np.cos(ang), np.sin(ang), slots, Hq, Hkv, dh, 32)
    q_1, kc_1, vc_1 = persistent_qkv_rope_megakernel_fp64(x, gamma, W, np.cos(ang), np.sin(ang), slots, Hq, Hkv, dh, 32)
    q_2, kc_2, vc_2 = splitk_warpspec_qkv_megakernel_fp64(x, gamma, W, np.cos(ang), np.sin(ang), slots, Hq, Hkv, dh, 32, split_k=4)
    assert np.max(np.abs(q_1 - q_r)) < 1e-13
    assert np.max(np.abs(kc_2 - kc_r)) < 1e-13
    assert np.max(np.abs(vc_1 - vc_r)) < 1e-13


def test_kv_scatter_writes_only_target_slots():
    rng = np.random.default_rng(13)
    B, D, Hq, Hkv, dh, kv_size = 3, 32, 4, 2, 8, 20
    x = rng.standard_normal((B, D))
    gamma = np.ones(D)
    W = rng.standard_normal(((Hq + 2 * Hkv) * dh, D))
    ang = np.zeros((B, 1, dh // 2))
    slots = np.array([2, 7, 15])
    _, kc, vc = persistent_qkv_rope_megakernel_fp64(x, gamma, W, np.cos(ang), np.sin(ang), slots, Hq, Hkv, dh, kv_size)
    untouched = [i for i in range(kv_size) if i not in set(slots.tolist())]
    assert np.all(kc[untouched] == 0.0)
    assert np.all(vc[untouched] == 0.0)


def test_launch_and_intermediate_hbm_elimination():
    s = DecodeShape("Test-8B-B1", 1, 4096, 32, 8, 128, 32)
    m = model_hardware_metrics(s)
    assert m["alg1"].launches_per_layer == 1
    assert m["alg2"].launches_per_layer == 1
    assert m["alg1"].intermediate_hbm_bytes == 0
    assert m["alg2"].intermediate_hbm_bytes == 0
    assert m["d1"].launches_per_layer == 5
    assert m["d1"].layer_time_us > 1.35 * m["alg2"].layer_time_us


def test_splitk_beats_naive_scratchpad_dead_end():
    s = DecodeShape("Test-70B-B16", 16, 8192, 64, 8, 128, 80)
    m = model_hardware_metrics(s)
    assert m["d3"].intermediate_hbm_bytes > 0
    assert m["alg2"].total_hbm_bytes < m["d3"].total_hbm_bytes
    assert m["alg2"].layer_time_us < m["d3"].layer_time_us


def test_scale_invariance_of_rmsnorm_qkv():
    rng = np.random.default_rng(55)
    B, D, Hq, Hkv, dh = 2, 32, 2, 2, 8
    x = rng.standard_normal((B, D)) * 3.0
    gamma = rng.uniform(0.5, 1.5, size=D)
    W = rng.standard_normal(((Hq + 2 * Hkv) * dh, D))
    ang = rng.uniform(-1.0, 1.0, size=(B, 1, dh // 2))
    slots = np.array([0, 1])
    q1, _, _ = persistent_qkv_rope_megakernel_fp64(x, gamma, W, np.cos(ang), np.sin(ang), slots, Hq, Hkv, dh, 8, eps=0.0)
    q2, _, _ = persistent_qkv_rope_megakernel_fp64(7.0 * x, gamma, W, np.cos(ang), np.sin(ang), slots, Hq, Hkv, dh, 8, eps=0.0)
    assert np.max(np.abs(q1 - q2)) < 1e-12
