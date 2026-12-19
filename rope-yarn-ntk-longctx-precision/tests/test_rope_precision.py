"""Unit and numerical-precision tests for `rope-yarn-ntk-longctx-precision/`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    measure_phase_aliasing_and_invariance,
    mod2pi_compensated_rope,
    naive_bf16_rope,
    naive_fp16_rope,
    naive_fp32_unreduced_rope,
    to_bf16,
    uniform_pi_inv_freq,
    yarn_inv_freq_and_temp,
)


def test_bf16_ulp_collapse_at_1m_and_10m():
    p1m = np.arange(1_000_000, 1_000_128, dtype=np.float32)
    assert len(np.unique(to_bf16(p1m))) == 1
    p10m = np.arange(10_000_000, 10_000_128, dtype=np.float32)
    assert len(np.unique(to_bf16(p10m))) == 1


def test_mod2pi_compensated_rope_exact_at_10m():
    res = measure_phase_aliasing_and_invariance(base_pos=10_000_000, window=128, d_h=128, scale=128.0)
    assert res["cw64_max_rot_err"] < 1e-13
    assert res["cw32_max_rot_err"] < 1e-6
    assert res["cwbf_max_rot_err"] < 0.01
    assert res["rel_dot_err_cw64"] < 1e-10


def test_naive_fp16_overflows_above_65536():
    inv_f, _ = yarn_inv_freq_and_temp(d_h=64, scale=32.0)
    c, s = naive_fp16_rope(np.array([1_000_000, 1_000_001]), inv_f)
    assert not np.any(np.isfinite(c))
    assert not np.any(np.isfinite(s))


def test_naive_fp32_unreduced_degrades_severely_at_10m():
    res = measure_phase_aliasing_and_invariance(base_pos=10_000_000, window=128, d_h=128, scale=128.0)
    assert res["naive_fp32_max_rot_err"] > 0.40
    assert res["rel_dot_err_naive_f32"] > 0.02


def test_yarn_preserves_high_frequency_local_resolution_vs_uniform_pi():
    w_yarn, mscale = yarn_inv_freq_and_temp(d_h=128, scale=128.0)
    w_pi = uniform_pi_inv_freq(d_h=128, scale=128.0)
    assert np.isclose(w_yarn[0], 1.0)
    assert np.isclose(w_pi[0], 1.0 / 128.0)
    assert mscale > 1.4


def test_cw_bf16_eliminates_position_aliasing():
    inv_f, _ = yarn_inv_freq_and_temp(d_h=64, scale=128.0)
    pos = np.arange(10_000_000, 10_000_064, dtype=np.int64)
    c_cw, s_cw = mod2pi_compensated_rope(pos, inv_f, output_dtype="bf16")
    c_nv, s_nv = naive_bf16_rope(pos, inv_f)
    assert len(set(zip(c_cw[:, 0].tolist(), s_cw[:, 0].tolist()))) >= 60
    assert len(set(zip(c_nv[:, 0].tolist(), s_nv[:, 0].tolist()))) == 1
