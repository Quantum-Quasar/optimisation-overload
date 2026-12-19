"""
Pytest suite for frontier-opt-r4-kahan-compensated-online-lse.
"""

from __future__ import annotations

import os
import subprocess
import numpy as np

import sim


def test_twosum_exact_eft_ieee_float32():
    """Verify IEEE-754 float32 TwoSum satisfies float64(s) + float64(e) == float64(a) + float64(b)
    across arbitrary magnitudes and sign orders (no |a| >= |b| requirement)."""
    rng = np.random.default_rng(7)
    a = (rng.standard_normal(4096) * (10.0 ** rng.uniform(-4, 6, size=4096))).astype(np.float32)
    b = (rng.standard_normal(4096) * (10.0 ** rng.uniform(-4, 6, size=4096))).astype(np.float32)
    s, e = sim.two_sum_f32(a, b)
    exact = a.astype(np.float64) + b.astype(np.float64)
    reconstructed = s.astype(np.float64) + e.astype(np.float64)
    assert np.allclose(reconstructed, exact, rtol=0.0, atol=0.0)


def test_twoprod_exact_eft_ieee_float32():
    """Verify Dekker TwoProd in float32 satisfies float64(p) + float64(e) == float64(a) * float64(b)."""
    rng = np.random.default_rng(11)
    a = rng.uniform(-100.0, 100.0, size=2048).astype(np.float32)
    b = rng.uniform(-100.0, 100.0, size=2048).astype(np.float32)
    p, e = sim.two_prod_f32(a, b)
    exact = a.astype(np.float64) * b.astype(np.float64)
    reconstructed = p.astype(np.float64) + e.astype(np.float64)
    assert np.allclose(reconstructed, exact, rtol=0.0, atol=0.0)


def test_dot2_beats_naive_fp32_by_100000x():
    """Ogita-Rump-Oishi Dot2 cuts ill-conditioned 128K dot product error by >100,000x in pure FP32."""
    a, b = sim.make_ill_conditioned_dot(131_072, cond_scale=1e4, seed=99)
    ref = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    naive = float(sim.tiled_naive_dot_f32(a, b))
    dot2 = float(sim.tiled_dot2_f32(a, b))
    rel_naive = abs(naive - ref) / abs(ref)
    rel_dot2 = abs(dot2 - ref) / abs(ref)
    assert rel_dot2 < 1e-7
    assert rel_naive / rel_dot2 > 100_000.0


def test_compensated_online_lse_1m_context():
    """Single-pass TwoSum online LSE reduces 1M-context attention output error by >500x."""
    logits, values = sim.make_long_context_logits(1_048_576, seed=2026)
    lse_ref, out_ref, _ = sim.online_lse_fp64_ref(logits, values)
    lse_naive, out_naive, _ = sim.online_lse_naive_fast_f32(logits, values)
    lse_comp, out_comp, _ = sim.online_lse_compensated_f32(logits, values)

    assert abs(lse_comp - lse_ref) < abs(lse_naive - lse_ref) / 40.0
    out_err_naive = abs(out_naive - out_ref) / abs(out_ref)
    out_err_comp = abs(out_comp - out_ref) / abs(out_ref)
    assert out_err_comp < 1e-8
    assert out_err_naive / out_err_comp > 500.0


def test_fasttwosum_fails_on_late_magnitude_spike():
    """Unprotected FastTwoSum breaks (>50% error) when |x_new| >> |s_running|, while TwoSum succeeds."""
    N = 131_072
    x = np.full(N, 0.3, dtype=np.float32)
    x[N - 2048 : N - 1024] = np.float32(1e9)
    x[N - 1024 : N] = np.float32(-1e9)
    ref = float(np.sum(x.astype(np.float64)))
    err_fast = abs(float(sim.tiled_fasttwosum_sum_f32(x)) - ref) / abs(ref)
    err_two = abs(float(sim.tiled_twosum_sum_f32(x)) - ref) / abs(ref)
    assert err_fast > 0.50
    assert err_two < 1e-5


def test_h100_1m_zero_wall_clock_stall():
    """TwoSum-1Pass-FP32 hides its 6 extra register FLOPs behind HBM3 bandwidth (0% stall, 2x vs 2-pass)."""
    h = sim.model_h100_1m_online_lse(1_048_576)
    assert h["TwoSum-1Pass-FP32"]["wall_ms"] == h["Naive-1Pass-FP32"]["wall_ms"]
    assert h["TwoPass-FP32"]["wall_ms"] >= 1.99 * h["TwoSum-1Pass-FP32"]["wall_ms"]
    assert h["ThreePass-FP32"]["wall_ms"] >= 2.99 * h["TwoSum-1Pass-FP32"]["wall_ms"]


def test_deterministic_reproducibility():
    """Repeated full benchmark runs yield identical results."""
    r1 = sim.run_full_benchmark()
    r2 = sim.run_full_benchmark()
    assert r1 == r2


def test_lean_proofs_compile_cleanly():
    """Lean 4 proofs compile with zero errors using /home/spark/.elan/bin/lean."""
    lab_dir = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", os.path.join(lab_dir, "proofs.lean")],
        cwd=lab_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed: {proc.stdout}\n{proc.stderr}"
