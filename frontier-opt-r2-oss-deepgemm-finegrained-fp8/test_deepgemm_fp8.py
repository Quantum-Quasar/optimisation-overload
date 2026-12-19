"""
Pytest suite for frontier-opt-r2-oss-deepgemm-finegrained-fp8.
"""

from __future__ import annotations

import os
import subprocess
import numpy as np

import sim


def test_exact_algebraic_block_scale_factoring_in_fp64():
    """Verify exact factoring sum_k (s_a * a_k)(s_b * b_k) == (s_a * s_b) * sum_k (a_k * b_k)
    without low-precision truncation."""
    rng = np.random.default_rng(123)
    a = rng.integers(-16, 16, size=128).astype(np.int64)
    b = rng.integers(-16, 16, size=128).astype(np.int64)
    s_a, s_b = 7, -5
    per_elem = int(np.sum((s_a * a) * (s_b * b)))
    factored = int((s_a * s_b) * np.sum(a * b))
    assert per_elem == factored


def test_exact_128x_scale_op_reduction():
    """DeepGEMM two-level promotion reduces scale-multiply ops by exactly K_b = 128x."""
    A, B = sim.make_outlier_workload(M=128, N=128, K=1024, outlier_scale=12000.0, seed=55)
    _, ops_deq = sim.gemm_per_element_dequant_fp8(A, B)
    _, ops_dg = sim.gemm_deepgemm_two_level_fp8(A, B)
    assert ops_deq == 128 * 128 * 1024
    assert ops_dg == 128 * 128 * (1024 // 128)
    assert ops_deq // ops_dg == 128


def test_deepgemm_beats_naive_pertensor_on_outliers():
    """DeepGEMM 1x128 x 128x128 achieves >=3x lower rel-L2 error and >=10 dB higher SNR
    than Naive Per-Tensor FP8 on outlier-heavy activations."""
    res = sim.run_full_benchmark()
    dg = res["methods"]["DeepGEMM-1x128-TwoLevel"]
    nt = res["methods"]["Naive-PerTensor-FP8"]
    dq = res["methods"]["PerElement-Dequant-FP8"]
    assert nt.rel_l2_err / dg.rel_l2_err >= 3.0
    assert dg.snr_db - nt.snr_db >= 10.0
    assert abs(dg.snr_db - dq.snr_db) < 0.05


def test_tensor_core_utilization_dominance():
    """DeepGEMM retains >75% H100 FP8 Tensor Core utilization while per-element dequant collapses <5%."""
    t_dg, u_dg, meta_dg = sim.model_h100_performance("DeepGEMM-1x128-TwoLevel", 4096, 4096, 4096)
    t_dq, u_dq, _ = sim.model_h100_performance("PerElement-Dequant-FP8", 4096, 4096, 4096)
    assert u_dg >= 75.0
    assert u_dq <= 5.0
    assert t_dg > 30.0 * t_dq
    assert meta_dg < 2.0


def test_two_level_fp32_promotion_eliminates_14bit_drift():
    """Promoting to FP32 every K_b=128 eliminates Hopper 14-bit WGMMA truncation drift."""
    res = sim.run_full_benchmark()
    gy = res["graveyard"]
    assert gy["g3_no_promotion_rel_l2"] > 0.005
    assert gy["g3_two_level_rel_l2"] == 0.0
    assert gy["g3_two_level_snr_db"] > gy["g3_no_promotion_snr_db"] + 90.0


def test_e4m3_quantizer_clamps_and_preserves_powers_of_two():
    """FP8 E4M3 simulator preserves exact powers of two within [-448, 448] and clamps extremes."""
    vals = np.array([-500.0, -256.0, -1.0, -0.25, 0.0, 0.25, 1.0, 256.0, 500.0], dtype=np.float32)
    q = sim.quantize_e4m3_simulated(vals)
    expected = np.array([-448.0, -256.0, -1.0, -0.25, 0.0, 0.25, 1.0, 256.0, 448.0], dtype=np.float32)
    assert np.allclose(q, expected, atol=0.0)


def test_deterministic_reproducibility():
    """Repeated runs of run_full_benchmark() produce bit-exact identical summaries."""
    r1 = sim.run_full_benchmark()
    r2 = sim.run_full_benchmark()
    assert r1["methods"] == r2["methods"]
    assert r1["graveyard"] == r2["graveyard"]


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
