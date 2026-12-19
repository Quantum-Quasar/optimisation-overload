"""Pytest suite for adamw-8bit-blockwise-state-opt."""

from __future__ import annotations
from pathlib import Path
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    SIGNED_LUT,
    UNSIGNED_LUT,
    run_adamw_benchmark,
    verify_outlier_isolation_metric,
)


def test_dynamic_exponent_codebooks_valid() -> None:
    assert SIGNED_LUT.shape == (256,)
    assert UNSIGNED_LUT.shape == (256,)
    assert float(SIGNED_LUT[0]) == -1.0 and float(SIGNED_LUT[-1]) == 1.0
    assert float(UNSIGNED_LUT[0]) == 0.0 and float(UNSIGNED_LUT[-1]) == 1.0
    assert all(SIGNED_LUT[i] < SIGNED_LUT[i + 1] for i in range(255))
    assert all(UNSIGNED_LUT[i] < UNSIGNED_LUT[i + 1] for i in range(255))


def test_blockwise_outlier_isolation_beats_global_int8() -> None:
    bw_err, gl_err = verify_outlier_isolation_metric(seed=17, block_size=256)
    assert gl_err >= 30.0 * bw_err


def test_stochastic_floor_blockwise_matches_fp32_closely() -> None:
    res = run_adamw_benchmark(seed=42)
    a2 = res["A2_StochasticFloorBlockwise8Bit"]
    d3 = res["D3_FP32Uncompressed"]
    assert not a2.diverged
    assert a2.mean_update_drift < 1e-3
    assert abs(a2.final_loss - d3.final_loss) < 1e-3


def test_dead_ends_d1_and_d2_diverge_under_outliers() -> None:
    res = run_adamw_benchmark(seed=42)
    assert res["D1_GlobalPerTensorInt8"].diverged
    assert res["D2_UnscaledFixedFP8"].diverged
    assert res["D1_GlobalPerTensorInt8"].final_loss > 1e3
    assert res["D2_UnscaledFixedFP8"].final_loss > 1e3


def test_memory_compression_exceeds_39x() -> None:
    res = run_adamw_benchmark(seed=42, block_size=256)
    a1 = res["A1_BlockwiseDynamic8Bit"]
    a2 = res["A2_StochasticFloorBlockwise8Bit"]
    d3 = res["D3_FP32Uncompressed"]
    assert a1.compression_vs_fp32 >= 3.93
    assert a2.compression_vs_fp32 >= 3.93
    assert d3.hbm_70b_gb == 560.0
    assert a2.hbm_70b_gb < 145.0


def test_lean4_proofs_compile_clean() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    res = subprocess.run(["/usr/bin/lean", str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
