"""Unit and parity tests for `smartnic-dpu-collective-offload/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import (
    DPUConfig,
    run_all_benchmarks,
    simulate_dpu_block_quant_error_feedback,
    simulate_offload_pathways,
)


def test_error_feedback_exact_conservation() -> None:
    for seed in (1, 17, 42, 99):
        cons_err, rel_l2 = simulate_dpu_block_quant_error_feedback(
            num_steps=8, num_elems=1024, block_size=32, seed=seed
        )
        assert cons_err < 1e-13
        assert rel_l2 < 0.01


def test_zero_sm_eliminates_wave_quantization() -> None:
    res = simulate_offload_pathways(DPUConfig())
    assert res["DPU-ZeroSM-AsyncAllReduce"].gpu_sms_free == 132
    assert res["DPU-ZeroSM-AsyncAllReduce"].gemm_waves_per_layer == 1
    assert res["GPU-SM-Stealing-NCCL"].gpu_sms_free == 116
    assert res["GPU-SM-Stealing-NCCL"].gemm_waves_per_layer == 2


def test_dpu_inline_fp8_hides_comm_completely() -> None:
    res = simulate_offload_pathways(DPUConfig())
    dpu_fp8 = res["DPU-Inline-BlockFP8-Compress"]
    assert dpu_fp8.comm_ms < dpu_fp8.compute_ms
    assert dpu_fp8.overlapped_step_ms == dpu_fp8.compute_ms


def test_unpipelined_host_copy_breaks_overlap() -> None:
    res = simulate_offload_pathways(DPUConfig())
    f2 = res["Unpipelined-DPU-CPU-Copy"]
    assert f2.comm_ms > 5.0 * f2.compute_ms
    assert f2.overlapped_step_ms > 5.0 * res["DPU-Inline-BlockFP8-Compress"].overlapped_step_ms


def test_deterministic_benchmarks() -> None:
    r1 = run_all_benchmarks(DPUConfig(seed=55))
    r2 = run_all_benchmarks(DPUConfig(seed=55))
    assert r1 == r2
