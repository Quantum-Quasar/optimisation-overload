"""Deterministic verification entrypoint for `smartnic-dpu-collective-offload/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import DPUConfig, run_all_benchmarks


def verify_lean() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = LAB_DIR / "proofs.lean"
    if not Path(lean_bin).exists():
        raise RuntimeError("Lean 4 binary not found")
    res = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{res.stdout}\n{res.stderr}")
    text = proofs_file.read_text()
    assert "sorry" not in text.split("-/")[-1], "Found sorry in proofs.lean"
    assert "axiom " not in text, "Found custom axiom in proofs.lean"


def main() -> int:
    verify_lean()
    res = run_all_benchmarks(DPUConfig())
    dpu_fp32 = res["dpu_fp32"]
    dpu_fp8 = res["dpu_fp8"]
    nccl = res["nccl"]
    unpipelined = res["unpipelined"]

    # Gate 1: 100% GPU SMs freed & 1-wave GEMM preserved
    assert dpu_fp32.gpu_sms_free == 132
    assert dpu_fp8.gpu_sms_free == 132
    assert dpu_fp32.gemm_waves_per_layer == 1
    assert nccl.gpu_sms_free == 116
    assert nccl.gemm_waves_per_layer == 2

    # Gate 2: Exact error-feedback conservation & bounded cumulative L2 error
    assert dpu_fp8.ef_conservation_err < 1e-13
    assert dpu_fp8.rel_l2_err < 0.01

    # Gate 3: Both novel DPU pathways strictly beat F1 (NCCL SM-stealing) & F2 (Unpipelined Host Copy)
    assert res["dpu_fp8_vs_nccl_step_speedup_x"] >= 1.65
    assert res["dpu_fp32_vs_nccl_step_speedup_x"] >= 1.50
    assert res["dpu_fp8_vs_unpipelined_step_speedup_x"] >= 6.0
    assert res["wire_traffic_reduction_x"] >= 3.8

    print("PASS: smartnic-dpu-collective-offload")
    print(f"  DPU-ZeroSM-AsyncAllReduce:    SMs={dpu_fp32.gpu_sms_free}/132 (waves={dpu_fp32.gemm_waves_per_layer}), step={dpu_fp32.overlapped_step_ms} ms, wire={dpu_fp32.wire_bytes_per_layer_mb} MB/layer")
    print(f"  DPU-Inline-BlockFP8-Compress: SMs={dpu_fp8.gpu_sms_free}/132 (waves={dpu_fp8.gemm_waves_per_layer}), step={dpu_fp8.overlapped_step_ms} ms, wire={dpu_fp8.wire_bytes_per_layer_mb} MB/layer, EF_err={dpu_fp8.ef_conservation_err:.2e}, relL2={dpu_fp8.rel_l2_err}")
    print(f"  GPU-SM-Stealing-NCCL:         SMs={nccl.gpu_sms_free}/132 (waves={nccl.gemm_waves_per_layer}), step={nccl.overlapped_step_ms} ms, wire={nccl.wire_bytes_per_layer_mb} MB/layer")
    print(f"  Unpipelined-DPU-CPU-Copy:     SMs={unpipelined.gpu_sms_free}/132, comm={unpipelined.comm_ms} ms, step={unpipelined.overlapped_step_ms} ms")
    print(f"  DPU-FP8 vs NCCL step speedup:        {res['dpu_fp8_vs_nccl_step_speedup_x']}x (wire reduction {res['wire_traffic_reduction_x']}x)")
    print(f"  DPU-FP8 vs Unpipelined step speedup: {res['dpu_fp8_vs_unpipelined_step_speedup_x']}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
