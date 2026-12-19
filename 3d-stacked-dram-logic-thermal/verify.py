"""Deterministic verification contract for 3d-stacked-dram-logic-thermal."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    Stack3DConfig,
    make_checkerboard_masks,
    make_contiguous_hotspot_mask,
    simulate_transient_dvfs_vs_bangbang,
    solve_steady_state_temps,
    verify_checkerboard_gemm_parity_fp64,
)


def main() -> int:
    cfg = Stack3DConfig()

    # 1. Exact FP64 GEMM parity for 2-phase checkerboard scheduling
    gemm_err = verify_checkerboard_gemm_parity_fp64()
    assert gemm_err < 1e-12, f"Checkerboard GEMM parity failed: {gemm_err}"

    # 2. Steady-state 3D thermal comparison: Checkerboard vs Contiguous Hotspot (8 active tiles)
    mask_hot = make_contiguous_hotspot_mask(cfg.grid_n)
    mask_cb_a, mask_cb_b = make_checkerboard_masks(cfg.grid_n)
    assert int(np.sum(mask_hot)) == 8
    assert int(np.sum(mask_cb_a)) == 8
    assert int(np.sum(mask_cb_a | mask_cb_b)) == 16

    t_logic_hot, t_dram_hot = solve_steady_state_temps(cfg, mask_hot, freq_scale=1.0)
    t_logic_cb, t_dram_cb = solve_steady_state_temps(cfg, mask_cb_a, freq_scale=1.0)

    peak_dram_hot = float(np.max(t_dram_hot))
    peak_dram_cb = float(np.max(t_dram_cb))
    temp_reduction_c = peak_dram_hot - peak_dram_cb
    assert peak_dram_hot > cfg.t_dram_max_c, f"Contiguous hotspot should violate 85 C: {peak_dram_hot}"
    assert peak_dram_cb <= cfg.t_dram_max_c, f"Checkerboard should stay <= 85 C: {peak_dram_cb}"
    assert temp_reduction_c >= 5.0, f"Expected >= 5 C reduction, got {temp_reduction_c}"

    # 3. Transient control comparison on the thermally stressed contiguous workload
    ctrl = simulate_transient_dvfs_vs_bangbang(cfg, mask_hot, steps=200)
    pred = ctrl["predictive_dvfs"]
    bb = ctrl["reactive_bangbang"]

    assert pred["thermal_violations"] == 0.0
    assert bb["thermal_violations"] >= 10.0
    assert pred["avg_tflops"] > bb["avg_tflops"]
    assert pred["tflops_per_watt"] > bb["tflops_per_watt"]

    # 4. Lean 4 verification
    lean_bin = Path("/usr/bin/lean")
    lean_ok = False
    if lean_bin.exists():
        proc = subprocess.run(
            [str(lean_bin), str(LAB_DIR / "proofs.lean")],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
        lean_ok = True

    metrics = {
        "gemm_fp64_max_abs_err": gemm_err,
        "contiguous_peak_dram_c": round(peak_dram_hot, 2),
        "checkerboard_peak_dram_c": round(peak_dram_cb, 2),
        "checkerboard_temp_reduction_c": round(temp_reduction_c, 2),
        "contiguous_peak_logic_c": round(float(np.max(t_logic_hot)), 2),
        "checkerboard_peak_logic_c": round(float(np.max(t_logic_cb)), 2),
        "pred_dvfs_freq_star": round(pred["freq_star"], 4),
        "pred_dvfs_peak_dram_c": round(pred["peak_dram_c"], 2),
        "pred_dvfs_violations": int(pred["thermal_violations"]),
        "pred_dvfs_avg_tflops": round(pred["avg_tflops"], 2),
        "pred_dvfs_tflops_per_w": round(pred["tflops_per_watt"], 4),
        "bangbang_peak_dram_c": round(bb["peak_dram_c"], 2),
        "bangbang_violations": int(bb["thermal_violations"]),
        "bangbang_avg_tflops": round(bb["avg_tflops"], 2),
        "bangbang_tflops_per_w": round(bb["tflops_per_watt"], 4),
        "dvfs_throughput_gain_pct": round(
            100.0 * (pred["avg_tflops"] / bb["avg_tflops"] - 1.0), 2
        ),
        "dvfs_efficiency_gain_pct": round(
            100.0 * (pred["tflops_per_watt"] / bb["tflops_per_watt"] - 1.0), 2
        ),
        "lean4_verified": lean_ok,
    }
    print("PASS: 3d-stacked-dram-logic-thermal")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
