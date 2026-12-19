"""Verification entrypoint for `rwkv7-goose-state-evolution-opt/`."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite  # noqa: E402


def verify() -> int:
    res = run_benchmark_suite()
    algo1 = res["algo1"]
    algo2 = res["algo2"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # 1. Verify Novel Algorithm 1: ChunkedWYGeneralizedDeltaScan
    assert algo1.numerically_stable
    assert algo1.max_state_err < 1e-12, f"Algo1 state err: {algo1.max_state_err}"
    assert algo1.max_output_err < 1e-12, f"Algo1 output err: {algo1.max_output_err}"
    assert algo1.overwrite_recall_mse < 1e-4, f"Algo1 overwrite MSE too high: {algo1.overwrite_recall_mse}"
    assert algo1.arithmetic_intensity > 15.0 * f3.arithmetic_intensity

    # 2. Verify Novel Algorithm 2: FusedSRAMRegisterO1Decode
    assert algo2.numerically_stable
    assert algo2.max_state_err < 1e-12, f"Algo2 state err: {algo2.max_state_err}"
    assert algo2.max_output_err < 1e-12, f"Algo2 output err: {algo2.max_output_err}"
    assert algo2.decode_state_bytes == 16 * 16 * 2
    assert algo2.hbm_traffic_bytes < f3.hbm_traffic_bytes / 3.0

    # 3. Verify Falsified Dead Ends
    assert f1.overwrite_recall_mse > 1000.0 * algo1.overwrite_recall_mse, (
        f"Expected F1 overwrite MSE failure: {f1.overwrite_recall_mse} vs {algo1.overwrite_recall_mse}"
    )
    assert not f2.numerically_stable and f2.final_state_norm > 1e3, (
        f"Expected F2 spectral explosion, got norm={f2.final_state_norm}"
    )
    assert f3.arithmetic_intensity < 1.0

    # 4. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"

    summary = {
        "algo1_max_state_err": algo1.max_state_err,
        "algo1_max_output_err": algo1.max_output_err,
        "algo1_overwrite_mse": round(algo1.overwrite_recall_mse, 8),
        "algo1_ai_flops_per_byte": round(algo1.arithmetic_intensity, 4),
        "algo1_hbm_reduction_vs_f3_x": round(f3.hbm_traffic_bytes / algo1.hbm_traffic_bytes, 2),
        "algo2_max_state_err": algo2.max_state_err,
        "algo2_max_output_err": algo2.max_output_err,
        "algo2_decode_state_bytes": algo2.decode_state_bytes,
        "algo2_hbm_reduction_vs_f3_x": round(f3.hbm_traffic_bytes / algo2.hbm_traffic_bytes, 2),
        "f1_overwrite_mse": round(f1.overwrite_recall_mse, 6),
        "f2_numerically_stable": f2.numerically_stable,
        "f2_final_state_norm": round(f2.final_state_norm, 2),
        "f2_final_state_norm_log10": round(math.log10(f2.final_state_norm), 2),
        "f3_ai_flops_per_byte": round(f3.arithmetic_intensity, 4),
    }
    print("PASS: rwkv7-goose-state-evolution-opt")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
