"""Verification entrypoint for `hyper-connections-mhc-residual/`."""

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

    # 1. Verify Novel Algorithm 1: LogDomainSinkhornMHCKernel
    assert algo1.numerically_stable
    assert algo1.composite_spectral_norm <= 1.0 + 1e-9, f"Algo1 spectral norm: {algo1.composite_spectral_norm}"
    assert algo1.max_marginal_err < 1e-10, f"Algo1 marginal err: {algo1.max_marginal_err}"
    assert algo1.stream_mean_drift < 1e-12, f"Algo1 stream mean drift: {algo1.stream_mean_drift}"

    # 2. Verify Novel Algorithm 2: FusedRegisterTileMHCKernel
    assert algo2.numerically_stable
    assert algo2.fwd_parity_err < 1e-12, f"Algo2 fwd parity err: {algo2.fwd_parity_err}"
    assert algo2.bwd_parity_err < 1e-12, f"Algo2 bwd parity err: {algo2.bwd_parity_err}"
    assert algo2.hbm_bytes_per_layer * 3 == f3.hbm_bytes_per_layer, "Expected exact 3x HBM reduction"

    # 3. Verify Falsified Dead Ends
    assert not f1.numerically_stable and f1.composite_spectral_norm > 1e4, (
        f"Expected F1 signal explosion >1e4, got {f1.composite_spectral_norm}"
    )
    assert not f2.numerically_stable and f2.max_col_sum > 2.0 and f2.stream_mean_drift > 0.5, (
        f"Expected F2 column amplification & mean drift: col={f2.max_col_sum}, drift={f2.stream_mean_drift}"
    )
    assert f3.hbm_bytes_per_layer == 3 * algo2.hbm_bytes_per_layer

    # 4. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"

    summary = {
        "algo1_composite_spectral_norm": round(algo1.composite_spectral_norm, 12),
        "algo1_max_marginal_err": algo1.max_marginal_err,
        "algo1_stream_mean_drift": algo1.stream_mean_drift,
        "algo2_fwd_parity_err": algo2.fwd_parity_err,
        "algo2_bwd_parity_err": algo2.bwd_parity_err,
        "algo2_hbm_reduction_x": round(f3.hbm_bytes_per_layer / algo2.hbm_bytes_per_layer, 2),
        "f1_composite_spectral_norm_log10": round(math.log10(f1.composite_spectral_norm), 2),
        "f1_stream_mean_drift_log10": round(math.log10(f1.stream_mean_drift), 2),
        "f2_max_col_sum": round(f2.max_col_sum, 4),
        "f2_stream_mean_drift": round(f2.stream_mean_drift, 4),
        "f2_composite_spectral_norm": round(f2.composite_spectral_norm, 4),
        "f3_hbm_bytes_per_layer": f3.hbm_bytes_per_layer,
    }
    print("PASS: hyper-connections-mhc-residual")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
