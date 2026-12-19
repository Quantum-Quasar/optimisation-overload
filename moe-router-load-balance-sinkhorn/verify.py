"""Verification entrypoint for `moe-router-load-balance-sinkhorn/`."""

from __future__ import annotations

import json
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
    algo2_sharp = res["algo2_sharp"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # 1. Verify Novel Algorithm 1: LossFreeBiasPIDRouter
    assert algo1.dropped_tokens == 0, f"Algo1 dropped tokens: {algo1.dropped_tokens}"
    assert algo1.grad_interference_l2 == 0.0, f"Algo1 grad interference: {algo1.grad_interference_l2}"
    assert algo1.max_to_mean_load <= 1.25, f"Algo1 max/mean too high: {algo1.max_to_mean_load}"
    assert res["bias_mean_abs"] < 1e-12, f"Bias zero-sum violated: {res['bias_mean_abs']}"

    # 2. Verify Novel Algorithm 2: SinkhornOTTopKRouter
    assert algo2.dropped_tokens == 0, f"Algo2 dropped tokens: {algo2.dropped_tokens}"
    assert algo2.max_to_mean_load == 1.0, f"Algo2 not exact balance: {algo2.max_to_mean_load}"
    assert algo2.marginal_err < 1e-7, f"Algo2 marginal err too high: {algo2.marginal_err}"
    assert algo2.grad_interference_l2 == 0.0
    assert algo2_sharp.numerical_valid and algo2_sharp.dropped_tokens == 0
    assert algo2_sharp.max_to_mean_load == 1.0

    # 3. Verify Falsified Dead Ends
    assert f1.drop_rate > 0.25, f"Expected F1 severe drop rate > 25%, got {f1.drop_rate:.3f}"
    assert f2.grad_interference_l2 > 0.0, "Expected F2 non-zero gradient interference"
    assert f2.mean_affinity < algo1.mean_affinity, (
        f"Expected F2 affinity ({f2.mean_affinity:.4f}) < Algo1 ({algo1.mean_affinity:.4f})"
    )
    assert f2.mean_affinity < algo2.mean_affinity, (
        f"Expected F2 affinity ({f2.mean_affinity:.4f}) < Algo2 ({algo2.mean_affinity:.4f})"
    )
    assert not f3.numerical_valid, "Expected F3 linear Sinkhorn to overflow/NaN at tau=0.02"

    # 4. Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"

    summary = {
        "algo1_drop_rate": algo1.drop_rate,
        "algo1_max_to_mean_load": round(algo1.max_to_mean_load, 4),
        "algo1_mean_affinity": round(algo1.mean_affinity, 4),
        "algo1_grad_interference": algo1.grad_interference_l2,
        "algo2_drop_rate": algo2.drop_rate,
        "algo2_max_to_mean_load": round(algo2.max_to_mean_load, 4),
        "algo2_marginal_err": algo2.marginal_err,
        "algo2_mean_affinity": round(algo2.mean_affinity, 4),
        "algo2_sharp_valid": algo2_sharp.numerical_valid,
        "f1_drop_rate": round(f1.drop_rate, 4),
        "f1_dropped_tokens": f1.dropped_tokens,
        "f2_mean_affinity": round(f2.mean_affinity, 4),
        "f2_grad_interference_l2": round(f2.grad_interference_l2, 6),
        "f3_numerical_valid": f3.numerical_valid,
    }
    print("PASS: moe-router-load-balance-sinkhorn")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
