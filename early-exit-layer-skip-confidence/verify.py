"""Verification entrypoint for `early-exit-layer-skip-confidence/`."""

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
    a1 = res["algo1"]
    a2 = res["algo2"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # 1. Verify Algo 1: ConformalCalibratedEarlyExit
    assert a1.overall_error_rate <= 0.06, f"Algo1 conformal risk exceeded: {a1.overall_error_rate:.4f}"
    assert a1.compute_speedup >= 1.5, f"Algo1 speedup too low: {a1.compute_speedup:.3f}"
    assert a1.hard_token_error_rate < f3.hard_token_error_rate

    # 2. Verify Algo 2: StateFilledKVSkipDecoder
    assert a2.kv_holes == 0, f"Algo2 must have 0 KV holes, got {a2.kv_holes}"
    assert a2.mean_attn_l1_err < 0.05, f"Algo2 attn L1 drift too high: {a2.mean_attn_l1_err:.4f}"
    assert a2.mean_attn_l1_err * 3.0 < f2.mean_attn_l1_err, (
        f"Expected Algo2 attn err ({a2.mean_attn_l1_err:.4f}) << F2 ({f2.mean_attn_l1_err:.4f})"
    )

    # 3. Verify Falsified Dead Ends
    assert f1.overall_error_rate > 0.15, f"Expected F1 uncalibrated error > 15%, got {f1.overall_error_rate:.4f}"
    assert f2.kv_holes > 500, f"Expected F2 massive KV holes, got {f2.kv_holes}"
    assert f2.mean_attn_l1_err > 0.10, f"Expected F2 severe attn drift, got {f2.mean_attn_l1_err:.4f}"
    assert f3.hard_token_error_rate > 0.50, f"Expected F3 hard-token collapse > 50%, got {f3.hard_token_error_rate:.4f}"

    # 4. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"

    summary = {
        "algo1_mean_depth": round(a1.mean_depth, 3),
        "algo1_compute_speedup": round(a1.compute_speedup, 3),
        "algo1_overall_error_rate": round(a1.overall_error_rate, 4),
        "algo1_hard_token_error_rate": round(a1.hard_token_error_rate, 4),
        "algo2_kv_holes": a2.kv_holes,
        "algo2_mean_attn_l1_err": round(a2.mean_attn_l1_err, 5),
        "f1_overall_error_rate": round(f1.overall_error_rate, 4),
        "f1_hard_token_error_rate": round(f1.hard_token_error_rate, 4),
        "f2_kv_holes": f2.kv_holes,
        "f2_mean_attn_l1_err": round(f2.mean_attn_l1_err, 5),
        "f2_vs_algo2_attn_err_ratio": round(f2.mean_attn_l1_err / max(a2.mean_attn_l1_err, 1e-9), 2),
        "f3_overall_error_rate": round(f3.overall_error_rate, 4),
        "f3_hard_token_error_rate": round(f3.hard_token_error_rate, 4),
    }
    print("PASS: early-exit-layer-skip-confidence")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
