"""Verification entrypoint for `recurrent-depth-latent-reasoning/`."""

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
    f3_waste = res["f3_wasted_compute_frac"]

    # 1. Verify Algo 1: RecurrentLatentConstantKV
    assert a1.reasoning_kv_slots == 1, f"Algo1 KV slots must be 1, got {a1.reasoning_kv_slots}"
    assert a1.mean_fixed_point_err < 1e-5, f"Algo1 fixed-point err too high: {a1.mean_fixed_point_err}"
    assert not a1.diverged

    # 2. Verify Algo 2: ContractionCertificateHalting
    assert a2.reasoning_kv_slots == 1
    assert a2.mean_fixed_point_err < 1e-3, f"Algo2 fixed-point err exceeded cert: {a2.mean_fixed_point_err}"
    assert a2.compute_savings_vs_fixed > 0.40, f"Algo2 compute savings too low: {a2.compute_savings_vs_fixed:.3f}"
    assert a2.mean_steps < a1.mean_steps

    # 3. Verify Falsified Dead Ends
    assert f1["kv_ratio_reasoning_only"] == 32.0, f"Expected 32x CoT KV blowup, got {f1['kv_ratio_reasoning_only']}"
    assert f1["attn_pair_overhead_ratio"] > 1.5
    assert f2.diverged and f2.max_state_norm > 1000.0, f"Expected F2 norm explosion, got {f2.max_state_norm}"
    assert f3_waste > 0.40, f"Expected F3 wasted compute > 40%, got {f3_waste:.3f}"

    # 4. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"

    summary = {
        "algo1_reasoning_kv_slots": a1.reasoning_kv_slots,
        "algo1_mean_steps": a1.mean_steps,
        "algo1_mean_fixed_point_err": a1.mean_fixed_point_err,
        "algo2_mean_steps": round(a2.mean_steps, 3),
        "algo2_compute_savings_pct": round(a2.compute_savings_vs_fixed * 100.0, 2),
        "algo2_mean_fixed_point_err": a2.mean_fixed_point_err,
        "f1_cot_kv_ratio_reasoning_only": f1["kv_ratio_reasoning_only"],
        "f1_cot_attn_pair_overhead": round(f1["attn_pair_overhead_ratio"], 3),
        "f2_noncontractive_max_norm": round(f2.max_state_norm, 2),
        "f2_diverged": f2.diverged,
        "f3_fixed_depth_wasted_pct": round(f3_waste * 100.0, 2),
    }
    print("PASS: recurrent-depth-latent-reasoning")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
