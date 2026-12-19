"""Deterministic verification entrypoint for `dapo-clip-higher-dynamic-sample/`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulator import run_full_benchmark


def main() -> int:
    res = run_full_benchmark()

    clip = res["clip_higher"]
    dyn = res["dynamic_sampling"]
    tok = res["token_level_soft_overlong"]

    # 1. Clip-Higher preserves >2x more positive exploration tokens & retains entropy vs F1
    assert clip["explore_preservation_gain_x"] > 2.0, f"Explore gain too low: {clip['explore_preservation_gain_x']}"
    assert clip["downside_clip_parity_diff"] < 1e-12, f"Downside clip mismatch: {clip['downside_clip_parity_diff']}"
    assert clip["entropy_retention_ratio_x"] > 4.0, f"Entropy retention too low: {clip['entropy_retention_ratio_x']}"

    # 2. Dynamic Sampling eliminates zero-gradient waste (100% active) and boosts SNR vs F2
    assert abs(dyn["dapo_active_group_frac"] - 1.0) < 1e-12
    assert dyn["f2_wasted_update_frac"] > 0.40, f"Expected >40% F2 waste, got {dyn['f2_wasted_update_frac']}"
    assert dyn["grad_snr_gain_x"] > 3.0, f"Expected >3x SNR gain, got {dyn['grad_snr_gain_x']}"

    # 3. Token-Level PG + Soft-Overlong eliminates 8x skew and cuts boundary cliff by 256x vs F3
    assert abs(tok["f3_sample_level_weight_skew_x"] - 8.0) < 1e-12
    assert abs(tok["algo2_token_level_weight_skew_x"] - 1.0) < 1e-12
    assert tok["algo2_mean_length_weight_asymmetry"] < 1e-12
    assert tok["f3_mean_length_weight_asymmetry"] > 5.0
    assert tok["zero_sum_advantage_max_err"] < 1e-13
    assert tok["boundary_jump_reduction_x"] >= 256.0 - 1e-9

    # 4. Lean 4.36.0 proofs check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    assert lean_bin is not None, "Lean binary not found"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: dapo-clip-higher-dynamic-sample")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
