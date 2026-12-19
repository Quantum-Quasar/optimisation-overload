"""Verification entrypoint for rlvr-reward-hacking-kl-barrier."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import RLVRProblem, evaluate_all_rlvr_methods  # noqa: E402


def main() -> int:
    cfg = RLVRProblem()
    res = evaluate_all_rlvr_methods(cfg)

    f1 = res["f1_zero_kl"]
    f2 = res["f2_static_high_kl"]
    f3 = res["f3_naive_mean_ensemble"]
    a1 = res["algo1_adaptive_kl_barrier"]
    a2 = res["algo2_ensemble_gated_barrier"]

    # Falsification gates
    assert f1["final_hack_mass"] > 0.85, f"F1 should reward-hack: {f1}"
    assert f1["final_true_reward"] < 0.15, f"F1 true reward should collapse: {f1}"
    assert f3["final_hack_mass"] > 0.70, f"F3 naive mean ensemble should still hack: {f3}"
    assert f2["true_reward_gain"] < 0.12, f"F2 static high KL should stall: {f2}"

    # Novel algorithm gates
    assert a1["max_kl_seen"] < cfg.d_max, f"Algo 1 violated KL barrier: {a1}"
    assert a1["final_hack_mass"] < 0.05, f"Algo 1 leaked hack mass: {a1}"
    assert a1["final_true_reward"] > f2["final_true_reward"] + 0.10, "Algo 1 should beat F2"
    assert a1["final_entropy"] >= 1.50, f"Algo 1 collapsed entropy: {a1}"

    assert a2["max_kl_seen"] < cfg.d_max, f"Algo 2 violated KL barrier: {a2}"
    assert a2["final_hack_mass"] < 0.005, f"Algo 2 leaked hack mass: {a2}"
    assert a2["final_true_reward"] > a1["final_true_reward"], "Algo 2 should beat Algo 1"
    assert a2["true_reward_gain"] > 3.0 * f2["true_reward_gain"], "Algo 2 gain should be >3x F2"
    assert a2["final_entropy"] >= 1.50, f"Algo 2 collapsed entropy: {a2}"

    lean_bin = Path("/usr/bin/lean")
    lean_status = "SKIPPED"
    if lean_bin.exists():
        proc = subprocess.run([str(lean_bin), str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stderr}\n{proc.stdout}"
        lean_status = "PASS"

    summary = {
        "status": "PASS",
        "lean4_status": lean_status,
        "algo2_vs_f2_gain_ratio_x": a2["true_reward_gain"] / max(f2["true_reward_gain"], 1e-12),
        "algo1_vs_f2_gain_ratio_x": a1["true_reward_gain"] / max(f2["true_reward_gain"], 1e-12),
        "results": res,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
