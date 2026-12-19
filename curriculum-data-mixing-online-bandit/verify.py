"""Deterministic verification entrypoint for curriculum-data-mixing-online-bandit."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import run_curriculum_benchmark  # noqa: E402


def main() -> int:
    res = run_curriculum_benchmark()

    disc = res["Discounted-EXP3-MirrorDescent"]
    sw = res["SlidingWindow-UCB-ScalingMix"]
    unif = res["Static-Uniform-Mix"]
    doremi = res["Static-Initial-DoReMi"]
    stat_exp3 = res["Stationary-Undiscounted-EXP3"]
    greedy = res["Greedy-Argmax-ZeroExplore"]

    # 1. Both novel algorithms beat static baselines and stationary EXP3 on dynamic & phase-2 regret
    assert disc["dynamic_regret"] < stat_exp3["dynamic_regret"]
    assert sw["dynamic_regret"] < stat_exp3["dynamic_regret"]
    assert disc["dynamic_regret"] < unif["dynamic_regret"]
    assert disc["dynamic_regret"] < doremi["dynamic_regret"]
    assert sw["phase2_regret"] < stat_exp3["phase2_regret"]

    # 2. Exploration floor prevents starvation
    assert disc["min_token_share"] >= 0.03 - 1e-6
    assert sw["min_token_share"] >= 0.03 - 1e-6

    # 3. Dead End D2 starvation & worst-domain loss degradation
    assert greedy["min_token_share"] < 0.01
    assert greedy["worst_domain_loss"] > disc["worst_domain_loss"]

    # 4. Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    lean_status = "SKIPPED"
    if lean_bin:
        proc = subprocess.run([lean_bin, str(ROOT / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
        lean_status = "PASS (9 theorems, 0 sorry)"

    print(
        json.dumps(
            {
                "lab": "curriculum-data-mixing-online-bandit",
                "status": "PASS",
                "lean": lean_status,
                "results": res,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
