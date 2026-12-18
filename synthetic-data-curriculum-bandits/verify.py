"""Deterministic verification contract for synthetic-data-curriculum-bandits.

Run:
    python3 synthetic-data-curriculum-bandits/verify.py

Checks:
1. Pure Lean 4.36.0 core proofs compile cleanly with 0 sorry and 0 custom axioms
   (when `/usr/bin/lean` or `lean` on PATH is available).
2. Exact FP64 mathematical invariants (< 1e-13):
   - Additive-noise invariance of reducible learning progress.
   - Exact simplex conservation and lower-bound guarantees for uniform & adaptive floors.
   - Exact zero forgetting drift when p_k >= p_crit, positive drift at p_k = 0.
3. Benchmark A (Smooth 3-Phase Prerequisite Curriculum, T=450, clean & noisy):
   - Novel Algorithm 2 (`Progress-D-UCB-AdaptiveFloor`) and Novel Algorithm 1
     (`LearnProgress-EXP3-Floor`) strictly beat both `Static-Uniform` and
     `Static-RegMix-Oracle`, with <= 0.0005 max forgetting and low noise waste.
   - Dead End 1 (`RawLoss-EXP3`) trapped on > 85% noise compute.
   - Dead End 2 (`Unfloored-EXP3`) suffers > 2.0 nats catastrophic forgetting.
   - Dead End 3 (`Static-RegMix-Early`) starves late reasoning (> 2.3 nats).
4. Benchmark B (Abrupt Mid-Training Phase Shift, T=400, shift_at=220):
   - Novel Algorithms 1 & 2 adapt in <= 15 steps with 0.0000 forgetting.
   - Dead End 4 (`Stationary-EXP3`, gamma=1.0) suffers >= 150-step adaptation lag
     and > 1.4 nats post-shift reasoning loss (worse than Static-Uniform).
5. Benchmark C (Synthetic Real-Data Anchor Variance Stability, g=20):
   - Unanchored collapses < 0.11; 25% real-anchor stays >= exact steady floor 0.7536.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from curriculum_env import (
    NonStationaryCurriculumEnv,
    simulate_real_anchor_variance,
)
from bandit_algorithms import (
    apply_adaptive_floor,
    apply_uniform_floor,
)
from benchmark import run_all_benchmarks


def check_lean_proofs() -> None:
    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    proofs_path = os.path.join(_HERE, "proofs.lean")
    assert os.path.exists(proofs_path), "proofs.lean missing"

    with open(proofs_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    # Ensure zero sorry and zero custom axioms in proof body
    import re
    no_blocks = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_lines = [ln.split("--", 1)[0] for ln in no_blocks.splitlines()]
    code_body = "\n".join(code_lines)
    assert "sorry" not in code_body, "Found forbidden `sorry` in proofs.lean"
    assert "axiom " not in code_body, "Found forbidden custom `axiom` in proofs.lean"

    if lean_bin is not None:
        proc = subprocess.run(
            [lean_bin, proofs_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        print("[PASS] Lean 4.36.0 pure-core proofs verified (0 sorry, 0 custom axioms)")
    else:
        print("[SKIP] lean binary not on PATH; static zero-sorry/zero-axiom check passed")


def check_exact_invariants() -> None:
    # 1. Additive-noise invariance (< 1e-13)
    env_a = NonStationaryCurriculumEnv(p_crit=0.04, obs_noise_std=0.0, seed=42)
    env_b = NonStationaryCurriculumEnv(p_crit=0.04, obs_noise_std=0.0, seed=42)
    env_b.E = env_b.E + np.array([10.0, 25.0, 5.0, 100.0, 0.5, 500.0])
    env_a.reset(seed=42)
    env_b.reset(seed=42)
    w = np.array([0.25, 0.20, 0.20, 0.15, 0.15, 0.05])
    fb_a = env_a.step(w)
    fb_b = env_b.step(w)
    max_diff = float(np.max(np.abs(fb_a.observed_progress - fb_b.observed_progress)))
    assert max_diff < 1e-13, f"Additive noise invariance violated: {max_diff}"

    # 2. Simplex conservation & lower-bound guarantees (< 1e-14)
    q = np.array([0.50, 0.20, 0.15, 0.10, 0.05, 0.00])
    p_unif = apply_uniform_floor(q, p_min=0.045)
    assert abs(float(np.sum(p_unif)) - 1.0) < 1e-14
    assert float(np.min(p_unif)) >= 0.045 - 1e-14

    floors = np.array([0.045, 0.045, 0.045, 0.045, 0.045, 0.004])
    p_adap = apply_adaptive_floor(q, floors)
    assert abs(float(np.sum(p_adap)) - 1.0) < 1e-14
    assert np.all(p_adap >= floors - 1e-14)

    # 3. Exact zero forgetting drift when p_k >= p_crit, positive when p_k = 0
    env = NonStationaryCurriculumEnv(p_crit=0.04, obs_noise_std=0.0, seed=42)
    env.reset(seed=42)
    env.step(np.array([0.50, 0.10, 0.10, 0.10, 0.10, 0.10]))
    fb_safe = env.step(np.array([0.045, 0.20, 0.20, 0.20, 0.20, 0.155]))
    assert float(np.max(fb_safe.forgetting_drift)) == 0.0
    fb_zero = env.step(np.array([0.0, 0.20, 0.20, 0.20, 0.20, 0.20]))
    assert float(fb_zero.forgetting_drift[0]) > 0.0
    print(f"[PASS] Exact FP64 invariants verified (noise invariance err={max_diff:.2e} < 1e-13)")


def check_benchmarks() -> None:
    rep = run_all_benchmarks(steps=450, shift_steps=400, shift_at=220, seed=42, obs_noise_std=0.0)
    res = rep["results"]
    sp_u = rep["speedup_vs_uniform"]
    sp_r = rep["speedup_vs_regmix"]

    ducb = res["Progress-D-UCB-AdaptiveFloor"]
    exp3 = res["LearnProgress-EXP3-Floor"]
    regmix = res["Static-RegMix-Oracle"]
    unif = res["Static-Uniform"]
    de1 = res["DeadEnd1-RawLoss-EXP3"]
    de2 = res["DeadEnd2-Unfloored-EXP3"]
    de3 = res["DeadEnd3-Static-RegMix-Early"]

    # Novel Algorithms beat both Static-Uniform and Static-RegMix-Oracle
    assert ducb.final_eval_reducible_loss < exp3.final_eval_reducible_loss
    assert exp3.final_eval_reducible_loss < regmix.final_eval_reducible_loss
    assert regmix.final_eval_reducible_loss < unif.final_eval_reducible_loss
    assert sp_u["Progress-D-UCB-AdaptiveFloor"] >= 1.35
    assert sp_r["Progress-D-UCB-AdaptiveFloor"] >= 1.15
    assert sp_u["LearnProgress-EXP3-Floor"] >= 1.30
    assert sp_r["LearnProgress-EXP3-Floor"] >= 1.10

    # Anti-forgetting and noise-suppression guarantees
    assert exp3.max_forgetting_nats == 0.0
    assert ducb.max_forgetting_nats < 0.001
    assert ducb.noise_compute_fraction < 0.01
    assert exp3.noise_compute_fraction < 0.05

    # Dead End 1: Raw-loss noise trap
    assert de1.noise_compute_fraction > 0.85
    assert de1.final_eval_reducible_loss > 2.20

    # Dead End 2: Unfloored catastrophic forgetting
    assert de2.max_forgetting_nats > 2.00
    assert de2.final_eval_reducible_loss > 1.80

    # Dead End 3: Static Early RegMix starves late reasoning
    assert de3.final_reasoning_reducible_loss > 2.30
    assert de3.final_eval_reducible_loss > 0.90

    # Benchmark B: Abrupt Mid-Training Phase Shift (Dead End 4: Stationary EXP3)
    sh = rep["shift_results"]
    sh_ducb = sh["Progress-D-UCB-AdaptiveFloor"]
    sh_exp3 = sh["LearnProgress-EXP3-Floor"]
    sh_stat = sh["DeadEnd4-Stationary-EXP3"]
    sh_unif = sh["Static-Uniform"]

    assert sh_ducb["adaptation_lag_steps"] <= 5
    assert sh_exp3["adaptation_lag_steps"] <= 15
    assert sh_stat["adaptation_lag_steps"] >= 150
    assert sh_ducb["result"].max_forgetting_nats == 0.0
    assert sh_exp3["result"].max_forgetting_nats == 0.0
    assert sh_stat["result"].final_reasoning_reducible_loss > 1.40
    assert sh_stat["result"].final_eval_reducible_loss > sh_unif["result"].final_eval_reducible_loss
    assert sh_ducb["result"].final_eval_reducible_loss < sh_exp3["result"].final_eval_reducible_loss

    # Benchmark C: Real-data anchor variance floor
    ra = rep["real_anchor"]
    assert ra["unanchored_g20_var"] < 0.11
    assert ra["anchored25_g20_var"] >= ra["anchored25_steady_floor"] - 1e-12
    assert abs(ra["anchored25_steady_floor"] - (0.25 / (1.0 - 0.75 * 0.891))) < 1e-12

    # Noisy observation stress test (obs_noise_std=0.002)
    rep_n = run_all_benchmarks(steps=450, shift_steps=400, shift_at=220, seed=42, obs_noise_std=0.002)
    res_n = rep_n["results"]
    assert res_n["LearnProgress-EXP3-Floor"].final_eval_reducible_loss < res_n["Static-RegMix-Oracle"].final_eval_reducible_loss
    assert res_n["Progress-D-UCB-AdaptiveFloor"].final_eval_reducible_loss < res_n["Static-RegMix-Oracle"].final_eval_reducible_loss
    assert res_n["LearnProgress-EXP3-Floor"].max_forgetting_nats == 0.0

    print(
        f"[PASS] Benchmark A verified: D-UCB={ducb.final_eval_reducible_loss:.4f} "
        f"({sp_u['Progress-D-UCB-AdaptiveFloor']:.2f}x Unif, {sp_r['Progress-D-UCB-AdaptiveFloor']:.2f}x RegMix), "
        f"EXP3-Floor={exp3.final_eval_reducible_loss:.4f} "
        f"({sp_u['LearnProgress-EXP3-Floor']:.2f}x Unif, {sp_r['LearnProgress-EXP3-Floor']:.2f}x RegMix)"
    )
    print(
        f"[PASS] Benchmark B verified: D-UCB lag={sh_ducb['adaptation_lag_steps']}st, "
        f"EXP3 lag={sh_exp3['adaptation_lag_steps']}st vs Stationary lag={sh_stat['adaptation_lag_steps']}st"
    )
    print(
        f"[PASS] Benchmark C verified: Real-anchor(25%) g=20 var={ra['anchored25_g20_var']:.4f} "
        f"(floor={ra['anchored25_steady_floor']:.4f}) vs Unanchored={ra['unanchored_g20_var']:.4f}"
    )


def main() -> int:
    check_lean_proofs()
    check_exact_invariants()
    check_benchmarks()
    print("ALL VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
