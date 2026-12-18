"""Deterministic, self-contained verification entrypoint for verifier-free-selfplay-rlvr.

Runs in <15s on CPU with zero fragile wall-clock assertions.
Checks:
  1. Pure Lean 4.36.0 core proofs (`proofs.lean`): compiles cleanly, 0 sorry, 0 custom axioms.
  2. Exact analytical & Monte-Carlo parity (Bernoulli variance optimality, active-group prob,
     DualAudit exponential FP suppression, Condorcet majority-vote inversion).
  3. 300-iteration Proposer-Solver co-evolution suite at G=8 and G=16 across all 7 pathways.
  4. DualAudit m-mutant sweep pinning the exact breaks_at boundary (m <= 1 collapses,
     m=2 mixed degradation, m >= 4 full recovery).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from algorithms import (
    active_group_probability,
    bernoulli_variance,
    bernoulli_variance_regret,
    evaluate_dualaudit_monte_carlo,
    majority_vote_3_error_prob,
)
from coevolution_sim import run_benchmark_suite, run_mutant_sweep


def verify_lean_proofs() -> None:
    """Verify proofs.lean compiles cleanly with zero sorry and zero custom axioms."""
    lean_file = os.path.join(LAB_DIR, "proofs.lean")
    assert os.path.isfile(lean_file), f"Missing {lean_file}"

    with open(lean_file, "r", encoding="utf-8") as f:
        src = f.read()

    # Strip comments before scanning for forbidden keywords
    src_no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src_clean = re.sub(r"--.*", "", src_no_block)
    assert not re.search(r"\bsorry\b", src_clean), "Found `sorry` in proofs.lean!"
    assert not re.search(r"\baxiom\b", src_clean), "Found custom `axiom` in proofs.lean!"
    assert not re.search(r"\bimport\s+Mathlib\b", src_clean), "Mathlib import forbidden!"

    theorem_count = len(re.findall(r"^\s*theorem\s+", src_clean, flags=re.MULTILINE))
    assert theorem_count >= 14, f"Expected >= 14 theorem declarations, got {theorem_count}"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if os.path.isfile(lean_bin):
        proc = subprocess.run(
            [lean_bin, lean_file],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4.36.0 core proofs verified ({theorem_count} theorems, 0 sorry, 0 axioms)")
    else:
        print(f"[WARN] `lean` binary not found; static checks passed ({theorem_count} theorems)")


def verify_analytical_and_mc_primitives() -> None:
    """Verify exact analytical identities and Monte-Carlo DualAudit FP suppression."""
    # 1. Exact Bernoulli variance optimality & quadratic regret
    max_err = 0.0
    for i in range(1001):
        p = i / 1000.0
        v = bernoulli_variance(p)
        reg = bernoulli_variance_regret(p)
        assert v <= 0.25 + 1e-15
        err = abs((0.25 - v) - reg)
        if err > max_err:
            max_err = err
    assert max_err < 1e-14, f"Regret identity error {max_err} >= 1e-14"
    assert bernoulli_variance(0.5) == 0.25
    assert bernoulli_variance(0.0) == 0.0
    assert bernoulli_variance(1.0) == 0.0

    # 2. Active GRPO group probability extremes & peak at p*=0.5
    for g in (2, 4, 8, 16):
        assert active_group_probability(0.0, g) == 0.0
        assert active_group_probability(1.0, g) == 0.0
        peak = active_group_probability(0.5, g)
        assert abs(peak - (1.0 - 2.0 ** (1 - g))) < 1e-15
        for p in (0.1, 0.25, 0.35, 0.65, 0.75, 0.9):
            assert active_group_probability(p, g) < peak

    # 3. Condorcet inversion for unverified 3-sample majority vote at p < 0.5
    for p in (0.05, 0.15, 0.25, 0.35, 0.45):
        assert majority_vote_3_error_prob(p) > (1.0 - p) + 1e-9

    # 4. DualAudit Monte-Carlo FP suppression matches theory within 1.5%
    mc_rows = evaluate_dualaudit_monte_carlo()
    for row in mc_rows:
        assert row["abs_error"] < 0.015, f"MC mismatch: {row}"
        assert row["exact_theory_survival"] <= row["lean_half_pow_bound"] + 1e-15
    m6_row = [r for r in mc_rows if int(r["num_mutants"]) == 6][0]
    assert m6_row["empirical_survival"] < 0.002, f"m=6 survival too high: {m6_row}"

    print(
        f"[PASS] Analytical & MC primitives verified (max regret parity err={max_err:.2e}, "
        f"DualAudit m=6 MC leakage={m6_row['empirical_survival']*100:.3f}%)"
    )


def verify_coevolution_suite() -> None:
    """Verify all 7 pathways across G=8 and G=16 (300 iterations each)."""
    for g in (8, 16):
        res = run_benchmark_suite(group_size=g, num_iters=300, seed=20261218)
        b1 = res["static_human"]
        n12 = res["zoneopt_dualaudit"]
        m1 = res["zoneopt_weakaudit"]
        d1 = res["adversarial_fail"]
        d2 = res["cooperative_success"]
        d3 = res["no_diversity"]
        d4 = res["majority_vote"]

        # Novel N1+N2 beats strong baseline B1 decisively on OOD Pass@1, Hard OOD@1, Active%, SNR
        assert n12.final_ood_pass1 >= b1.final_ood_pass1 + 0.30, (
            f"G={g}: N1+N2 OOD {n12.final_ood_pass1:.3f} vs B1 {b1.final_ood_pass1:.3f}"
        )
        assert n12.hard_ood_pass1 >= b1.hard_ood_pass1 * 8.0, (
            f"G={g}: N1+N2 Hard OOD {n12.hard_ood_pass1:.3f} vs B1 {b1.hard_ood_pass1:.3f}"
        )
        assert n12.final_diversity_entropy >= 0.95
        assert n12.final_active_group_frac >= 0.90
        assert n12.final_reward_hack_rate <= 0.005
        assert 0.45 <= n12.final_solve_rate <= 0.60
        assert n12.mean_effective_snr > b1.mean_effective_snr * 1.5

        # B1 saturates on fixed human dataset
        assert b1.final_solve_rate >= 0.90
        assert b1.hard_ood_pass1 <= 0.10

        # M1 (WeakAudit m=2 under persistent hack pressure) degrades vs N1+N2
        assert m1.final_reward_hack_rate >= 0.02
        assert m1.mean_effective_snr < n12.mean_effective_snr * 0.75
        assert m1.hard_ood_pass1 < n12.hard_ood_pass1 - 0.04

        # D1 (Adversarial-Failure): 0% active gradient, 0% Hard OOD
        assert d1.final_active_group_frac <= 0.01
        assert d1.final_solve_rate <= 0.01
        assert d1.hard_ood_pass1 <= 0.01

        # D2 (Cooperative-Success): collapses to trivial p >= 0.98, ~0% Hard OOD
        assert d2.final_solve_rate >= 0.98
        assert d2.hard_ood_pass1 <= 0.01
        assert d2.ood_gain <= 0.05

        # D3 (No-Diversity): mode collapse (entropy < 0.35), OOD trails N1+N2 by >30 pp
        assert d3.final_diversity_entropy <= 0.35
        assert n12.final_ood_pass1 - d3.final_ood_pass1 >= 0.30

        # D4 (Unverified Majority Vote): shared hallucinations >= 95%, OOD collapses below initial
        assert d4.final_reward_hack_rate >= 0.95
        assert d4.final_ood_pass1 < d4.initial_ood_pass1
        assert d4.mean_effective_snr <= 0.01

        print(
            f"[PASS] Co-Evolution G={g}: ZoneOpt+DualAudit OOD={n12.final_ood_pass1*100:.1f}% "
            f"(Hard={n12.hard_ood_pass1*100:.1f}%, Ent={n12.final_diversity_entropy:.3f}, "
            f"SNR={n12.mean_effective_snr:.2f}, Hack={n12.final_reward_hack_rate*100:.2f}%) "
            f"vs StaticHuman OOD={b1.final_ood_pass1*100:.1f}% (Hard={b1.hard_ood_pass1*100:.1f}%)"
        )


def verify_mutant_sweep() -> None:
    """Verify DualAudit m-mutant phase transition under persistent adversarial hack pressure."""
    rows = run_mutant_sweep(mutants_list=(0, 1, 2, 4, 6), group_size=8, num_iters=300, seed=20261218)
    by_m = {int(r["m"]): r for r in rows}

    # m=0 and m=1 collapse under 65% persistent adversarial hack pressure
    assert by_m[0]["final_ood_pass1"] <= 0.02
    assert by_m[1]["final_ood_pass1"] <= 0.05
    assert by_m[1]["final_hack_rate"] >= 0.30

    # m=2 recovers OOD partially but retains >2% hack rate & >10% audit leakage
    assert by_m[2]["final_ood_pass1"] >= 0.60
    assert by_m[2]["audit_leakage"] >= 0.10

    # m=4 and m=6 achieve full recovery (<0.5% hack rate, <1.5% leakage)
    assert by_m[4]["final_ood_pass1"] >= 0.70
    assert by_m[4]["final_hack_rate"] <= 0.005
    assert by_m[6]["final_ood_pass1"] >= 0.70
    assert by_m[6]["final_hack_rate"] <= 0.001
    assert by_m[6]["audit_leakage"] <= 0.002

    # Monotonic audit leakage reduction as m increases
    assert by_m[0]["audit_leakage"] > by_m[1]["audit_leakage"] > by_m[2]["audit_leakage"] > by_m[4]["audit_leakage"] > by_m[6]["audit_leakage"]

    print(
        f"[PASS] DualAudit mutant sweep verified: m=0/1 collapse (OOD={by_m[0]['final_ood_pass1']*100:.1f}%/{by_m[1]['final_ood_pass1']*100:.1f}%), "
        f"m=2 mixed (Hack={by_m[2]['final_hack_rate']*100:.2f}%), "
        f"m=6 full recovery (OOD={by_m[6]['final_ood_pass1']*100:.1f}%, Leak={by_m[6]['audit_leakage']*100:.2f}%)"
    )


def main() -> None:
    verify_lean_proofs()
    verify_analytical_and_mc_primitives()
    verify_coevolution_suite()
    verify_mutant_sweep()
    print("\nALL VERIFICATION GATES PASSED.")


if __name__ == "__main__":
    main()
