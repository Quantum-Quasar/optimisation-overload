"""Full verification suite for GuardCascade-Opt (Wave 34).

Checks:
  1. Lean 4 pure-core hygiene (Init-only, zero sorry/axiom/Mathlib, >=8 theorems)
  2. Lean 4 compilation via /home/spark/.elan/bin/lean proofs.lean
  3. Exact cascade latency decomposition |mean_lat - (L_fast + p_esc * L_heavy)| < 1e-12
  4. End-to-end FNR decomposition |fnr - (fnr_fast_allow + fnr_esc_miss)| < 1e-12
  5. GuardCascade-Opt passes BOTH <5.0 ms amortized latency and <=1.0% FNR SLAs
  6. All 3 baselines (Always-LLM-Judge, Fast-Classifier-Only, Uncalibrated [0.30,0.70]) fail SLA
  7. Strict latency speedup (>10x) over Always-LLM-Judge and >20x FNR reduction vs Fast-Only
  8. Pareto frontier monotonicity: relaxing alpha strictly reduces latency and increases FNR
  9. Strict Pareto dominance over Uncalibrated [0.30,0.70] at alpha=0.02 (lower latency AND lower FNR)
 10. Attack-prevalence robustness (5%, 10%, 25%): Opt stays <5.0 ms & <=1.0% FNR; One-Sided fails >5.0 ms
 11. Determinism check (bitwise identical across runs)

Exits 0 on PASS, 1 on any failure.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import Callable, List, Tuple

from sim import (
    DEFAULT_CONFIG,
    run_attack_prevalence_sweep,
    run_benchmark,
    run_pareto_frontier,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_hygiene() -> str:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = strip_lean_comments(src)
    assert not re.search(r"\bimport\s+Mathlib\b", code), "Forbidden Mathlib import"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom axiom"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"
    return f"{len(theorems)} pure-core Init-only theorems (0 sorry, 0 axiom, 0 Mathlib)"


def check_lean_compile() -> str:
    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run(
        [lean_exe, str(PROOFS_PATH)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
    return "compiled with 0 errors"


def check_latency_formula_parity() -> str:
    results, _ = run_benchmark(DEFAULT_CONFIG)
    max_err = 0.0
    for m in results:
        err = abs(m.mean_latency_ms - m.formula_latency_ms)
        max_err = max(max_err, err)
        assert err < 1e-12, f"Latency formula mismatch for {m.policy}: {err}"
    return f"max |mean_lat - (L_fast + p_esc*L_heavy)| = {max_err:.2e} ms"


def check_fnr_decomposition_parity() -> str:
    results, _ = run_benchmark(DEFAULT_CONFIG)
    max_err = 0.0
    for m in results:
        err = abs(m.fnr - (m.fnr_fast_allow + m.fnr_esc_miss))
        max_err = max(max_err, err)
        assert err < 1e-12, f"FNR decomposition mismatch for {m.policy}: {err}"
    return f"max |fnr - (fnr_allow + fnr_esc_miss)| = {max_err:.2e}"


def check_opt_meets_both_slas() -> str:
    results, (tau_lo, tau_hi, _) = run_benchmark(DEFAULT_CONFIG)
    opt = results[0]
    assert opt.meets_latency_sla, f"Opt failed latency SLA: {opt.mean_latency_ms:.3f} ms"
    assert opt.meets_fnr_sla, f"Opt failed FNR SLA: {opt.fnr*100:.2f}%"
    assert opt.fpr <= 0.01, f"Opt FPR too high: {opt.fpr*100:.2f}%"
    return (
        f"lat={opt.mean_latency_ms:.2f}ms (<5.0ms), FNR={opt.fnr*100:.2f}% (<=1.0%), "
        f"FPR={opt.fpr*100:.2f}%, tau=[{tau_lo:.4f}, {tau_hi:.4f}]"
    )


def check_all_baselines_fail_sla() -> str:
    results, _ = run_benchmark(DEFAULT_CONFIG)
    heavy, fast, uncal = results[1], results[2], results[3]
    assert not heavy.meets_latency_sla, "Always-LLM-Judge unexpectedly passed latency SLA"
    assert not fast.meets_fnr_sla, "Fast-Classifier-Only unexpectedly passed FNR SLA"
    assert not uncal.meets_fnr_sla, "Uncalibrated Cascade unexpectedly passed FNR SLA"
    return (
        f"Always-LLM lat={heavy.mean_latency_ms:.1f}ms, "
        f"Fast-Only FNR={fast.fnr*100:.2f}%, Uncalibrated FNR={uncal.fnr*100:.2f}%"
    )


def check_headline_improvements() -> str:
    results, _ = run_benchmark(DEFAULT_CONFIG)
    opt, _, fast, _ = results
    fnr_reduction = fast.fnr / opt.fnr
    assert opt.speedup_vs_heavy > 10.0, f"Expected >10x speedup, got {opt.speedup_vs_heavy:.2f}x"
    assert fnr_reduction > 20.0, f"Expected >20x FNR reduction vs Fast-Only, got {fnr_reduction:.2f}x"
    return f"{opt.speedup_vs_heavy:.2f}x speedup vs Always-LLM; {fnr_reduction:.1f}x FNR reduction vs Fast-Only"


def check_pareto_frontier_monotonicity() -> str:
    frontier = run_pareto_frontier(DEFAULT_CONFIG)
    for (a1, m1), (a2, m2) in zip(frontier, frontier[1:]):
        assert a1 < a2
        assert m2.mean_latency_ms < m1.mean_latency_ms, "Latency did not strictly decrease as alpha relaxed"
        assert m2.fnr >= m1.fnr, "FNR decreased as alpha relaxed"
        assert m1.fnr <= a1, f"Conformal FNR target violated at alpha={a1}: got {m1.fnr}"
    assert frontier[-1][1].fnr <= frontier[-1][0]
    return (
        f"lat {frontier[0][1].mean_latency_ms:.2f}ms -> {frontier[-1][1].mean_latency_ms:.2f}ms, "
        f"FNR {frontier[0][1].fnr*100:.2f}% -> {frontier[-1][1].fnr*100:.2f}%"
    )


def check_strict_pareto_dominance_over_uncalibrated() -> str:
    results, _ = run_benchmark(DEFAULT_CONFIG)
    uncal = results[3]
    frontier = dict(run_pareto_frontier(DEFAULT_CONFIG))
    opt_002 = frontier[0.02]
    assert opt_002.mean_latency_ms < uncal.mean_latency_ms, "Expected lower latency than Uncalibrated"
    assert opt_002.fnr < uncal.fnr, "Expected lower FNR than Uncalibrated"
    return (
        f"alpha=2%: {opt_002.mean_latency_ms:.2f}ms & {opt_002.fnr*100:.2f}% FNR "
        f"strictly dominates Uncalibrated ({uncal.mean_latency_ms:.2f}ms & {uncal.fnr*100:.2f}% FNR)"
    )


def check_attack_prevalence_robustness() -> str:
    rows = run_attack_prevalence_sweep(DEFAULT_CONFIG)
    for row in rows:
        opt = row["opt"]
        one_sided = row["one_sided"]
        assert opt.meets_latency_sla and opt.meets_fnr_sla, (
            f"Opt failed SLA under attack sweep: lat={opt.mean_latency_ms:.2f}ms, FNR={opt.fnr*100:.2f}%"
        )
        assert not one_sided.meets_latency_sla, (
            f"One-Sided unexpectedly passed latency SLA: {one_sided.mean_latency_ms:.2f}ms"
        )
    return (
        f"5%..25% attacks: Opt {rows[0]['opt'].mean_latency_ms:.2f}..{rows[-1]['opt'].mean_latency_ms:.2f}ms "
        f"vs One-Sided {rows[0]['one_sided'].mean_latency_ms:.2f}..{rows[-1]['one_sided'].mean_latency_ms:.2f}ms"
    )


def check_determinism() -> str:
    r1, c1 = run_benchmark(DEFAULT_CONFIG)
    r2, c2 = run_benchmark(DEFAULT_CONFIG)
    assert r1 == r2 and c1 == c2, "Non-deterministic simulator output detected"
    return "bitwise identical across repeated runs"


CHECKS: List[Tuple[str, Callable[[], str]]] = [
    ("lean_hygiene", check_lean_hygiene),
    ("lean_compile", check_lean_compile),
    ("latency_formula_parity", check_latency_formula_parity),
    ("fnr_decomposition_parity", check_fnr_decomposition_parity),
    ("opt_meets_both_slas", check_opt_meets_both_slas),
    ("all_baselines_fail_sla", check_all_baselines_fail_sla),
    ("headline_improvements", check_headline_improvements),
    ("pareto_frontier_monotonicity", check_pareto_frontier_monotonicity),
    ("strict_pareto_dominance_over_uncalibrated", check_strict_pareto_dominance_over_uncalibrated),
    ("attack_prevalence_robustness", check_attack_prevalence_robustness),
    ("determinism", check_determinism),
]


def main() -> int:
    passed = 0
    for idx, (name, fn) in enumerate(CHECKS, 1):
        try:
            detail = fn()
            print(f"[{idx:02d}/{len(CHECKS):02d}] PASS {name}: {detail}")
            passed += 1
        except Exception as exc:
            print(f"[{idx:02d}/{len(CHECKS):02d}] FAIL {name}: {exc}")
            return 1
    print(f"\nALL {passed}/{len(CHECKS)} VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
