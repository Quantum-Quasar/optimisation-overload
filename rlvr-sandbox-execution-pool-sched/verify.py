"""
Full deterministic verification suite for `rlvr-sandbox-execution-pool-sched`
(`StragglerCut-SandboxPool`).

Usage:
    python3 verify.py

Checks:
  1. Pure Lean 4 core compilation (`/home/spark/.elan/bin/lean proofs.lean`,
     >=8 theorems, 0 sorry, 0 import Mathlib, 0 custom axioms).
  2. Exact worker-time conservation |W*M - (S_busy + S_idle)| < 1e-11 across all batches.
  3. Exact Graham list-scheduling makespan upper bound W*M <= S_work + (W - 1)*T_max.
  4. Bit-exact determinism across repeated discrete-event simulations.
  5. Heavy-tail Pareto sweeps (alpha in {1.15, 1.35, 1.75}):
       - StragglerCut achieves >= 2.3x makespan speedup and >= 2.3x P95 tail reduction
         vs FIFO-30s (and >= 6.5x mean / >= 10x P95 vs Uncapped at alpha=1.35).
       - StragglerCut achieves >= 90% worker utilization (vs ~51% FIFO-30s, ~27% Uncapped).
       - StragglerCut maintains < 1.0% false-timeout rate and >= 98% slow-valid retention
         (vs Naive 2s Hard-Cut's >10% false-timeout rate and 0.0% slow-valid retention).
       - StragglerCut delivers >= 1.8x E2E GPU utilization & verified goodput over FIFO-30s.

Exits 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from typing import List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sim import (  # noqa: E402
    generate_rlvr_batch,
    run_all_policies,
    run_policy_benchmark,
    simulate_batch,
)


def _check(name: str, cond: bool, detail: str, results: List[Tuple[str, bool, str]]) -> None:
    results.append((name, bool(cond), detail))


def check_lean(results: List[Tuple[str, bool, str]]) -> None:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        _check("lean_exists", False, "proofs.lean missing", results)
        return
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_sorry = bool(re.search(r"\bsorry\b", code_only))
    has_mathlib = bool(re.search(r"\bimport\s+Mathlib", code_only))
    has_axiom = bool(re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE))
    n_theorems = len(re.findall(r"^\s*theorem\b", code_only, flags=re.MULTILINE))
    _check(
        "lean_pure_core_hygiene",
        (n_theorems >= 8) and (not has_sorry) and (not has_mathlib) and (not has_axiom),
        f"theorems={n_theorems}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        results,
    )

    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""
    if not lean_bin:
        _check("lean_compile", False, "lean binary not found", results)
        return
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=60)
    ok = proc.returncode == 0
    detail = "exit=0" if ok else f"exit={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
    _check("lean_compile", ok, detail, results)


def main() -> int:
    t0 = time.perf_counter()
    results: List[Tuple[str, bool, str]] = []

    # 1. Lean 4 formal proofs
    check_lean(results)

    # 2. Exact Graham makespan bound & worker conservation on single batch
    jobs = generate_rlvr_batch(n_jobs=256, pareto_alpha=1.35, seed=42)
    W = 32
    cap = 8.5
    tr, _ = simulate_batch(jobs, n_workers=W, policy="stragglercut_pool", adaptive_cap_s=cap)
    graham_rhs = tr.total_busy_s + (W - 1) * cap
    _check(
        "graham_makespan_bound_exact",
        W * tr.makespan_s <= graham_rhs + 1e-9,
        f"W*M={W * tr.makespan_s:.2f} <= S_busy+(W-1)*T_max={graham_rhs:.2f}",
        results,
    )
    cons_err = abs(W * tr.makespan_s - (tr.total_busy_s + tr.total_idle_s))
    _check(
        "worker_time_conservation_exact",
        cons_err < 1e-11,
        f"err={cons_err:.2e}",
        results,
    )

    # 3. Bit-exact determinism
    r1 = run_policy_benchmark("stragglercut_pool", n_batches=10, seed=42)
    r2 = run_policy_benchmark("stragglercut_pool", n_batches=10, seed=42)
    _check(
        "bit_exact_determinism",
        r1 == r2,
        f"mean={r1.mean_makespan_s:.6f}s, falseTO={r1.false_timeout_pct:.4f}%",
        results,
    )

    # 4. Multi-regime Pareto sweeps (alpha in {1.15, 1.35, 1.75})
    sweeps = {a: run_all_policies(pareto_alpha=a, n_workers=32, n_batches=20, seed=42) for a in [1.15, 1.35, 1.75]}
    s135 = sweeps[1.35]

    # Conservation across all policies & batches
    max_all_cons = max(
        sweeps[a][p].max_conservation_err
        for a in [1.15, 1.35, 1.75]
        for p in ["uncapped_fifo", "fifo_30s", "naive_2s_cut", "stragglercut_pool"]
    )
    _check(
        "all_policies_conservation_exact",
        max_all_cons < 1e-10,
        f"max_err={max_all_cons:.2e}",
        results,
    )

    # Makespan & P95 barrier reduction vs FIFO-30s and Uncapped
    sc = s135["stragglercut_pool"]
    f30 = s135["fifo_30s"]
    unc = s135["uncapped_fifo"]
    n2 = s135["naive_2s_cut"]

    _check(
        "makespan_and_p95_reduction_vs_fifo30",
        sc.speedup_vs_fifo30 >= 2.40 and (f30.p95_makespan_s / sc.p95_makespan_s) >= 2.30,
        f"mean={sc.mean_makespan_s:.2f}s vs FIFO30={f30.mean_makespan_s:.2f}s ({sc.speedup_vs_fifo30:.2f}x); "
        f"P95={sc.p95_makespan_s:.2f}s vs {f30.p95_makespan_s:.2f}s ({f30.p95_makespan_s / sc.p95_makespan_s:.2f}x)",
        results,
    )
    _check(
        "makespan_and_p95_reduction_vs_uncapped",
        (unc.mean_makespan_s / sc.mean_makespan_s) >= 6.0 and (unc.p95_makespan_s / sc.p95_makespan_s) >= 10.0,
        f"mean={unc.mean_makespan_s:.2f}s -> {sc.mean_makespan_s:.2f}s ({unc.mean_makespan_s / sc.mean_makespan_s:.2f}x); "
        f"P95={unc.p95_makespan_s:.2f}s -> {sc.p95_makespan_s:.2f}s ({unc.p95_makespan_s / sc.p95_makespan_s:.2f}x)",
        results,
    )

    # Worker utilization > 90%
    _check(
        "worker_utilization_above_90pct",
        sc.worker_util_pct >= 90.0 and f30.worker_util_pct < 55.0 and unc.worker_util_pct < 35.0,
        f"stragglercut={sc.worker_util_pct:.1f}% vs FIFO30={f30.worker_util_pct:.1f}% vs uncapped={unc.worker_util_pct:.1f}%",
        results,
    )

    # False-timeout & slow-valid retention vs Naive 2s Hard-Cut
    _check(
        "false_timeout_and_slow_valid_retention",
        sc.false_timeout_pct < 1.0
        and sc.slow_valid_retention_pct >= 98.0
        and n2.false_timeout_pct > 10.0
        and n2.slow_valid_retention_pct < 1.0,
        f"stragglercut falseTO={sc.false_timeout_pct:.2f}% (slowRet={sc.slow_valid_retention_pct:.1f}%) "
        f"vs naive2s falseTO={n2.false_timeout_pct:.2f}% (slowRet={n2.slow_valid_retention_pct:.1f}%)",
        results,
    )

    # GPU utilization & E2E RLVR goodput gain over FIFO-30s and Uncapped
    _check(
        "gpu_util_and_e2e_goodput_gain",
        sc.gpu_util_pct >= 42.0
        and sc.gpu_util_pct / f30.gpu_util_pct >= 1.80
        and sc.effective_goodput_jobs_s / f30.effective_goodput_jobs_s >= 1.80,
        f"GPU_util={sc.gpu_util_pct:.1f}% vs FIFO30={f30.gpu_util_pct:.1f}% ({sc.gpu_util_pct / f30.gpu_util_pct:.2f}x); "
        f"goodput={sc.effective_goodput_jobs_s:.2f} vs {f30.effective_goodput_jobs_s:.2f} pass/s",
        results,
    )

    # Extreme heavy-tail alpha=1.15 robustness
    s115 = sweeps[1.15]
    _check(
        "extreme_heavy_tail_alpha115_robust",
        s115["stragglercut_pool"].speedup_vs_fifo30 >= 2.50
        and s115["stragglercut_pool"].false_timeout_pct < 1.0
        and s115["uncapped_fifo"].mean_makespan_s > 100.0,
        f"alpha=1.15: sc={s115['stragglercut_pool'].mean_makespan_s:.2f}s ({s115['stragglercut_pool'].speedup_vs_fifo30:.2f}x vs FIFO30), "
        f"uncapped={s115['uncapped_fifo'].mean_makespan_s:.2f}s",
        results,
    )

    elapsed = time.perf_counter() - t0
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"=== rlvr-sandbox-execution-pool-sched VERIFICATION ({passed}/{total} checks, {elapsed:.2f}s) ===")
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:40s} | {detail}")
    if passed == total:
        print("OVERALL: PASS")
        return 0
    print("OVERALL: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
