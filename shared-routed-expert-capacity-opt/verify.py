"""Deterministic verification suite for Optimal Shared-vs-Routed MoE Capacity Allocation (ShareRoute-CapOpt).

Checks:
  1. Exact active-parameter & active-FLOP conservation across all E_s in 0..8
  2. Exact All-to-All byte reduction ratio k / (E_s + k) across all E_s in 0..8
  3. ShareRoute-CapOpt (E_s=2, k=6) beats Pure Routed MoE on MSE, SQNR, redundancy, A2A bytes, and wall time
  4. Inter-expert redundancy drops >80% when common knowledge is factored into shared experts
  5. Over-Shared MoE (E_s=6, k=2, 75% shared) suffers >3x MSE degradation vs ShareRoute-CapOpt
  6. Equal-FLOP Dense FFN (E_s=8, k=0) suffers >11x MSE degradation vs ShareRoute-CapOpt
  7. Positive compute-communication overlap latency hiding for interior MoE splits
  8. Pure Lean 4 Init proof verification (/home/spark/.elan/bin/lean proofs.lean: 0 sorry, 0 Mathlib, 0 axioms, >=8 theorems)
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

import sim

LAB_DIR = Path(__file__).resolve().parent
PROOFS_FILE = LAB_DIR / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def check(name: str, condition: bool, detail: str) -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return condition


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> list[bool]:
    src = PROOFS_FILE.read_text(encoding="utf-8")
    code = _strip_lean_comments(src)
    has_mathlib = bool(re.search(r"^\s*import\s+Mathlib", code, re.MULTILINE))
    has_sorry = bool(re.search(r"\bsorry\b", code))
    has_axiom = bool(re.search(r"^\s*axiom\b", code, re.MULTILINE))
    theorem_names = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and not proc.stderr.strip() and not proc.stdout.strip()

    return [
        check("lean_no_mathlib", not has_mathlib, "zero Mathlib imports"),
        check("lean_no_sorry", not has_sorry, "zero sorry tokens"),
        check("lean_no_axioms", not has_axiom, "zero custom axioms"),
        check(
            "lean_theorem_count",
            len(theorem_names) >= 8,
            f"{len(theorem_names)} formal theorems (>= 8 required)",
        ),
        check(
            "lean_typecheck",
            lean_ok,
            f"exit={proc.returncode}, stdout/stderr clean"
            if lean_ok
            else f"exit={proc.returncode}, err={proc.stderr.strip() or proc.stdout.strip()}",
        ),
    ]


def main() -> int:
    t0 = time.perf_counter()
    outcomes: list[bool] = []

    sweep = sim.run_allocation_sweep(seed=42)
    cmp = sim.run_benchmark_comparison(seed=42)
    pure = cmp["pure_routed_moe"]
    opt = cmp["shareroute_capopt"]
    over = cmp["over_shared_moe"]
    dense = cmp["dense_ffn"]

    # 1. Active parameter & FLOP conservation across full sweep
    act_params = {round(m.active_params_m, 6) for m in sweep}
    act_flops = {round(m.active_tflops, 6) for m in sweep}
    outcomes.append(
        check(
            "active_param_and_flop_conservation",
            len(act_params) == 1 and len(act_flops) == 1,
            f"active_params={pure.active_params_m:.2f}M, active_tflops={pure.active_tflops:.4f} constant across all 9 splits",
        )
    )

    # 2. Exact All-to-All byte reduction ratio k / (E_s + k)
    a2a_exact = all(
        abs(m.a2a_ratio_vs_pure - (m.k_routed / float(m.e_shared + m.k_routed))) < 1e-12
        for m in sweep
    )
    outcomes.append(
        check(
            "a2a_byte_reduction_exact_ratio",
            a2a_exact and abs(opt.a2a_ratio_vs_pure - 0.75) < 1e-12,
            f"ShareRoute-CapOpt A2A={opt.a2a_mb:.1f} MB ({opt.a2a_ratio_vs_pure:.3f}x vs Pure Routed {pure.a2a_mb:.1f} MB)",
        )
    )

    # 3. ShareRoute-CapOpt selects interior optimum (E_s=2, k=6) and beats Pure Routed on every axis
    outcomes.append(
        check(
            "shareroute_pareto_dominates_pure_routed",
            opt.e_shared == 2
            and opt.k_routed == 6
            and opt.recon_mse < pure.recon_mse
            and opt.sqnr_db > pure.sqnr_db
            and opt.a2a_mb < pure.a2a_mb
            and opt.wall_time_ms < pure.wall_time_ms,
            f"Es={opt.e_shared}, k={opt.k_routed} | MSE={opt.recon_mse:.5f} (< {pure.recon_mse:.5f}), "
            f"Wall={opt.wall_time_ms:.3f}ms (< {pure.wall_time_ms:.3f}ms), A2A={opt.a2a_mb:.1f}MB (< {pure.a2a_mb:.1f}MB)",
        )
    )

    # 4. Redundancy elimination >80%
    red_drop = 1.0 - (opt.expert_redundancy_cos / pure.expert_redundancy_cos)
    outcomes.append(
        check(
            "common_knowledge_redundancy_eliminated",
            red_drop > 0.80,
            f"RedCos={opt.expert_redundancy_cos:.4f} vs Pure Routed {pure.expert_redundancy_cos:.4f} (-{red_drop*100:.1f}%)",
        )
    )

    # 5. Compute-communication overlap latency hiding
    outcomes.append(
        check(
            "shared_compute_a2a_overlap",
            opt.overlap_saved_ms > 0.65 and pure.overlap_saved_ms == 0.0,
            f"Overlap hidden={opt.overlap_saved_ms:.3f}ms (Pure Routed={pure.overlap_saved_ms:.3f}ms)",
        )
    )

    # 6. Graveyard: Over-Shared MoE (E_s=6, 75% > 50%) MSE collapse
    over_ratio = over.recon_mse / opt.recon_mse
    outcomes.append(
        check(
            "graveyard_over_shared_collapse",
            over.shared_frac > 0.50 and over_ratio > 3.0,
            f"Over-Shared (Es=6, 75%) MSE={over.recon_mse:.5f} ({over_ratio:.2f}x worse than ShareRoute-CapOpt)",
        )
    )

    # 7. Graveyard: Dense FFN (E_s=8, k=0) domain interference collapse
    dense_ratio = dense.recon_mse / opt.recon_mse
    outcomes.append(
        check(
            "graveyard_dense_ffn_collapse",
            dense.k_routed == 0 and dense_ratio > 11.0,
            f"Dense FFN (Es=8, k=0) MSE={dense.recon_mse:.5f} ({dense_ratio:.2f}x worse than ShareRoute-CapOpt)",
        )
    )

    # 8. Global minimum MSE achieved by ShareRoute-CapOpt across the full sweep
    min_mse = min(m.recon_mse for m in sweep)
    outcomes.append(
        check(
            "shareroute_global_min_mse",
            abs(opt.recon_mse - min_mse) < 1e-12,
            f"ShareRoute-CapOpt MSE={opt.recon_mse:.5f} == global sweep min {min_mse:.5f}",
        )
    )

    # 9. Lean 4 proofs
    outcomes.extend(verify_lean_proofs())

    elapsed = time.perf_counter() - t0
    passed = sum(1 for x in outcomes if x)
    total = len(outcomes)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED in {elapsed:.2f}s")
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
