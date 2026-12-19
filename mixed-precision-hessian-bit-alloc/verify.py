"""Full deterministic verification suite for HessianIP-BitAlloc.

Verifies:
1. Lean 4 proofs (`proofs.lean`): pure Init (0 Mathlib, 0 sorry, 0 custom axioms), >=8 theorems, clean exit 0.
2. Exact global optimality: DP matches brute-force enumeration with 0.0 gap on heterogeneous 7L instance.
3. Pairwise Optimality Exchange Inequality: no feasible budget-preserving swap improves DP output on 32L & 80L.
4. Budget conservation & Pareto dominance on 32-layer (8B) and 80-layer (70B) profiles vs Uniform 3/4-bit & Edge-FP16.
5. All 4 graveyard failure modes (Uniform 2-bit cliff, Edge-FP16 overshoot/interior starvation, L2-norm-only trap, Greedy +40.9% suboptimality).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    BITWIDTHS,
    generate_llm_profile,
    run_benchmark_suite,
    solve_brute_force,
    solve_greedy_marginal,
    solve_hessian_ip_dp,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def check_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")

    # Strict purity checks (word-boundary regex on non-comment code)
    code_lines = [
        line.split("--", 1)[0]
        for line in text.splitlines()
    ]
    code_only = "\n".join(code_lines)

    assert not re.search(r"\bimport\s+Mathlib\b", code_only), "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"\baxiom\b", code_only), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    assert LEAN_BIN.exists(), f"Lean binary not found at {LEAN_BIN}"
    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    print(f"[PASS] Lean 4 pure-Init verification: {len(theorems)} theorems verified, 0 errors.")
    return len(theorems)


def check_dp_vs_bruteforce_and_greedy() -> None:
    m_het = generate_llm_profile(num_layers=7, seed=8, heterogeneous_params=True)
    r_dp = solve_hessian_ip_dp(m_het, target_avg_bpw=2.75)
    r_bf = solve_brute_force(m_het, target_avg_bpw=2.75)
    r_gr = solve_greedy_marginal(m_het, target_avg_bpw=2.75)

    gap = abs(r_dp.total_perturbation - r_bf.total_perturbation)
    assert gap < 1e-12, f"DP optimality gap {gap:.3e} > 1e-12"
    assert r_dp.total_bit_units <= r_dp.budget_bit_units

    greedy_gap_pct = (r_gr.total_perturbation / r_dp.total_perturbation - 1.0) * 100.0
    assert greedy_gap_pct > 25.0, f"Expected substantial greedy suboptimality, got {greedy_gap_pct:.2f}%"
    print(
        f"[PASS] Exact DP vs Brute-Force (7L heterogeneous, 2.75 bpw): "
        f"gap={gap:.2e}, Greedy suboptimal by +{greedy_gap_pct:.2f}%."
    )


def check_exchange_inequality_on_dp_solutions() -> None:
    """Empirically verify Theorem 5/6 (no budget-preserving pairwise swap improves DP)."""
    for L in (32, 80):
        m = generate_llm_profile(num_layers=L, seed=42)
        for target_bpw in (3.0, 3.5, 4.0):
            res = solve_hessian_ip_dp(m, target_avg_bpw=target_bpw)
            bits = res.bitwidths
            assert res.total_bit_units <= res.budget_bit_units

            # Check every pair (i, j) for any feasible swap (b_i -> b_i', b_j -> b_j')
            for i in range(L):
                for j in range(i + 1, L):
                    b_i, b_j = int(bits[i]), int(bits[j])
                    cur_cost = m.layer_perturbation(i, b_i) + m.layer_perturbation(j, b_j)
                    cur_units = int(m.param_units[i]) * b_i + int(m.param_units[j]) * b_j
                    for bi_new in BITWIDTHS:
                        for bj_new in BITWIDTHS:
                            new_units = int(m.param_units[i]) * bi_new + int(m.param_units[j]) * bj_new
                            if res.total_bit_units - cur_units + new_units <= res.budget_bit_units:
                                new_cost = m.layer_perturbation(i, bi_new) + m.layer_perturbation(j, bj_new)
                                assert new_cost >= cur_cost - 1e-11, (
                                    f"Improving swap found on {L}L @ {target_bpw}bpw: "
                                    f"({i},{j}) ({b_i},{b_j})->({bi_new},{bj_new})"
                                )
    print("[PASS] Pairwise optimality exchange inequality verified exhaustively on 32L & 80L DP solutions.")


def check_pareto_dominance_and_graveyard() -> None:
    suite = run_benchmark_suite(seed=42)

    # 32-layer (8B) checks
    s32 = suite["32L"]
    hip3_32 = s32["hessian_ip_3bpw"]
    hip4_32 = s32["hessian_ip_4bpw"]
    u3_32 = s32["uniform_3"]
    u4_32 = s32["uniform_4"]
    edge3_32 = s32["edge_fp16_3bpw"]
    edge4_32 = s32["edge_fp16_4bpw"]
    l2_32 = s32["l2_only_3bpw"]

    assert hip3_32.total_bit_units <= hip3_32.budget_bit_units
    assert hip3_32.total_perturbation < 0.40 * u3_32.total_perturbation
    assert hip3_32.estimated_ppl < u3_32.estimated_ppl - 0.45
    assert hip4_32.total_perturbation < 0.70 * u4_32.total_perturbation
    assert edge3_32.avg_bpw > 3.0  # Budget infeasibility at 3.0 bpw on 32L (hits 3.75 bpw)
    assert hip3_32.total_perturbation < 0.15 * edge4_32.total_perturbation
    assert l2_32.total_perturbation > u3_32.total_perturbation  # L2-only worse than uniform 3-bit!

    # 80-layer (70B) checks
    s80 = suite["80L"]
    hip3_80 = s80["hessian_ip_3bpw"]
    hip4_80 = s80["hessian_ip_4bpw"]
    u3_80 = s80["uniform_3"]
    u4_80 = s80["uniform_4"]
    edge3_80 = s80["edge_fp16_3bpw"]
    edge4_80 = s80["edge_fp16_4bpw"]
    l2_80 = s80["l2_only_3bpw"]

    assert hip3_80.total_bit_units <= hip3_80.budget_bit_units
    assert hip3_80.total_perturbation < 0.40 * u3_80.total_perturbation
    assert hip3_80.estimated_ppl < u3_80.estimated_ppl - 0.20
    assert hip3_80.total_perturbation < edge4_80.total_perturbation  # 3bpw HessianIP beats 4bpw Edge-FP16!
    assert hip3_80.memory_gb < edge4_80.memory_gb * 0.76
    assert hip4_80.total_perturbation < 0.60 * u4_80.total_perturbation
    assert edge3_80.total_perturbation > 3.0 * u3_80.total_perturbation
    assert l2_80.total_perturbation > 2.5 * hip3_80.total_perturbation

    red32 = (1.0 - hip3_32.total_perturbation / u3_32.total_perturbation) * 100.0
    red80 = (1.0 - hip3_80.total_perturbation / u3_80.total_perturbation) * 100.0
    print(
        f"[PASS] Pareto dominance verified: "
        f"32L @3.0bpw -{red32:.1f}% Omega (PPL {hip3_32.estimated_ppl:.3f} vs {u3_32.estimated_ppl:.3f}); "
        f"80L @3.0bpw -{red80:.1f}% Omega (PPL {hip3_80.estimated_ppl:.3f} vs {u3_80.estimated_ppl:.3f})."
    )


def main() -> int:
    t0 = time.perf_counter()
    check_lean_proofs()
    check_dp_vs_bruteforce_and_greedy()
    check_exchange_inequality_on_dp_solutions()
    check_pareto_dominance_and_graveyard()
    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
