"""Standalone verification suite for EdgeNPU-QuantSpecSim.

Asserts:
1. Lean 4 proofs (`proofs.lean`): pure Init (0 Mathlib, 0 sorry, 0 custom axioms), >=8 theorems, exit 0.
2. Exact unified-memory feasibility & OOM bounds on 8GB/16GB/32GB edge SoCs.
3. LPDDR5X bandwidth roofline & thermal steady-state safety invariants (T_ss <= T_max = 85 C).
4. Sustained throughput, Joules/token efficiency, and accuracy-memory Pareto dominance of
   `NVFP4 + INT4-KV + Spec(g=4) [Ours]` over AR baselines and graveyard designs.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    SOC_PROFILES,
    run_benchmark_suite,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def check_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())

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


def check_edge_invariants_and_pareto() -> None:
    suite = run_benchmark_suite(context_len=8192)

    for soc_name, results in suite.items():
        soc = SOC_PROFILES[soc_name]
        by_label = {r.config_label: r for r in results}

        # Thermal steady-state safety invariant (Theorem 7): T_ss <= T_max for all feasible configs
        for r in results:
            if r.fits_memory:
                assert r.total_mem_gb <= soc.unified_mem_gb + 1e-9
                assert r.steady_temp_c <= soc.t_max_c + 1e-6
                assert r.sustained_power_w <= soc.tdp_watts + 1e-6
                assert r.sustained_tok_s <= r.burst_tok_s + 1e-9
                assert abs(r.joules_per_token - r.sustained_power_w / r.sustained_tok_s) < 1e-9

        ours = by_label["NVFP4 + INT4-KV + Spec(g=4) [Ours]"]
        w4_ar = by_label["W4A8 + FP16-KV (AR)"]
        naive_thr = by_label["NVFP4 + INT4-KV + NaiveThrottle"]
        overspec = by_label["NVFP4 + INT4-KV + OverSpec(g=8)"]
        w2_coll = by_label["W2A8 + INT2-KV (Collapsed)"]

        assert ours.fits_memory
        # Strict Pareto dominance over W4A8 + FP16-KV (AR): less memory, >2.5x faster, <40% J/tok, better PPL
        assert ours.total_mem_gb < w4_ar.total_mem_gb
        assert ours.sustained_tok_s > 2.5 * w4_ar.sustained_tok_s
        assert ours.joules_per_token < 0.40 * w4_ar.joules_per_token
        assert ours.estimated_ppl < w4_ar.estimated_ppl

        # Adaptive DVFS beats naive burst-and-hard-throttle & OverSpec(g=8)
        assert ours.sustained_tok_s > 1.25 * naive_thr.sustained_tok_s
        assert ours.joules_per_token < 0.80 * naive_thr.joules_per_token
        assert ours.sustained_tok_s > 1.70 * overspec.sustained_tok_s
        assert ours.joules_per_token < 0.60 * overspec.joules_per_token

        # W2A8 + INT2-KV perplexity collapse check
        assert w2_coll.ppl_delta_vs_fp16 > 4.0

    # Specific memory OOM checks on Mobile-8GB-5W
    mob = {r.config_label: r for r in suite["Mobile-8GB-5W"]}
    assert not mob["FP16 + FP16-KV (AR)"].fits_memory
    assert not mob["W8A8 + FP16-KV (AR)"].fits_memory

    pc = {r.config_label: r for r in suite["EdgePC-32GB-15W"]}
    pc_ours = pc["NVFP4 + INT4-KV + Spec(g=4) [Ours]"]
    pc_fp16 = pc["FP16 + FP16-KV (AR)"]
    assert pc_ours.sustained_tok_s > 8.0 * pc_fp16.sustained_tok_s
    assert pc_ours.joules_per_token < 0.15 * pc_fp16.joules_per_token

    print(
        f"[PASS] Edge NPU invariants & Pareto dominance verified: "
        f"Mobile-8GB-5W {mob['NVFP4 + INT4-KV + Spec(g=4) [Ours]'].sustained_tok_s:.1f} tok/s "
        f"({mob['NVFP4 + INT4-KV + Spec(g=4) [Ours]'].joules_per_token:.3f} J/tok); "
        f"EdgePC-32GB-15W {pc_ours.sustained_tok_s:.1f} tok/s ({pc_ours.joules_per_token:.3f} J/tok)."
    )


def main() -> int:
    t0 = time.perf_counter()
    check_lean_proofs()
    check_edge_invariants_and_pareto()
    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
