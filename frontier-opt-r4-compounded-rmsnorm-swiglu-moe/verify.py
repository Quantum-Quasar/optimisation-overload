"""Standalone verification script for frontier-opt-r4-compounded-rmsnorm-swiglu-moe.

Asserts:
  1. Exact FP64 numerical parity (< 1e-12) for compounded RMSNorm + Shared-Base/Delta + exact zero-skip (tau=0)
  2. Compounded Super-Kernel strictly beats baseline and every standalone optimization in FLOPs & HBM
  3. Monotone Gate-First Sparsity Pareto curve (tau=0.00..0.70) with near-lossless operating point at tau=0.10 (>34 dB SQNR, >6.0x speedup)
  4. Graveyard failure thresholds: over-large rank r=1400 (>r*=1194.7) slower than baseline (>1.14x), aggressive tau=0.70 collapses SQNR (<12 dB)
  5. Pure Lean 4 Init proof verification (/home/spark/.elan/bin/lean proofs.lean: 0 sorry, 0 Mathlib, 0 axioms, >=10 theorems)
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
            len(theorem_names) >= 10,
            f"{len(theorem_names)} formal theorems (>= 10 required)",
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

    # 1. Exact FP64 parity (< 1e-12)
    p = sim.run_exact_fp64_parity(seed=42)
    outcomes.append(
        check(
            "fp64_exact_parity_zero_skip",
            p.max_abs_err < 1e-12 and p.rel_l2_err < 1e-12 and p.zero_gate_frac == 0.25,
            f"max_abs_err={p.max_abs_err:.3e}, rel_l2={p.rel_l2_err:.3e} (<1e-12) with {p.zero_gate_frac*100:.1f}% exact zero skips",
        )
    )

    # 2. Compounded ablation dominance
    ablations, pareto = sim.run_ablation_and_pareto_suite(seed=42)
    by_cfg = {a.config: a for a in ablations}
    sup = by_cfg["compounded_superkernel_tau010"]
    lossless = by_cfg["compounded_lossless_tau0"]

    strict_dom = all(
        sup.flops_per_tok_m < by_cfg[k].flops_per_tok_m
        and sup.hbm_bytes_per_tok_mb < by_cfg[k].hbm_bytes_per_tok_mb
        for k in ("baseline_dense_moe", "opt1_rmsnorm_absorb_only", "opt2_base_delta_only", "opt3_gate_sparsity_only", "compounded_lossless_tau0")
    )
    outcomes.append(
        check(
            "compounded_strict_dominance",
            strict_dom and sup.flop_speedup > 6.0 and lossless.flop_speedup > 5.8,
            f"SuperKernel(tau=0.10)={sup.flop_speedup:.2f}x FLOP/HBM, Lossless(tau=0)={lossless.flop_speedup:.2f}x",
        )
    )

    # 3. Monotone sparsity & speedup across tau sweep
    sp_mono = all(pareto[i].measured_sparsity <= pareto[i + 1].measured_sparsity for i in range(len(pareto) - 1))
    spd_mono = all(pareto[i].compounded_flop_speedup <= pareto[i + 1].compounded_flop_speedup for i in range(len(pareto) - 1))
    pt_010 = next(pt for pt in pareto if abs(pt.tau - 0.10) < 1e-9)
    outcomes.append(
        check(
            "gate_first_pareto_monotonicity",
            sp_mono and spd_mono and pt_010.sqnr_db > 34.0 and pt_010.rel_l2_err < 0.02,
            f"tau=0.10: sparsity={pt_010.measured_sparsity*100:.1f}%, SQNR={pt_010.sqnr_db:.2f}dB, speedup={pt_010.compounded_flop_speedup:.2f}x",
        )
    )

    # 4. Graveyard: over-large rank r=1400 > r*=1194.7
    f_base, h_base = sim.compute_analytical_flops_and_hbm(r=64, use_base_delta=False)
    f_bad, h_bad = sim.compute_analytical_flops_and_hbm(r=1400, use_base_delta=True)
    outcomes.append(
        check(
            "graveyard_overlarge_rank_regression",
            f_bad > f_base * 1.14 and h_bad > h_base * 1.14,
            f"r=1400 (>r*=1194.7) costs {f_bad/f_base:.2f}x FLOPs and {h_bad/h_base:.2f}x HBM vs baseline",
        )
    )

    # 5. Graveyard: aggressive tau=0.70 SQNR collapse
    pt_070 = next(pt for pt in pareto if abs(pt.tau - 0.70) < 1e-9)
    outcomes.append(
        check(
            "graveyard_aggressive_tau_sqnr_collapse",
            pt_070.sqnr_db < 12.0 and pt_070.rel_l2_err > 0.25,
            f"tau=0.70 collapses SQNR to {pt_070.sqnr_db:.2f}dB (RelL2={pt_070.rel_l2_err:.4f})",
        )
    )

    # 6. Lean 4 proofs
    outcomes.extend(verify_lean_proofs())

    elapsed = time.perf_counter() - t0
    passed = sum(1 for x in outcomes if x)
    total = len(outcomes)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED in {elapsed:.2f}s")
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
