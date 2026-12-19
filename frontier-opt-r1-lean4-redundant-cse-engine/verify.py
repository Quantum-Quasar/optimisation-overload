"""Standalone verification suite for the Lean 4 Formally Verified CSE & Rewrite Engine."""

from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import sim

ROOT = Path(__file__).resolve().parent
PROOFS_FILE = ROOT / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def verify_lean_proofs() -> int:
    assert PROOFS_FILE.exists(), f"Missing {PROOFS_FILE}"
    src = PROOFS_FILE.read_text(encoding="utf-8")

    # Strip block comments /- ... -/ and line comments -- ... before hygiene checks
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    stripped = re.sub(r"--.*", "", stripped)

    assert not re.search(r"\bimport\s+Mathlib\b", stripped), "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", stripped), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", stripped, flags=re.MULTILINE), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", stripped, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    assert LEAN_BIN.exists(), f"Lean binary not found at {LEAN_BIN}"
    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")

    print(f"[PASS] Lean 4 pure Init verification ({len(theorems)} theorems, 0 sorry, 0 axiom, 0 Mathlib)")
    return len(theorems)


def verify_symbolic_lean_parity() -> None:
    # Mirrors Lean's `sampleKernelGraph`:
    # ((v0 * v1 + v0 * v2) + 0) + ((v0 * v1 + v0 * v2) * 1)
    proj = sim.add(sim.mul(sim.var("v0"), sim.var("v1")), sim.mul(sim.var("v0"), sim.var("v2")))
    sample = sim.add(sim.add(proj, sim.const(0.0)), sim.mul(proj, sim.const(1.0)))

    opt_expr, raw_cost, opt_cost = sim.optimize_expr(sample)
    assert raw_cost == 14, f"Expected raw cost 14, got {raw_cost}"
    assert opt_cost == 4, f"Expected optimized DAG cost 4, got {opt_cost}"

    rng = np.random.default_rng(123)
    for _ in range(50):
        env = {
            "v0": float(rng.integers(-50, 51)),
            "v1": float(rng.integers(-50, 51)),
            "v2": float(rng.integers(-50, 51)),
        }
        v_raw = sim.eval_expr(sample, env)
        v_opt = sim.eval_expr(opt_expr, env)
        assert v_raw == v_opt, f"Semantic mismatch on sampleKernelGraph: {v_raw} != {v_opt}"

    print("[PASS] Symbolic AST rewrite parity with Lean 4 `sampleKernelGraph` (cost 14 -> 4, exact semantics)")


def verify_ml_kernels() -> None:
    data = sim.run_all_benchmarks()
    by_name = {k["kernel"]: k for k in data["kernels"]}
    assert len(by_name) == 5, f"Expected 5 kernels, got {len(by_name)}"

    min_cuts = {
        "attention_qk_rope": 37.0,
        "rmsnorm_linear_absorb": 16.0,
        "swiglu_cse_dist": 49.0,
        "strassen_2x2_block": 11.0,
        "online_softmax_cse": 75.0,
    }
    for name, min_cut in min_cuts.items():
        res = by_name[name]
        assert res["optimized_flops"] < res["baseline_flops"], f"{name}: no FLOP reduction"
        assert res["flop_reduction_pct"] >= min_cut, (
            f"{name}: FLOP cut {res['flop_reduction_pct']:.2f}% < {min_cut}%"
        )
        assert res["max_abs_err_fp64"] < 1e-13, (
            f"{name}: FP64 max abs err {res['max_abs_err_fp64']:.3e} >= 1e-13"
        )
        print(
            f"[PASS] {name:<22} cut={res['flop_reduction_pct']:6.2f}% "
            f"speedup={res['speedup_flops_x']:4.2f}x max_err={res['max_abs_err_fp64']:.2e}"
        )

    diag = data["diagnostics"]
    assert diag["fp32_dist_cancellation_diff"] > 0.1, f"Unexpected FP32 diff: {diag}"
    assert diag["strassen_d4_opt_over_base_flops"] > 1.05, f"Unexpected Strassen d=4 ratio: {diag}"
    assert diag["chain_matmul_left_over_right_x"] > 16.0, f"Unexpected chain-matmul ratio: {diag}"
    print(
        "[PASS] Graveyard diagnostics verified "
        f"(fp32_diff={diag['fp32_dist_cancellation_diff']:.4f}, "
        f"strassen_d4={diag['strassen_d4_opt_over_base_flops']:.4f}x, "
        f"chain_mm={diag['chain_matmul_left_over_right_x']:.2f}x)"
    )


def main() -> int:
    verify_lean_proofs()
    verify_symbolic_lean_parity()
    verify_ml_kernels()
    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
