"""Standalone verification suite for the Lean 4 Formally Verified Matrix-Chain Optimizer."""

from pathlib import Path
import re
import subprocess
import sys

import sim

ROOT = Path(__file__).resolve().parent
PROOFS_FILE = ROOT / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def verify_lean_proofs() -> int:
    assert PROOFS_FILE.exists(), f"Missing {PROOFS_FILE}"
    src = PROOFS_FILE.read_text(encoding="utf-8")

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


def verify_workloads_and_diagnostics() -> None:
    data = sim.run_all_benchmarks()
    by_name = {w["workload"]: w for w in data["workloads"]}
    assert len(by_name) == 4, f"Expected 4 workloads, got {len(by_name)}"

    min_flop_speedups = {
        "linear_attention": 31.9,
        "lora_forward": 64.9,
        "mla_projection": 15.9,
        "transformer_6mat_dp": 18.0,
    }
    for name, min_sp in min_flop_speedups.items():
        w = by_name[name]
        assert w["flop_speedup_x"] >= min_sp, (
            f"{name}: FLOP speedup {w['flop_speedup_x']:.2f}x < {min_sp}x"
        )
        assert w["wall_speedup_x"] >= 3.0, (
            f"{name}: wall speedup {w['wall_speedup_x']:.2f}x < 3.0x"
        )
        assert w["max_abs_err_fp64"] < 1e-12, (
            f"{name}: FP64 max abs err {w['max_abs_err_fp64']:.3e} >= 1e-12"
        )
        print(
            f"[PASS] {name:<22} FLOP={w['flop_speedup_x']:6.2f}x "
            f"wall={w['wall_speedup_x']:5.2f}x err={w['max_abs_err_fp64']:.2e}"
        )

    diag = data["diagnostics"]
    assert diag["always_right_lora_blowup_x"] >= 64.9
    assert diag["always_left_lin_attn_blowup_x"] >= 63.9
    assert diag["greedy_smallest_pair_over_dp_x"] >= 9.9
    print(
        "[PASS] Graveyard diagnostics verified "
        f"(always_right_lora={diag['always_right_lora_blowup_x']:.2f}x, "
        f"always_left_lin_attn={diag['always_left_lin_attn_blowup_x']:.2f}x, "
        f"greedy_vs_dp={diag['greedy_smallest_pair_over_dp_x']:.2f}x)"
    )


def main() -> int:
    verify_lean_proofs()
    verify_workloads_and_diagnostics()
    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
