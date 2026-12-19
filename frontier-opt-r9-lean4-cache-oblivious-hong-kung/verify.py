"""Standalone verification suite for Lean 4 Hong-Kung I/O Lower Bound & Cache-Oblivious GEMM."""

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
    assert len(theorems) >= 16, f"Expected >= 16 theorems, found {len(theorems)}"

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


def verify_pebble_game_and_cache_oblivious() -> None:
    data = sim.run_all_benchmarks(N=64, B=4)
    levels = data["levels"]
    assert len(levels) == 4

    for r in levels:
        # 1. Every schedule MUST satisfy the Hong-Kung lower bound Q >= Q_min
        q_lb = r["q_hong_kung_lb"]
        assert r["q_naive"] >= q_lb, f"M={r['M']}: naive violated Hong-Kung LB"
        assert r["q_fixed_b4"] >= q_lb, f"M={r['M']}: fix_b4 violated Hong-Kung LB"
        assert r["q_fixed_b16"] >= q_lb, f"M={r['M']}: fix_b16 violated Hong-Kung LB"
        assert r["q_cache_oblivious"] >= q_lb, f"M={r['M']}: cache-oblivious violated Hong-Kung LB"

        # 2. Cache-oblivious stays within tight constant factor (~12x) of Q_min across ALL M!
        assert r["co_over_hong_kung_ratio"] <= 13.0, (
            f"M={r['M']}: CO/HK ratio {r['co_over_hong_kung_ratio']:.2f} > 13.0"
        )
        # 3. Red-blue pebble-game phase work satisfies Loomis-Whitney W_phase <= (2M)^(3/2)
        assert r["max_phase_work_co"] <= r["pebble_phase_bound_2m_32"], (
            f"M={r['M']}: phase work exceeded (2M)^(3/2)"
        )
        # 4. Exact FP64 output parity
        assert r["co_max_abs_err_fp64"] < 1e-12
        print(
            f"[PASS] M={r['M']:>4} Q_HK={q_lb:6.1f} Naive={r['q_naive']:>6} "
            f"CO={r['q_cache_oblivious']:>5} cut={r['co_vs_naive_reduction_x']:5.2f}x "
            f"CO/HK={r['co_over_hong_kung_ratio']:5.2f}x"
        )

    # 5. Verify exact sqrt(M) scaling law: quadrupling M halves cache-oblivious I/O!
    for i in range(len(levels) - 1):
        ratio = levels[i]["q_cache_oblivious"] / levels[i + 1]["q_cache_oblivious"]
        assert 1.9 <= ratio <= 2.1, f"Expected ~2.0x sqrt(M) scaling, got {ratio:.3f}x"

    diag = data["diagnostics"]
    assert diag["fixed_b16_thrash_over_co_at_M64_x"] > 2.0
    assert diag["fixed_b4_underutil_over_co_at_M4096_x"] > 4.0
    assert diag["naive_over_co_at_M4096_x"] > 15.0
    assert diag["b1_vs_b4_cache_line_granularity_x"] >= 3.9
    print(
        "[PASS] sqrt(M) scaling (~2.00x per 4x M) and graveyard diagnostics verified "
        f"(b16_thrash={diag['fixed_b16_thrash_over_co_at_M64_x']:.2f}x, "
        f"b4_underutil={diag['fixed_b4_underutil_over_co_at_M4096_x']:.2f}x, "
        f"naive_collapse={diag['naive_over_co_at_M4096_x']:.2f}x)"
    )


def main() -> int:
    verify_lean_proofs()
    verify_pebble_game_and_cache_oblivious()
    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
