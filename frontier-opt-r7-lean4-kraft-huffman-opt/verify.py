"""Standalone verification suite for Lean 4 Kraft-McMillan & Huffman Optimality."""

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


def verify_benchmarks_and_diagnostics() -> None:
    data = sim.run_all_benchmarks()
    benches = {b["distribution"]: b for b in data["benchmarks"]}
    assert len(benches) == 3, f"Expected 3 benchmarks, got {len(benches)}"

    min_cuts = {
        "int4_gaussian_weights": 35.0,
        "int8_laplace_acts": 36.0,
        "zipf_512_tokens": 45.0,
    }
    for name, min_cut in min_cuts.items():
        b = benches[name]
        assert b["roundtrip_exact"] is True, f"{name}: round-trip failed"
        assert b["huffman_kraft"] <= 1.0 + 1e-12, f"{name}: Huffman Kraft > 1"
        assert b["pm_kraft"] <= 1.0 + 1e-12, f"{name}: Package-Merge Kraft > 1"
        assert b["pm_max_len"] <= b["pm_lmax_limit"], f"{name}: PM exceeded L_max"
        assert b["entropy_bpp"] <= b["huffman_bpp"] + 1e-9, f"{name}: violated Shannon bound"
        assert b["huffman_bpp"] <= b["pm_bpp"] + 1e-9, f"{name}: PM beat unconstrained Huffman"
        assert b["huffman_bpp"] < b["entropy_bpp"] + 1.0, f"{name}: Huffman >= H(P) + 1"
        assert b["bit_savings_vs_fixed_pct"] >= min_cut, (
            f"{name}: savings {b['bit_savings_vs_fixed_pct']:.2f}% < {min_cut}%"
        )
        print(
            f"[PASS] {name:<22} H(P)={b['entropy_bpp']:.3f} Huff={b['huffman_bpp']:.3f} "
            f"PM(L<={b['pm_lmax_limit']})={b['pm_bpp']:.3f} cut={b['bit_savings_vs_fixed_pct']:.2f}% "
            f"Kraft={b['huffman_kraft']:.3f}"
        )

    diag = data["diagnostics"]
    assert diag["non_prefix_kraft_sum"] == 1.25
    assert diag["non_prefix_ambiguous_collision"] is True
    assert diag["naive_clamped_lmax5_kraft_sum"] > 1.0
    assert diag["fixed_over_huff_int4_ratio_x"] > 1.5
    print(
        "[PASS] Graveyard diagnostics verified "
        f"(non_prefix_kraft={diag['non_prefix_kraft_sum']:.2f}, "
        f"naive_clamp_kraft={diag['naive_clamped_lmax5_kraft_sum']:.3f}, "
        f"fixed_over_huff={diag['fixed_over_huff_int4_ratio_x']:.2f}x)"
    )


def main() -> int:
    verify_lean_proofs()
    verify_benchmarks_and_diagnostics()
    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
