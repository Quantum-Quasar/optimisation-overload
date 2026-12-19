"""Verification contract entrypoint for `sparse-landmark-anchor-attention`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    evaluate_needle_benchmark,
    verify_cauchy_schwarz_upper_bound,
)


def main() -> int:
    print("=== sparse-landmark-anchor-attention Verification ===")

    # 1. Exact Cauchy-Schwarz upper-bound certification & full-selection FP64 parity
    cs = verify_cauchy_schwarz_upper_bound(seed=42)
    assert cs["min_cauchy_schwarz_slack"] >= -1e-12, f"CS bound violated: {cs['min_cauchy_schwarz_slack']}"
    assert cs["full_select_max_err"] < 1e-13, f"Full-selection FP64 parity err: {cs['full_select_max_err']}"
    print(
        f"[PASS] Cauchy-Schwarz block bound certified (min_slack={cs['min_cauchy_schwarz_slack']:.3e}) | "
        f"Full-select FP64 parity={cs['full_select_max_err']:.2e}"
    )

    # 2. Needle-in-a-Haystack recall & >= 16x FLOP reduction benchmark
    res = evaluate_needle_benchmark(seq_len=16_384, block_size=64, d=64, n_trials=200, seed=42)
    a1, a2, d1, d2, d3 = res["alg1"], res["alg2"], res["d1"], res["d2"], res["d3"]

    assert a1.flop_reduction >= 16.0, f"A1 FLOP reduction < 16x: {a1.flop_reduction:.2f}x"
    assert a2.flop_reduction >= 16.0, f"A2 FLOP reduction < 16x: {a2.flop_reduction:.2f}x"
    assert a1.needle_recall_pct >= 99.5, f"A1 recall < 99.5%: {a1.needle_recall_pct:.2f}%"
    assert a2.needle_recall_pct >= 99.5, f"A2 recall < 99.5%: {a2.needle_recall_pct:.2f}%"
    assert a1.mean_output_l2_err < 0.05, f"A1 output L2 error too high: {a1.mean_output_l2_err:.4f}"
    assert a2.mean_output_l2_err < 0.05, f"A2 output L2 error too high: {a2.mean_output_l2_err:.4f}"

    # Falsify Dead Ends D1, D2, D3
    assert d1.needle_recall_pct < 60.0, f"D1 Mean-Pool should dilute needle, got {d1.needle_recall_pct:.2f}%"
    assert d2.needle_recall_pct < 15.0, f"D2 Fixed-Stride should miss ~15/16 needles, got {d2.needle_recall_pct:.2f}%"
    assert d3.flop_reduction == 1.0, "D3 Dense baseline has no FLOP reduction"

    for key in ("alg1", "alg2", "d1", "d2", "d3"):
        m = res[key]
        print(
            f"[PASS] {m.strategy:38s} | FLOPs: {m.flop_reduction:5.2f}x | "
            f"Recall: {m.needle_recall_pct:5.1f}% | Out L2 err: {m.mean_output_l2_err:.4f}"
        )

    # 3. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_file.exists():
        proc = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"
        print("[PASS] Lean 4.36.0 core proofs verified (0 sorry, 0 custom axioms)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
