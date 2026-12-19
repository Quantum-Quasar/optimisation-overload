#!/usr/bin/env python3
"""Deterministic verification contract for formal-smt-tensor-shape-verifier."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_full_benchmark


def main() -> int:
    res = run_full_benchmark()

    # Gate 1: Algo 1 catches 100% of dynamic shape/broadcast bugs with 0 false positives
    assert res["algo1_smt_bugs_caught"] == 5, f"Expected 5/5 bugs caught, got {res['algo1_smt_bugs_caught']}"
    assert res["algo1_smt_false_negatives"] == 0
    assert res["algo1_smt_false_positives"] == 0
    assert res["algo1_smt_recall_pct"] == 100.0

    # Gate 2: F1 concrete fuzzing misses all 5 subtle dynamic bugs (0% recall)
    assert res["f1_fuzz_bugs_caught"] == 0
    assert res["f1_fuzz_false_negatives"] == 5

    # Gate 3: Algo 2 polyhedral/GCD alias verifier achieves 0 FN and 0 FP across all 8 cases
    assert res["algo2_poly_hazards_caught"] == 4
    assert res["algo2_poly_false_negatives"] == 0
    assert res["algo2_poly_false_positives"] == 0
    assert res["algo2_poly_safe_proved"] == 4

    # Gate 4: F2 storage-ID-only falsely blocks all 4 safe disjoint views
    assert res["f2_storage_id_false_positives"] == 4

    # Gate 5: F3 zero-stride-only misses 3/4 aliasing hazards (sliding window + overlapping slices)
    assert res["f3_zero_stride_false_negatives"] == 3

    # Gate 6: Verify Lean 4 proofs if available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run(
            [lean_bin, str(LAB_DIR / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stderr}\n{proc.stdout}"

    out = {"status": "PASS", **res}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
