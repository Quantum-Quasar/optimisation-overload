"""Self-contained deterministic verification entrypoint for `synthetic-data-dedup-minhash-gpu/`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulator import run_full_benchmark


def main() -> int:
    res = run_full_benchmark()

    # 1. Novel Algorithm 1: Optimal (b, r) meets >=95% recall and slashes FP rate vs F2 (b=20, r=5)
    opt = res["algo1_band_opt"]
    assert opt["k_used"] <= 128.0
    assert opt["dup_recall"] >= 0.95
    assert res["algo1_vs_f2_fp_reduction_x"] > 100.0, f"Expected >100x FP reduction vs F2, got {res['algo1_vs_f2_fp_reduction_x']}"

    # 2. Pivot chaining exact parity (0 mismatches) + 5,000x mega-bucket work reduction
    piv = res["pivot_chaining"]
    assert piv["component_mismatches"] == 0.0
    assert abs(piv["mega_bucket_work_reduction_x"] - 5000.0) < 1e-9

    # 3. 10T-token scale work reduction vs F1 all-pairs
    sc = res["scale_10t"]
    assert sc["algo1_vs_f1_work_reduction_x"] > 1e8

    # 4. Novel Algorithm 2: Hybrid cascade catches paraphrased duplicates missed by F3 lexical-only
    hyb = res["hybrid_cascade"]
    assert hyb["algo2_hybrid_semantic_recall_exact"] > 0.85
    assert hyb["f3_lexical_only_semantic_recall_exact"] < 0.01
    assert hyb["semantic_recall_gain_x"] > 100.0
    assert abs(hyb["algo2_hybrid_semantic_recall_mc"] - hyb["algo2_hybrid_semantic_recall_exact"]) < 0.03

    # 5. Lean 4 verification
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
        proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: synthetic-data-dedup-minhash-gpu")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
