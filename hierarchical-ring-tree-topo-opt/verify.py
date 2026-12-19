"""Verification entrypoint for `hierarchical-ring-tree-topo-opt/`."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import run_benchmark_suite


def main() -> int:
    suite = run_benchmark_suite()
    parity = suite["parity"]
    b = suite["benchmarks"]

    # 1. Exact 3-tier FP64 parity
    assert parity["max_abs_err"] < 1e-12, f"Parity failed: {parity}"
    assert parity["rel_l2"] < 1e-13, f"Rel L2 parity failed: {parity}"

    # 2. Rail-Optimized Fat-Tree under heavy multi-job interference (bg=60%)
    ft60 = b["rail_fattree_bg60"]
    assert ft60["cross_spine_reduction_vs_f1"] > 9.0
    assert ft60["a2_speedup_vs_f1"] > 20.0
    assert ft60["a2_speedup_vs_f2"] > 12.0
    assert ft60["a2"].max_link_utilization < 0.85
    assert ft60["a1"].max_link_utilization > 1.0  # Static A1 still hits hot rail at bg=60%
    assert ft60["a2"].mean_ms < ft60["a1"].mean_ms

    # 3. Dragonfly under heavy multi-job interference (bg=60%)
    df60 = b["dragonfly_bg60"]
    assert df60["a2_speedup_vs_f1"] > 25.0
    assert df60["a2_speedup_vs_f2"] > 14.0
    assert df60["a2_p99_speedup_vs_f2"] > 18.0
    assert df60["a2"].max_link_utilization < 0.85
    assert df60["f1"].max_link_utilization > 2.5
    assert df60["f2"].max_link_utilization > 2.0

    # 4. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    lean_file = ROOT / "proofs.lean"
    lean_text = lean_file.read_text(encoding="utf-8")
    import re
    lean_no_comments = re.sub(r"/-.*?-/", "", lean_text, flags=re.S)
    lean_no_comments = re.sub(r"--.*", "", lean_no_comments)
    assert not re.search(r"\bsorry\b", lean_no_comments), "proofs.lean contains sorry!"
    assert not re.search(r"\baxiom\b", lean_no_comments), "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: hierarchical-ring-tree-topo-opt verified (3-tier FP64 parity <1e-13, Fat-Tree & Dragonfly gates, 9 Lean theorems).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
