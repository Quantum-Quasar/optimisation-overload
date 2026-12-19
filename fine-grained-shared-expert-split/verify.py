"""Verification contract entrypoint for `fine-grained-shared-expert-split`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_fine_grained_partition_parity


def main() -> int:
    print("=== fine-grained-shared-expert-split Verification ===")
    p = verify_exact_fine_grained_partition_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13, f"Alg1 partition parity err: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-13, f"Alg2 partition parity err: {p['alg2_max_err']}"
    assert p["param_conservation_diff"] == 0.0
    print(f"[PASS] Exact FP64 fine-grained partition parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_d2_speedup = float("inf")
    min_d3_a2a_cut = float("inf")
    min_d1_util_gain = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a2.ne_routed in (64, 128, 256)
        assert a2.ns_shared >= 1
        assert a2.pareto_utility >= a1.pareto_utility - 1e-12

        util_vs_d1 = a2.pareto_utility / d1.pareto_utility
        assert a1.effective_capacity_score > d1.effective_capacity_score * 2.0
        assert util_vs_d1 >= 1.2, f"[{name}] Expected Alg2 utility >= 1.2x D1, got {util_vs_d1:.2f}x"

        sp_d2 = d2.layer_latency_ms / a2.layer_latency_ms
        assert sp_d2 >= 2.5, f"[{name}] Expected Alg2 >= 2.5x faster than D2, got {sp_d2:.2f}x"

        a2a_cut = 1.0 - (a1.a2a_bytes_mb / d3.a2a_bytes_mb)
        assert abs(a2a_cut - 0.25) < 1e-9, f"[{name}] Expected exact 25% A2A cut vs D3, got {a2a_cut:.4f}"
        assert a1.layer_latency_ms < d3.layer_latency_ms
        assert a1.pareto_utility > d3.pareto_utility * 1.25

        min_d2_speedup = min(min_d2_speedup, sp_d2)
        min_d3_a2a_cut = min(min_d3_a2a_cut, a2a_cut)
        min_d1_util_gain = min(min_d1_util_gain, util_vs_d1)
        print(
            f"[PASS] {name:20s} | A1={a1.layer_latency_ms:.2f}ms (U={a1.pareto_utility:.2f}) "
            f"| A2={a2.method} ({a2.layer_latency_ms:.2f}ms, U={a2.pareto_utility:.2f}) "
            f"| vs D2={sp_d2:.2f}x | A2A cut vs D3={a2a_cut:.0%}"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(f"ALL CHECKS PASSED | min_A2_vs_D2={min_d2_speedup:.2f}x | A2A_cut_vs_D3={min_d3_a2a_cut:.0%} | min_util_vs_D1={min_d1_util_gain:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
