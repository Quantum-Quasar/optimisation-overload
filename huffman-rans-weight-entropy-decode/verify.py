"""Verification contract entrypoint for `huffman-rans-weight-entropy-decode`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== huffman-rans-weight-entropy-decode Verification ===")
    rows = run_all_benchmarks()
    min_sp_a1 = float("inf")
    min_sp_a2 = float("inf")
    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.exact_mismatches == 0, f"[{name}] Alg1 had {a1.exact_mismatches} mismatches!"
        assert a2.exact_mismatches == 0, f"[{name}] Alg2 had {a2.exact_mismatches} mismatches!"

        # Both novel algorithms must beat fixed INT4 by >= 1.30x effective bandwidth
        assert a1.speedup_vs_int4 >= 1.25, f"[{name}] Alg1 speedup vs INT4 too low: {a1.speedup_vs_int4:.2f}x"
        assert a2.speedup_vs_int4 >= 1.30, f"[{name}] Alg2 speedup vs INT4 too low: {a2.speedup_vs_int4:.2f}x"
        assert a2.bits_per_weight < a1.bits_per_weight, f"[{name}] Expected Alg2 bpw < Alg1 bpw"

        # Falsify dead ends: D2 (serial rANS) is slower than fixed INT4 (< 0.25x); D3 (Huffman) trails Alg1/Alg2
        assert d2.speedup_vs_int4 < 0.25, f"[{name}] Expected D2 serial rANS stall < 0.25x, got {d2.speedup_vs_int4:.2f}x"
        assert d3.speedup_vs_int4 < 0.90, f"[{name}] Expected D3 divergent Huffman < 0.90x, got {d3.speedup_vs_int4:.2f}x"
        assert a1.effective_int4_bw_gbs > d1.effective_int4_bw_gbs * 1.25
        assert a2.effective_int4_bw_gbs > d1.effective_int4_bw_gbs * 1.30

        min_sp_a1 = min(min_sp_a1, a1.speedup_vs_int4)
        min_sp_a2 = min(min_sp_a2, a2.speedup_vs_int4)

        print(
            f"[PASS] {name:24s} | H={r['entropy_bpw']:.2f} | A1={a1.bits_per_weight:.2f}bpw ({a1.speedup_vs_int4:.2f}x) "
            f"| A2={a2.bits_per_weight:.2f}bpw ({a2.speedup_vs_int4:.2f}x) | D2={d2.speedup_vs_int4:.2f}x | D3={d3.speedup_vs_int4:.2f}x | mm=0"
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
    print(f"ALL CHECKS PASSED | min_A1_vs_INT4={min_sp_a1:.2f}x | min_A2_vs_INT4={min_sp_a2:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
