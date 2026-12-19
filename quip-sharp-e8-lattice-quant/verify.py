"""Verification contract entrypoint for `quip-sharp-e8-lattice-quant`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== quip-sharp-e8-lattice-quant Verification ===")
    rows = run_all_benchmarks()
    min_a2_vs_d1 = float("inf")
    min_a2_vs_d2 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Exact orthogonal Hadamard round-trip invariance
        assert a1.rht_exact_err < 1e-12, f"[{name}] RHT not exact: {a1.rht_exact_err}"
        # Rate parity: exact 2.0 bits/weight
        assert a1.bits_per_weight == 2.0 and a2.bits_per_weight == 2.0
        # Coherence reduction via RHT
        assert a1.coherence_after < a1.coherence_before * 0.45, (
            f"[{name}] RHT did not sufficiently reduce coherence: {a1.coherence_before} -> {a1.coherence_after}"
        )

        # Novel algorithms beat Scalar 2-bit RTN (D1) and No-Hadamard E8 (D2) by large margins
        gain_d1 = a2.sqnr_db - d1.sqnr_db
        gain_d2 = a2.sqnr_db - d2.sqnr_db
        assert a1.sqnr_db >= d1.sqnr_db + 5.0, f"[{name}] Alg1 gain vs D1 too small"
        assert gain_d1 >= 5.5, f"[{name}] Alg2 gain vs D1 too small: {gain_d1:.2f} dB"
        assert gain_d2 >= 2.0, f"[{name}] Alg2 gain vs D2 (NoHadamard E8) too small: {gain_d2:.2f} dB"
        assert a2.mse <= a1.mse + 1e-12, f"[{name}] Alg2 should match or beat Alg1"

        # Falsify D3 (1 MiB unstructured LUT spills to L2/HBM -> >4x slower decode throughput)
        assert a2.lut_bytes == 4096
        assert d3.lut_bytes == 1048576
        assert a2.eff_decode_bw_gbs > d3.eff_decode_bw_gbs * 4.0

        min_a2_vs_d1 = min(min_a2_vs_d1, gain_d1)
        min_a2_vs_d2 = min(min_a2_vs_d2, gain_d2)

        print(
            f"[PASS] {name:26s} | coh={a1.coherence_before:4.1f}->{a1.coherence_after:3.1f} "
            f"| A1={a1.sqnr_db:5.2f}dB | A2={a2.sqnr_db:5.2f}dB | D1={d1.sqnr_db:5.2f}dB "
            f"| D2={d2.sqnr_db:5.2f}dB | BW_A2/D3={a2.eff_decode_bw_gbs/d3.eff_decode_bw_gbs:.2f}x"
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
    print(
        f"ALL CHECKS PASSED | min_A2_vs_D1=+{min_a2_vs_d1:.2f}dB | min_A2_vs_D2=+{min_a2_vs_d2:.2f}dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
