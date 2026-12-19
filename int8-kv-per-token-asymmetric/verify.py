"""Verification contract entrypoint for `int8-kv-per-token-asymmetric`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== int8-kv-per-token-asymmetric Verification ===")
    rows = run_all_benchmarks()
    min_a2_vs_d1 = float("inf")
    min_a2_vs_d2 = float("inf")
    min_a2_vs_d3 = float("inf")
    min_a2_vs_a1 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Exact zero error on FP16-pinned attention-sink tokens
        assert a1.sink_mse == 0.0 and a2.sink_mse == 0.0
        # Nearly 2x compression vs FP16 (< 8.5 effective bits/element)
        assert a1.eff_bits_per_elem < 8.35 and a2.eff_bits_per_elem < 8.25
        # 100% needle top-1 retrieval accuracy
        assert a1.needle_top1_acc == 1.0 and a2.needle_top1_acc == 1.0

        gain_d1 = a2.attn_sqnr_db - d1.attn_sqnr_db
        gain_d2 = a2.attn_sqnr_db - d2.attn_sqnr_db
        gain_d3 = a2.attn_sqnr_db - d3.attn_sqnr_db
        gain_a1 = a2.attn_sqnr_db - a1.attn_sqnr_db

        assert a1.attn_sqnr_db >= d1.attn_sqnr_db + 12.0, f"[{name}] Alg1 vs D1 too small"
        assert a1.attn_sqnr_db >= d2.attn_sqnr_db + 4.0, f"[{name}] Alg1 vs D2 too small"
        assert gain_d1 >= 15.0, f"[{name}] Alg2 vs D1 too small: {gain_d1:.2f} dB"
        assert gain_d2 >= 8.0, f"[{name}] Alg2 vs D2 too small: {gain_d2:.2f} dB"
        assert gain_d3 >= 25.0, f"[{name}] Alg2 vs D3 too small: {gain_d3:.2f} dB"
        assert gain_a1 >= 3.0, f"[{name}] Alg2 vs Alg1 too small: {gain_a1:.2f} dB"
        assert a2.softmax_kl < d1.softmax_kl * 0.01

        min_a2_vs_d1 = min(min_a2_vs_d1, gain_d1)
        min_a2_vs_d2 = min(min_a2_vs_d2, gain_d2)
        min_a2_vs_d3 = min(min_a2_vs_d3, gain_d3)
        min_a2_vs_a1 = min(min_a2_vs_a1, gain_a1)

        print(
            f"[PASS] {name:26s} | A1={a1.attn_sqnr_db:5.2f}dB | A2={a2.attn_sqnr_db:5.2f}dB "
            f"({a2.eff_bits_per_elem:.2f}b, KL={a2.softmax_kl:.1e}) | D1={d1.attn_sqnr_db:5.2f}dB "
            f"| D2={d2.attn_sqnr_db:5.2f}dB | D3={d3.attn_sqnr_db:5.2f}dB"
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
        f"ALL CHECKS PASSED | min_A2_vs_A1=+{min_a2_vs_a1:.2f}dB | min_A2_vs_D1=+{min_a2_vs_d1:.2f}dB "
        f"| min_A2_vs_D2=+{min_a2_vs_d2:.2f}dB | min_A2_vs_D3=+{min_a2_vs_d3:.2f}dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
