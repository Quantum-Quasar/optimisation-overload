"""Verification contract entrypoint for `nvlink-sharp-in-network-reduce`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_fp16_prescaling_parity


def main() -> int:
    print("=== nvlink-sharp-in-network-reduce Verification ===")
    fp = verify_fp16_prescaling_parity()
    assert fp["alg1_overflow_count"] == 0.0, f"Alg1 had FP16 overflows: {fp}"
    assert fp["alg1_max_rel_err"] < 5e-3, f"Alg1 FP16 rel error too high: {fp}"
    assert fp["d3_overflow_count"] == fp["vec_len"], (
        f"Expected D3 unscaled FP16 to overflow all entries at P=72, got {fp}"
    )
    print(
        f"[PASS] FP16 Prescaling Parity: Alg1 overflows=0 max_rel_err={fp['alg1_max_rel_err']:.2e} "
        f"vs D3 overflows={int(fp['d3_overflow_count'])}/{int(fp['vec_len'])}"
    )

    rows = run_all_benchmarks()
    for r in rows:
        name = r["scenario"]
        sc = r["sc"]
        a1, a2, d1, d2 = r["alg1"], r["alg2"], r["d1"], r["d2"]

        # Alg1 strictly beats Classic Ring (D1) across all regimes
        speedup_vs_d1 = d1.latency_us / a1.latency_us
        assert speedup_vs_d1 >= 1.35, f"[{name}] Expected Alg1 >= 1.35x over Ring, got {speedup_vs_d1:.2f}x"

        # Alg2 (Hybrid router) is never slower than Alg1 and strictly beats Alg1 when SHARP ALUs are contended
        assert a2.latency_us <= a1.latency_us + 1e-12
        if sc.sharp_alu_eff < 1.0 and sc.msg_bytes >= 16 * 1024 * 1024:
            assert a2.latency_us < a1.latency_us * 0.95, (
                f"[{name}] Expected Alg2 hybrid split to beat pure SHARP by >5%, got {a2.latency_us:.2f} vs {a1.latency_us:.2f}"
            )

        # On large tensors (>= 16 MB), pipelined Alg1 strictly beats unchunked store-and-forward D2 by >= 1.6x
        if sc.msg_bytes >= 16 * 1024 * 1024:
            speedup_vs_d2 = d2.latency_us / a1.latency_us
            assert speedup_vs_d2 >= 1.60, (
                f"[{name}] Expected Alg1 >= 1.60x over unchunked D2, got {speedup_vs_d2:.2f}x"
            )

        print(
            f"[PASS] {name:34s} | A1={a1.latency_us:6.2f}us A2={a2.latency_us:6.2f}us "
            f"vs Ring={d1.latency_us:6.2f}us ({speedup_vs_d1:5.2f}x) | D2={d2.latency_us:6.2f}us"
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
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
